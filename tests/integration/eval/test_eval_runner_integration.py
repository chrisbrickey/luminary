"""Integration tests for eval runner and CLI.

This file tests the integration of real components:
- Real runner (run_eval)
- Real, registered metrics via METRIC_REGISTRY
- Real schemas (GoldenDataset, GoldenExample, EvalRun)
- Real production configuration (DEFAULT_AUTHOR) unless testing multi-author scenarios
- Real file I/O (reading golden datasets, writing artifacts)
- Mock chain (to avoid network calls)

The goal is to verify that all components wire together correctly in the full eval pipeline,
including CLI workflows, file operations, and error handling.
"""

from pathlib import Path
from typing import Any, Callable
from unittest.mock import Mock, patch

import pytest
from langchain_core.runnables import Runnable

from src.configs.authors import DEFAULT_AUTHOR
from src.configs.common import ENGLISH_ISO_CODE, FRENCH_ISO_CODE
from src.eval.metrics.base import METRIC_REGISTRY, is_metric_applicable
from src.eval.runner import get_system_snapshot, run_eval
from src.schemas.chat import ChatResponse
from src.vectorstores.chroma import embed_and_store
from src.schemas.eval import EvalRun, GoldenDataset, GoldenExample, SystemSnapshot
from tests.conftest import FakeChatModel, FakeEmbeddings


# -- Test constants ---

# Example identifiers
EXAMPLE_ID_EN_001 = "example_en_001"
EXAMPLE_ID_EN_002 = "example_en_002"
EXAMPLE_ID_FR_001 = "example_fr_001"
EXAMPLE_ID_FR_002 = "example_fr_002"

# Questions
QUESTION_EN_001 = "What is tolerance?"
QUESTION_EN_002 = "What is reason?"
QUESTION_FR_001 = "Qu'est-ce que la tolérance?"
QUESTION_FR_002 = "Qu'est-ce que la raison?"

# Chunk identifiers
CHUNK_001 = "chunk_001"
CHUNK_002 = "chunk_002"
CHUNK_003 = "chunk_003"
CHUNK_004 = "chunk_004"

# Corpus versions
INDEX_CORPUS_VERSION = "abcabcabcabc"
OTHER_CORPUS_VERSION = "defdefdefdef"

# Dataset metadata
DATASET_SCOPE = "persona"
DATASET_VERSION = "8.0"
DATASET_DATE = "2029-05-10"
DATASET_IDENTIFIER = f"{DATASET_SCOPE}_{DEFAULT_AUTHOR}_v{DATASET_VERSION}_{DATASET_DATE}"

# Contexts and sources (for ChatResponse)
CONTEXT_001 = "Context about tolerance and enlightenment values."
CONTEXT_002 = "Context about reason and scientific method."
CONTEXT_003 = "Context about progress and human advancement."
CONTEXT_004 = "Context about liberty and natural rights."
SOURCE_TITLE_A = "Philosophical Essays, Page 12"
SOURCE_TITLE_B = "Letters on Tolerance, Page 5"


# -- Helper functions ---


def _golden_example_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return default GoldenExample kwargs, with optional overrides."""
    defaults: dict[str, Any] = {
        "id": EXAMPLE_ID_EN_001,
        "question": QUESTION_EN_001,
        "author": DEFAULT_AUTHOR,
        "language": ENGLISH_ISO_CODE,
        "expected_chunk_ids": [CHUNK_001, CHUNK_002],
    }
    defaults.update(overrides)
    return defaults


def _golden_dataset_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return default GoldenDataset kwargs, with optional overrides."""
    defaults: dict[str, Any] = {
        "scope": DATASET_SCOPE,
        "authors": [],
        "version": DATASET_VERSION,
        "created_date": DATASET_DATE,
        "description": "test dataset for integration testing",
        "examples": [],
    }
    defaults.update(overrides)
    return defaults


def _chat_response_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return default ChatResponse kwargs, with optional overrides."""
    defaults: dict[str, Any] = {
        "text": "Sample response text.",
        "retrieved_passage_ids": [CHUNK_001, CHUNK_002],
        "retrieved_contexts": [CONTEXT_001, CONTEXT_002],
        "retrieved_source_titles": [SOURCE_TITLE_A],
        "language": ENGLISH_ISO_CODE,
    }
    defaults.update(overrides)
    return defaults


def _assert_pass_fail_consistent(result: EvalRun) -> None:
    """Assert pass/fail flags are consistent with metric scores and thresholds."""
    for example_result in result.example_results:
        for metric in example_result.metrics:
            threshold = result.effective_thresholds[metric.name]
            if example_result.passed:
                assert metric.score >= threshold, (
                    f"Example {example_result.id} marked as passed but "
                    f"metric '{metric.name}' scored {metric.score} < threshold {threshold}"
                )

        if not example_result.passed:
            failing_metrics = [
                m for m in example_result.metrics
                if m.score < result.effective_thresholds[m.name]
            ]
            assert len(failing_metrics) > 0, (
                f"Example {example_result.id} marked as failed but "
                f"all metrics meet thresholds"
            )


def _assert_valid_eval_run(saved_run: EvalRun) -> None:
    """Assert all EvalRun fields are populated and structurally valid.

    Iterates model_fields so new fields are automatically covered without
    manual test updates.
    """

    # Verify top-level EvalRun fields
    assert isinstance(saved_run, EvalRun)
    for field_name in EvalRun.model_fields:
        assert getattr(saved_run, field_name) is not None, (
            f"Expected EvalRun.{field_name} to be set"
        )

    # Verify nested GoldenDataset fields
    for field_name in GoldenDataset.model_fields:
        assert getattr(saved_run.golden_dataset, field_name) is not None, (
            f"Expected golden_dataset.{field_name} to be set"
        )
    assert saved_run.golden_dataset.identifier, "Expected golden_dataset.identifier to be set"
    assert saved_run.golden_dataset.authors == sorted(saved_run.golden_dataset.authors), (
        "Expected golden_dataset.authors to be sorted"
    )

    # Verify nested SystemSnapshot fields
    assert isinstance(saved_run.system_snapshot, SystemSnapshot)
    _ollama_best_effort_fields = {
        "ollama_pid",
        "ollama_uptime_seconds",
        "ollama_version",
        "ollama_loaded_models",
    }
    for field_name in SystemSnapshot.model_fields:
        if field_name in _ollama_best_effort_fields:
            continue
        assert getattr(saved_run.system_snapshot, field_name), (
            f"Expected system_snapshot.{field_name} to be set"
        )

    assert saved_run.effective_thresholds, "Expected at least one metric threshold"
    assert isinstance(saved_run.aggregate_scores.averages_by_metric, dict)
    assert 0.0 <= saved_run.overall_pass_rate <= 1.0


def _create_golden_dataset_file(
    directory: Path,
    scope: str = DATASET_SCOPE,
    authors: list[str] | None = None,
    version: str = DATASET_VERSION,
    created_date: str = DATASET_DATE,
    num_examples: int = 1,
) -> Path:
    """Create a golden dataset JSON file in the specified directory.

    Args:
        directory: Directory to create the file in
        scope: Dataset scope
        authors: List of authors (defaults to [DEFAULT_AUTHOR])
        version: Dataset version
        created_date: ISO date
        num_examples: Number of examples to include

    Returns:
        Path to the created JSON file
    """
    if authors is None:
        authors = [DEFAULT_AUTHOR]

    # Create examples
    examples = []
    for i in range(num_examples):
        examples.append(
            GoldenExample(
                **_golden_example_kwargs(
                    id=f"example_{i:03d}",
                    question=QUESTION_EN_001 if i % 2 == 0 else QUESTION_FR_001,
                    author=authors[i % len(authors)],
                    language=ENGLISH_ISO_CODE if i % 2 == 0 else FRENCH_ISO_CODE,
                    expected_chunk_ids=[CHUNK_001, CHUNK_002],
                )
            )
        )

    # Create dataset
    dataset = GoldenDataset(
        **_golden_dataset_kwargs(
            scope=scope,
            authors=sorted(authors),
            version=version,
            created_date=created_date,
            examples=examples,
        )
    )

    # Write to file with standard naming convention
    authors_str = "_".join(sorted(authors))
    filename = f"{scope}_{authors_str}_v{version}_{created_date}.json"
    filepath = directory / filename
    filepath.write_text(dataset.model_dump_json(indent=2))

    return filepath


# -- Integration tests ---


def test_eval_runner_end_to_end() -> None:
    """Integration test: wire real metric functions + mocked chain + real runner → verify full pipeline.

    This test verifies:
    1. All applicable metrics from METRIC_REGISTRY are computed for each example
    2. Mock chain returns ChatResponse objects
    3. Real runner (run_eval) processes examples and computes metrics
    4. EvalRun contains expected structure (example_results, aggregate_scores, overall_pass_rate)
    5. Pass/fail logic is consistent: examples pass iff all metrics meet thresholds
    6. Overall pass rate matches actual count of passed examples

    This test is fully dynamic and adapts to any metrics registered in METRIC_REGISTRY.
    """
    # Arrange: Create golden dataset with 3 examples
    # Test data is designed to produce varied metric scores:
    # - 2 examples with perfect matches (expected == retrieved)
    # - 1 example with no overlap (expected ∩ retrieved = ∅)
    example_pass_1 = GoldenExample(
        **_golden_example_kwargs(
            id=EXAMPLE_ID_EN_001,
            question=QUESTION_EN_001,
            language=ENGLISH_ISO_CODE,
            expected_chunk_ids=[CHUNK_001, CHUNK_002],
        )
    )
    example_pass_2 = GoldenExample(
        **_golden_example_kwargs(
            id=EXAMPLE_ID_EN_002,
            question=QUESTION_EN_002,
            language=ENGLISH_ISO_CODE,
            expected_chunk_ids=[CHUNK_003],
        )
    )
    example_fail = GoldenExample(
        **_golden_example_kwargs(
            id=EXAMPLE_ID_FR_001,
            question=QUESTION_FR_001,
            language=FRENCH_ISO_CODE,
            expected_chunk_ids=[CHUNK_001, CHUNK_002],
        )
    )

    dataset = GoldenDataset(
        **_golden_dataset_kwargs(
            authors=[DEFAULT_AUTHOR],
            examples=[example_pass_1, example_pass_2, example_fail]
        )
    )

    # Arrange: Create mock chain that returns different responses per example
    mock_chain = Mock(spec=Runnable)
    chains = {DEFAULT_AUTHOR: mock_chain}

    # Define responses: perfect match for first 2, no match for 3rd
    response_pass_1 = ChatResponse(
        **_chat_response_kwargs(
            text="Response about tolerance.",
            retrieved_passage_ids=[CHUNK_001, CHUNK_002],  # Perfect match
            retrieved_contexts=[CONTEXT_001, CONTEXT_002],
            retrieved_source_titles=[SOURCE_TITLE_A],
            language=ENGLISH_ISO_CODE,
        )
    )
    response_pass_2 = ChatResponse(
        **_chat_response_kwargs(
            text="Response about reason.",
            retrieved_passage_ids=[CHUNK_003],  # Perfect match
            retrieved_contexts=[CONTEXT_003],
            retrieved_source_titles=[SOURCE_TITLE_B],
            language=ENGLISH_ISO_CODE,
        )
    )
    response_fail = ChatResponse(
        **_chat_response_kwargs(
            text="Réponse sur la tolérance.",
            retrieved_passage_ids=[CHUNK_003, CHUNK_004],  # No overlap with expected
            retrieved_contexts=[CONTEXT_003, CONTEXT_004],
            retrieved_source_titles=[SOURCE_TITLE_B],
            language=FRENCH_ISO_CODE,
        )
    )

    mock_chain.invoke.side_effect = [response_pass_1, response_pass_2, response_fail]

    # Act: Run eval with real runner + real metrics + mock chain
    result = run_eval(dataset, chains)

    # Assert: Verify EvalRun embeds GoldenDataset

    _assert_valid_eval_run(result)
    assert result.golden_dataset.model_dump() == dataset.model_dump()
    assert len(result.example_results) == 3

    # Assert: example_results are in input order with correct IDs, questions, and languages
    expected_example_meta = [
        (EXAMPLE_ID_EN_001, QUESTION_EN_001, ENGLISH_ISO_CODE),
        (EXAMPLE_ID_EN_002, QUESTION_EN_002, ENGLISH_ISO_CODE),
        (EXAMPLE_ID_FR_001, QUESTION_FR_001, FRENCH_ISO_CODE),
    ]
    for er, (eid, eq, elang) in zip(result.example_results, expected_example_meta):
        assert er.example_id == eid
        assert er.question == eq
        assert er.language == elang

    # Assert: Verify chain was invoked for each example
    assert mock_chain.invoke.call_count == 3

    # Assert: Verify all applicable metrics from METRIC_REGISTRY are computed
    # Get the first example and response to check applicability
    example_for_check = dataset.examples[0]
    response_for_check = response_pass_1

    # Determine which metrics should be applicable to our test data
    applicable_metric_names = {
        spec.name
        for spec in METRIC_REGISTRY
        if is_metric_applicable(spec, example_for_check, response_for_check)
    }

    # Verify each example has all applicable metrics
    for example_result in result.example_results:
        assert len(example_result.metrics) > 0
        computed_metric_names = {m.name for m in example_result.metrics}

        # All applicable metrics should be computed
        # (Note: some metrics might not apply to all examples due to language constraints)
        # So we check that at least the metrics we expect are present
        for metric_name in applicable_metric_names:
            # Check if this metric applies to this specific example
            example_idx = result.example_results.index(example_result)
            original_example = dataset.examples[example_idx]
            response_idx = example_idx
            original_response = [response_pass_1, response_pass_2, response_fail][response_idx]

            # Find the metric spec
            metric_spec = next(spec for spec in METRIC_REGISTRY if spec.name == metric_name)

            if is_metric_applicable(metric_spec, original_example, original_response):
                assert metric_name in computed_metric_names, (
                    f"Expected metric '{metric_name}' to be computed for example {example_result.id}"
                )

    # Assert: Verify metric thresholds are persisted for all registered metrics
    for spec in METRIC_REGISTRY:
        assert spec.name in result.effective_thresholds, (
            f"Expected metric '{spec.name}' to have a threshold in effective_thresholds"
        )
        assert result.effective_thresholds[spec.name] == spec.default_threshold

    # Assert: Verify pass/fail logic is consistent with scores and thresholds
    _assert_pass_fail_consistent(result)

    # Assert: Verify overall_pass_rate is mean per-metric pass rate
    metric_pass_counts: dict[str, int] = {}
    metric_total_counts: dict[str, int] = {}
    for ex in result.example_results:
        for m in ex.metrics:
            metric_pass_counts.setdefault(m.name, 0)
            metric_total_counts.setdefault(m.name, 0)
            metric_total_counts[m.name] += 1
            if m.score >= result.effective_thresholds[m.name]:
                metric_pass_counts[m.name] += 1
    expected_pass_rate = (
        sum(metric_pass_counts[n] / metric_total_counts[n] for n in metric_pass_counts)
        / len(metric_pass_counts)
    ) if metric_pass_counts else 0.0
    assert result.overall_pass_rate == pytest.approx(expected_pass_rate, abs=0.001)

    # Assert: Verify overall_average is mean of per-metric average scores
    metric_avgs = result.aggregate_scores.averages_by_metric
    expected_overall_average = sum(metric_avgs.values()) / len(metric_avgs) if metric_avgs else 0.0
    assert result.overall_average == pytest.approx(expected_overall_average, abs=0.001)

    # Assert: Verify all applicable metrics appear in aggregate scores
    for metric_name in applicable_metric_names:
        assert metric_name in result.aggregate_scores.averages_by_metric, (
            f"Expected metric '{metric_name}' in overall aggregate scores"
        )



def test_get_system_snapshot_returns_all_fields() -> None:
    """Integration test: get_system_snapshot() wires all constants correctly.

    The unit runner test mocks get_system_snapshot, so this is the only test
    that exercises the real function and verifies every deterministic field is
    populated. Ollama-derived fields are best-effort and may be None when the
    test environment has no local Ollama server running.
    """
    result = get_system_snapshot()

    assert isinstance(result, SystemSnapshot)

    always_populated_fields = {
        "commit",
        "chat_model",
        "embedding_model",
        "retrieval_chunk_count",
        "retrieval_chunk_size",
        "corpus_version",
    }
    ollama_best_effort_fields = {
        "ollama_pid",
        "ollama_uptime_seconds",
        "ollama_version",
        "ollama_loaded_models",
    }
    assert always_populated_fields | ollama_best_effort_fields == set(SystemSnapshot.model_fields), (
        "SystemSnapshot has fields not classified by this test; update the classification."
    )

    for field_name in always_populated_fields:
        assert getattr(result, field_name), (
            f"Expected system_snapshot.{field_name} to be set"
        )

    for field_name in ollama_best_effort_fields:
        value = getattr(result, field_name)
        assert value is None or isinstance(value, str), (
            f"Expected system_snapshot.{field_name} to be None or str, got {type(value)}"
        )


def test_eval_runner_processes_multilingual_dataset() -> None:
    """Integration test: dataset with FR and EN examples → both processed, cross-language metrics computed.

    This test verifies:
    1. Examples in multiple languages (en, fr) are all processed
    2. Language-specific responses are matched correctly
    3. Aggregate scores are computed by language (by_language breakdown)
    4. Language constraints on metrics are respected (metrics with languages=None apply to all)
    5. Pass/fail logic is consistent with metric scores and thresholds

    This test is fully dynamic and adapts to any metrics registered in METRIC_REGISTRY.
    """
    # Arrange: Create multilingual dataset
    # - 2 English examples
    # - 2 French examples
    example_en_1 = GoldenExample(
        **_golden_example_kwargs(
            id=EXAMPLE_ID_EN_001,
            question=QUESTION_EN_001,
            language=ENGLISH_ISO_CODE,
            expected_chunk_ids=[CHUNK_001],
        )
    )
    example_en_2 = GoldenExample(
        **_golden_example_kwargs(
            id=EXAMPLE_ID_EN_002,
            question=QUESTION_EN_002,
            language=ENGLISH_ISO_CODE,
            expected_chunk_ids=[CHUNK_002],
        )
    )
    example_fr_1 = GoldenExample(
        **_golden_example_kwargs(
            id=EXAMPLE_ID_FR_001,
            question=QUESTION_FR_001,
            language=FRENCH_ISO_CODE,
            expected_chunk_ids=[CHUNK_003],
        )
    )
    example_fr_2 = GoldenExample(
        **_golden_example_kwargs(
            id=EXAMPLE_ID_FR_002,
            question=QUESTION_FR_002,
            language=FRENCH_ISO_CODE,
            expected_chunk_ids=[CHUNK_004],
        )
    )

    dataset = GoldenDataset(
        **_golden_dataset_kwargs(
            authors=[DEFAULT_AUTHOR],
            examples=[example_en_1, example_en_2, example_fr_1, example_fr_2]
        )
    )

    # Arrange: Create mock chain with multilingual responses
    mock_chain = Mock(spec=Runnable)
    chains = {DEFAULT_AUTHOR: mock_chain}

    response_en_1 = ChatResponse(
        **_chat_response_kwargs(
            text="Response about tolerance.",
            retrieved_passage_ids=[CHUNK_001],
            retrieved_contexts=[CONTEXT_001],
            retrieved_source_titles=[SOURCE_TITLE_A],
            language=ENGLISH_ISO_CODE,
        )
    )
    response_en_2 = ChatResponse(
        **_chat_response_kwargs(
            text="Response about reason.",
            retrieved_passage_ids=[CHUNK_002],
            retrieved_contexts=[CONTEXT_002],
            retrieved_source_titles=[SOURCE_TITLE_B],
            language=ENGLISH_ISO_CODE,
        )
    )
    response_fr_1 = ChatResponse(
        **_chat_response_kwargs(
            text="Réponse sur la tolérance.",
            retrieved_passage_ids=[CHUNK_003],
            retrieved_contexts=[CONTEXT_003],
            retrieved_source_titles=[SOURCE_TITLE_A],
            language=FRENCH_ISO_CODE,
        )
    )
    response_fr_2 = ChatResponse(
        **_chat_response_kwargs(
            text="Réponse sur la raison.",
            retrieved_passage_ids=[CHUNK_004],
            retrieved_contexts=[CONTEXT_004],
            retrieved_source_titles=[SOURCE_TITLE_B],
            language=FRENCH_ISO_CODE,
        )
    )

    mock_chain.invoke.side_effect = [
        response_en_1,
        response_en_2,
        response_fr_1,
        response_fr_2,
    ]

    # Act: Run eval with multilingual dataset
    result = run_eval(dataset, chains)

    # Assert: Verify all examples processed
    _assert_valid_eval_run(result)
    assert len(result.example_results) == 4
    assert mock_chain.invoke.call_count == 4

    # Assert: Verify languages are preserved in example results
    assert result.example_results[0].language == ENGLISH_ISO_CODE
    assert result.example_results[1].language == ENGLISH_ISO_CODE
    assert result.example_results[2].language == FRENCH_ISO_CODE
    assert result.example_results[3].language == FRENCH_ISO_CODE

    # Assert: Verify pass/fail logic is consistent with scores and thresholds
    _assert_pass_fail_consistent(result)

    # Assert: Verify overall_pass_rate is mean per-metric pass rate
    metric_pass_counts_ml: dict[str, int] = {}
    metric_total_counts_ml: dict[str, int] = {}
    for ex in result.example_results:
        for m in ex.metrics:
            metric_pass_counts_ml.setdefault(m.name, 0)
            metric_total_counts_ml.setdefault(m.name, 0)
            metric_total_counts_ml[m.name] += 1
            if m.score >= result.effective_thresholds[m.name]:
                metric_pass_counts_ml[m.name] += 1
    expected_pass_rate_ml = (
        sum(metric_pass_counts_ml[n] / metric_total_counts_ml[n] for n in metric_pass_counts_ml)
        / len(metric_pass_counts_ml)
    ) if metric_pass_counts_ml else 0.0
    assert result.overall_pass_rate == pytest.approx(expected_pass_rate_ml, abs=0.001)

    # Assert: Verify aggregate scores by language
    assert ENGLISH_ISO_CODE in result.aggregate_scores.averages_by_language_and_metric
    assert FRENCH_ISO_CODE in result.aggregate_scores.averages_by_language_and_metric

    # Assert: Verify all applicable metrics from METRIC_REGISTRY are computed by language
    example_for_check = dataset.examples[0]
    response_for_check = response_en_1

    applicable_metric_names = {
        spec.name
        for spec in METRIC_REGISTRY
        if is_metric_applicable(spec, example_for_check, response_for_check)
    }

    for metric_name in applicable_metric_names:
        metric_spec = next(spec for spec in METRIC_REGISTRY if spec.name == metric_name)

        if metric_spec.languages is None or ENGLISH_ISO_CODE in metric_spec.languages:
            assert metric_name in result.aggregate_scores.averages_by_language_and_metric[ENGLISH_ISO_CODE], (
                f"Expected metric '{metric_name}' in English aggregate scores"
            )

        if metric_spec.languages is None or FRENCH_ISO_CODE in metric_spec.languages:
            assert metric_name in result.aggregate_scores.averages_by_language_and_metric[FRENCH_ISO_CODE], (
                f"Expected metric '{metric_name}' in French aggregate scores"
            )


def test_runner_output_flows_through_print_summary_table(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Seam test: runner-produced AggregateScores is consumed correctly by print_summary_table.

    This test catches key-name mismatches between what _compute_averages() produces
    and what print_summary_table() reads. Prior to the AggregateScores typed schema,
    these two sides could diverge silently because both sides used dict[str, Any].
    """
    from scripts.run_eval import print_summary_table

    example = GoldenExample(
        **_golden_example_kwargs(
            id=EXAMPLE_ID_EN_001,
            language=ENGLISH_ISO_CODE,
            expected_chunk_ids=[CHUNK_001],
        )
    )
    dataset = GoldenDataset(
        **_golden_dataset_kwargs(authors=[DEFAULT_AUTHOR], examples=[example])
    )

    mock_chain = Mock(spec=Runnable)
    mock_chain.invoke.return_value = ChatResponse(
        **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001])
    )

    # Use the real runner; its output feeds directly into print_summary_table
    result = run_eval(dataset, {DEFAULT_AUTHOR: mock_chain})
    print_summary_table(result)

    captured = capsys.readouterr()
    assert "OVERALL SCORES" in captured.out
    assert "OVERALL PASS RATE" in captured.out
    # At least one metric should appear in the per-metric block
    for metric_name in result.aggregate_scores.averages_by_metric:
        assert metric_name in captured.out


class TestCLIIntegration:
    """Integration tests for CLI script (scripts/run_eval.py).

    These tests verify the full CLI workflow including:
    - CLI argument parsing and defaults
    - File I/O (reading golden datasets, writing artifacts)
    - Integration with real eval runner and real metrics
    - Terminal output and error handling
    - Mock chain/LLM to avoid network calls

    The index/corpus check is stubbed to pass here; it is covered by
    TestCLIIndexCorpusCheck below.
    """

    @pytest.fixture(autouse=True)
    def _index_matches_corpus(self) -> Any:
        with patch("scripts.run_eval.verify_index_corpus_version", return_value=INDEX_CORPUS_VERSION):
            yield

    def test_cli_auto_discovery_workflow(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI with auto-discovery of golden dataset and artifact creation.

        Verifies:
        - Auto-discovery finds golden dataset in default directory
        - Real eval runner processes examples with real metrics
        - Mock chain avoids network calls
        - Artifact is saved to output directory
        - Summary is printed to stdout
        """
        # Arrange: Create golden dataset in default location
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        golden_path = _create_golden_dataset_file(
            directory=golden_dir,
            num_examples=2,
        )

        # Arrange: Output directory
        output_dir = tmp_path / "runs"

        # Arrange: Mock chain with predictable responses
        mock_chain = Mock(spec=Runnable)
        # Return perfect matches for both examples
        mock_chain.invoke.side_effect = [
            ChatResponse(
                **_chat_response_kwargs(
                    text="Test response 1",
                    retrieved_passage_ids=[CHUNK_001, CHUNK_002],
                    language=ENGLISH_ISO_CODE,
                )
            ),
            ChatResponse(
                **_chat_response_kwargs(
                    text="Test response 2",
                    retrieved_passage_ids=[CHUNK_001, CHUNK_002],
                    language=FRENCH_ISO_CODE,
                )
            ),
        ]

        # Act: Run CLI with auto-discovery (no --golden-path)
        with patch("sys.argv", ["run_eval.py"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.DEFAULT_EVAL_ARTIFACTS_PATH", output_dir), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()

        # Assert: Artifact file created
        artifact_files = list(output_dir.glob("*.json"))
        assert len(artifact_files) == 1, "Expected exactly one artifact file"

        # Assert: Artifact contains valid EvalRun
        saved_run = EvalRun.model_validate_json(artifact_files[0].read_text())

        _assert_valid_eval_run(saved_run)
        assert saved_run.golden_dataset.scope == DATASET_SCOPE
        assert saved_run.golden_dataset.authors == [DEFAULT_AUTHOR]
        assert len(saved_run.example_results) == 2

        # Assert: Summary printed to stdout
        captured = capsys.readouterr()
        assert "OVERALL SCORES" in captured.out
        assert "OVERALL PASS RATE" in captured.out

        # Assert: Chain was invoked for each example
        assert mock_chain.invoke.call_count == 2

    def test_cli_explicit_paths_workflow(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
    ) -> None:
        """Test CLI with explicit --golden-path and --output-path.

        Verifies:
        - Explicit golden path loads correct dataset
        - Custom output path is used for artifacts
        - Real eval runner and metrics work correctly
        """
        # Arrange: Create golden dataset at custom location
        custom_golden_dir = tmp_path / "custom" / "golden"
        custom_golden_dir.mkdir(parents=True)

        version, example_count = "9.5", 1
        golden_path = _create_golden_dataset_file(
            directory=custom_golden_dir,
            version=version,
            num_examples=example_count,
        )

        # Arrange: Custom output directory
        custom_output = tmp_path / "custom" / "output"

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(
                retrieved_passage_ids=[CHUNK_001, CHUNK_002],
            )
        )

        # Act: Run CLI with explicit paths
        with patch("sys.argv", [
                "run_eval.py",
                "--golden-path", str(golden_path),
                "--output-path", str(custom_output),
            ]), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()

        # Assert: Artifact created in custom output directory
        artifact_files = list(custom_output.glob("*.json"))
        assert len(artifact_files) == example_count

        # Assert: Artifact reflects custom dataset version
        saved_run = EvalRun.model_validate_json(artifact_files[0].read_text())
        _assert_valid_eval_run(saved_run)
        assert saved_run.golden_dataset.version == version

    def test_cli_verbose_logging(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI --verbose flag enables debug logging.

        Verifies:
        - --verbose flag is parsed correctly
        - Debug log messages appear in stderr
        """
        # Arrange: Create golden dataset
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=1)

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001, CHUNK_002])
        )

        # Act: Run with --verbose
        with patch("sys.argv", ["run_eval.py", "--verbose"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.DEFAULT_EVAL_ARTIFACTS_PATH", tmp_path / "runs"), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()

        # Assert: Debug logging messages appear
        captured = capsys.readouterr()
        assert "Verbose logging enabled" in captured.err or "DEBUG" in captured.err

    def test_cli_missing_golden_dataset_exits_gracefully(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI exits with helpful error when golden dataset not found.

        Verifies:
        - Missing dataset triggers FileNotFoundError
        - Error message is helpful and printed to stderr
        - Exit code is 1
        """
        # Arrange: Empty golden directory
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)

        # Act & Assert: CLI should exit with error
        with patch("sys.argv", ["run_eval.py"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.check_providers_or_exit"), \
             pytest.raises(SystemExit) as exc_info:
            from scripts.run_eval import main
            main()

        # Assert: Error exit code
        assert exc_info.value.code == 1

        # Assert: Helpful error message in stderr
        captured = capsys.readouterr()
        output = captured.err + captured.out
        assert "No golden dataset found" in output or "not found" in output.lower()

    def test_cli_artifact_filename_follows_timestamp_format(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
    ) -> None:
        """Test artifact filename follows YYYY-MM-DDTHH-MM-SS.json pattern.

        Verifies:
        - Artifact filename has ISO timestamp format
        - Filename has correct structure with 'T' separator
        """
        # Arrange: Create golden dataset
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=1)

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001])
        )

        # Arrange: Output directory
        output_dir = tmp_path / "runs"

        # Act: Run CLI
        with patch("sys.argv", ["run_eval.py"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.DEFAULT_EVAL_ARTIFACTS_PATH", output_dir), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()

        # Assert: Filename follows timestamp pattern
        artifact_files = list(output_dir.glob("*.json"))
        artifact_path = artifact_files[0]
        assert "T" in artifact_path.stem, "Filename should have ISO timestamp with 'T' separator"
        assert artifact_path.stem.count("-") == 4, "Filename should have 4 dashes (YYYY-MM-DDTHH-MM-SS)"
        assert artifact_path.suffix == ".json"

    def test_cli_summary_output_format(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test summary table is printed with correct format.

        Verifies:
        - Dataset metadata is displayed
        - Overall scores are shown
        - Pass rate is formatted correctly
        - Next steps are printed
        """
        # Arrange: Create golden dataset
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=2)

        # Arrange: Mock chain with perfect matches
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.side_effect = [
            ChatResponse(**_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001, CHUNK_002])),
            ChatResponse(**_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001, CHUNK_002])),
        ]

        # Act: Run CLI
        with patch("sys.argv", ["run_eval.py"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.DEFAULT_EVAL_ARTIFACTS_PATH", tmp_path / "runs"), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()

        # Assert: Summary components are present
        captured = capsys.readouterr()
        assert "EVALUATED DATASET:" in captured.out
        assert DATASET_SCOPE in captured.out
        assert "OVERALL SCORES" in captured.out
        assert "OVERALL PASS RATE" in captured.out
        assert "Evaluation complete" in captured.out
        assert "Next steps:" in captured.out

    def test_cli_production_defaults(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
    ) -> None:
        """Test CLI uses production defaults from src.configs.eval.

        Verifies:
        - DEFAULT_GOLDEN_DATASET_PATH is Path("evals/golden")
        - DEFAULT_EVAL_ARTIFACTS_PATH is Path("evals/runs")
        - These defaults are used when no CLI args provided
        """
        # Import and verify production constants
        from src.configs.eval import DEFAULT_GOLDEN_DATASET_PATH, DEFAULT_EVAL_ARTIFACTS_PATH
        assert DEFAULT_GOLDEN_DATASET_PATH == Path("evals/golden")
        assert DEFAULT_EVAL_ARTIFACTS_PATH == Path("evals/runs")

        # Arrange: Create golden dataset at production-relative path
        golden_dir = tmp_path / "evals" / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=1)

        # Arrange: Copy the real manifest to the default relative path, resolved before chdir
        import os
        import shutil
        real_manifest = Path("corpus/manifest.json").resolve()
        (tmp_path / "corpus").mkdir()
        shutil.copy(real_manifest, tmp_path / "corpus" / "manifest.json")

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001, CHUNK_002])
        )

        # Act: Run with no arguments, using production defaults
        original_cwd = os.getcwd()
        try:
            os.chdir(tmp_path)
            with patch("sys.argv", ["run_eval.py"]), \
                 patch("scripts.run_eval.build_chain", return_value=mock_chain), \
                 patch("scripts.run_eval.check_providers_or_exit"):
                from scripts.run_eval import main
                main()
        finally:
            os.chdir(original_cwd)

        # Assert: Artifact written to production default path
        output_dir = tmp_path / "evals" / "runs"
        assert output_dir.exists(), "Should create directory at DEFAULT_EVAL_ARTIFACTS_PATH"
        artifact_files = list(output_dir.glob("*.json"))
        assert len(artifact_files) == 1, "Should save artifact to production default path"

        # Assert: Artifact is valid
        saved_run = EvalRun.model_validate_json(artifact_files[0].read_text())

        _assert_valid_eval_run(saved_run)
        assert saved_run.golden_dataset.scope == DATASET_SCOPE
        assert saved_run.golden_dataset.version == DATASET_VERSION
        assert saved_run.golden_dataset.authors == [DEFAULT_AUTHOR]
        assert len(saved_run.example_results) == 1

    def test_cli_all_flags_combined(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI with all flags combined: custom paths + verbose.

        Verifies:
        - All flags work together correctly
        - Custom golden path is respected
        - Custom output path is used
        - Verbose logging is enabled
        """
        # Arrange: Create golden dataset at custom location
        custom_golden_dir = tmp_path / "my_custom_golden_dataset"
        custom_golden_dir.mkdir(parents=True)

        version, example_count = "10.0", 1
        golden_path = _create_golden_dataset_file(
            directory=custom_golden_dir,
            version=version,
            num_examples=example_count,
        )

        # Arrange: Custom output location (distinct from golden dir to avoid glob collision)
        custom_output = tmp_path / "custom_output"

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001])
        )

        # Act: Run with all flags
        with patch("sys.argv", [
                "run_eval.py",
                "--golden-path", str(golden_path),
                "--output-path", str(custom_output),
                "--verbose",
            ]), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()

        # Assert: Artifact in custom output
        artifact_files = list(custom_output.glob("*.json"))
        assert len(artifact_files) == example_count

        # Assert: Artifact reflects custom dataset
        saved_run = EvalRun.model_validate_json(artifact_files[0].read_text())
        _assert_valid_eval_run(saved_run)
        expected_identifier = f"{DATASET_SCOPE}_{DEFAULT_AUTHOR}_v{version}_{DATASET_DATE}"
        assert saved_run.golden_dataset.identifier == expected_identifier

        # Assert: Verbose logging enabled
        captured = capsys.readouterr()
        assert "Verbose logging enabled" in captured.err or "DEBUG" in captured.err

    def test_cli_multi_author_dataset_succeeds(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI successfully processes dataset with multiple authors.

        Verifies:
        - Multi-author datasets are loaded correctly
        - Chain is built for each author
        - Eval runs successfully with multiple authors
        - Summary displays multiple authors
        """
        from src.configs.authors import AUTHOR_CONFIGS, AuthorConfig
        from tests.fake_authors import FAKE_AUTHOR_A, FAKE_AUTHOR_B

        # Arrange: Create fake author configs for validation
        # We need to patch AUTHOR_CONFIGS to include fake authors so that:
        # 1. GoldenExample validation passes when creating test data
        # 2. build_chain validation passes when building chains
        fake_author_configs = AUTHOR_CONFIGS.copy()
        fake_author_configs[FAKE_AUTHOR_A] = AuthorConfig(
            prompt_factory=lambda: Mock(),  # Not used in this test
            exit_message="Test exit message A",
        )
        fake_author_configs[FAKE_AUTHOR_B] = AuthorConfig(
            prompt_factory=lambda: Mock(),  # Not used in this test
            exit_message="Test exit message B",
        )

        # Arrange: Create multi-author golden dataset with mocked AUTHOR_CONFIGS
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)

        # Create dataset with multiple authors manually to control author list
        authors = [FAKE_AUTHOR_A, FAKE_AUTHOR_B]

        # Patch AUTHOR_CONFIGS during GoldenExample creation
        with patch("src.configs.authors.AUTHOR_CONFIGS", fake_author_configs):
            examples = [
                GoldenExample(
                    **_golden_example_kwargs(
                        id="example_0",
                        question=QUESTION_EN_001,
                        author=FAKE_AUTHOR_A,
                        language=ENGLISH_ISO_CODE,
                    )
                ),
                GoldenExample(
                    **_golden_example_kwargs(
                        id="example_1",
                        question=QUESTION_EN_002,
                        author=FAKE_AUTHOR_B,
                        language=ENGLISH_ISO_CODE,
                    )
                ),
            ]
            dataset = GoldenDataset(
                **_golden_dataset_kwargs(
                    authors=sorted(authors),
                    examples=examples,
                )
            )

        authors_str = "_".join(sorted(authors))
        golden_path = golden_dir / f"{DATASET_SCOPE}_{authors_str}_v{DATASET_VERSION}_{DATASET_DATE}.json"
        golden_path.write_text(dataset.model_dump_json(indent=2))

        # Arrange: Mock chains for both authors
        mock_chain_a = Mock(spec=Runnable)
        mock_chain_a.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001])
        )
        mock_chain_b = Mock(spec=Runnable)
        mock_chain_b.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_002])
        )

        def build_chain_for_author(author: str, **kwargs):
            if author == FAKE_AUTHOR_A:
                return mock_chain_a
            return mock_chain_b

        # Act: Run with explicit golden path (multi-author not auto-discovered)
        # Patch AUTHOR_CONFIGS again during main() execution for build_chain validation
        with patch("sys.argv", ["run_eval.py", "--golden-path", str(golden_path)]), \
             patch("scripts.run_eval.DEFAULT_EVAL_ARTIFACTS_PATH", tmp_path / "runs"), \
             patch("scripts.run_eval.build_chain", side_effect=build_chain_for_author), \
             patch("scripts.run_eval.check_providers_or_exit"), \
             patch("src.configs.authors.AUTHOR_CONFIGS", fake_author_configs):
            from scripts.run_eval import main
            main()

        # Assert: Eval succeeds
        artifact_files = list((tmp_path / "runs").glob("*.json"))
        assert len(artifact_files) == 1

        # Assert: Artifact reflects multi-author dataset
        # Patch AUTHOR_CONFIGS so re-validation of embedded GoldenDataset passes
        with patch("src.configs.authors.AUTHOR_CONFIGS", fake_author_configs):
            saved_run = EvalRun.model_validate_json(artifact_files[0].read_text())
        _assert_valid_eval_run(saved_run)
        assert set(saved_run.golden_dataset.authors) == {FAKE_AUTHOR_A, FAKE_AUTHOR_B}

        # Assert: Summary displays both authors
        captured = capsys.readouterr()
        assert FAKE_AUTHOR_A in captured.out or "condorcet" in captured.out
        assert FAKE_AUTHOR_B in captured.out or "wollstonecraft" in captured.out

    def test_cli_provider_unavailable_exits_early(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI exits when a provider is unavailable.

        Verifies:
        - check_providers_or_exit raises SystemExit
        - Error exit code is 1
        """
        # Arrange: Mock provider check to raise SystemExit
        def mock_check_providers(logger):
            raise SystemExit(1)

        # Act & Assert: CLI should exit with error
        with patch("sys.argv", ["run_eval.py"]), \
             patch("scripts.run_eval.check_providers_or_exit", side_effect=mock_check_providers), \
             pytest.raises(SystemExit) as exc_info:
            from scripts.run_eval import main
            main()

        # Assert: Error exit code
        assert exc_info.value.code == 1

    def test_cli_mistral_provider_without_key_exits_before_eval(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test the real startup check stops the eval when Mistral is selected and no key is set."""
        import scripts.run_eval

        # Set after import, because importing the script loads .env and may set a real key
        monkeypatch.setenv("LLM_PROVIDER", "mistral")
        monkeypatch.setenv("EMBEDDING_PROVIDER", "mistral")
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

        golden_dir = tmp_path / "golden"
        golden_dir.mkdir()
        golden_path = _create_golden_dataset_file(directory=golden_dir, num_examples=1)
        output_dir = tmp_path / "runs"
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001])
        )

        with patch("sys.argv", [
                "run_eval.py",
                "--golden-path", str(golden_path),
                "--output-path", str(output_dir),
            ]), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             pytest.raises(SystemExit) as exc_info:
            scripts.run_eval.main()

        assert exc_info.value.code == 1
        assert "MISTRAL_API_KEY" in capsys.readouterr().err
        assert not list(output_dir.glob("*.json"))

    def test_cli_permission_error_exits_gracefully(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI exits gracefully on permission error for output directory.

        Verifies:
        - Read-only output directory triggers error
        - Error message is helpful
        - Exit code is 1
        """
        import os
        import stat

        # Arrange: Create golden dataset
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=1)

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001])
        )

        # Arrange: Read-only output directory
        output_dir = tmp_path / "readonly_output"
        output_dir.mkdir(parents=True)
        os.chmod(output_dir, stat.S_IRUSR | stat.S_IXUSR)  # Read + execute only

        try:
            # Act & Assert: CLI should exit with error
            with patch("sys.argv", ["run_eval.py"]), \
                 patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
                 patch("scripts.run_eval.DEFAULT_EVAL_ARTIFACTS_PATH", output_dir), \
                 patch("scripts.run_eval.build_chain", return_value=mock_chain), \
                 patch("scripts.run_eval.check_providers_or_exit"), \
                 pytest.raises(SystemExit) as exc_info:
                from scripts.run_eval import main
                main()

            # Assert: Error exit code
            assert exc_info.value.code == 1

            # Assert: Error message mentions permission
            captured = capsys.readouterr()
            output = captured.err + captured.out
            assert "permission" in output.lower() or "denied" in output.lower()

        finally:
            # Cleanup: Restore permissions
            os.chmod(output_dir, stat.S_IRWXU)

    def test_cli_chain_building_failure_exits_gracefully(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI exits gracefully when chain building fails.

        Verifies:
        - Exception during build_chain is caught
        - Error message is displayed
        - Exit code is 1
        """
        # Arrange: Create golden dataset
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=1)

        # Arrange: Mock build_chain to raise exception
        def mock_build_chain_failing(**kwargs):
            raise RuntimeError("Failed to initialize chain")

        # Act & Assert: CLI should exit with error
        with patch("sys.argv", ["run_eval.py"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.build_chain", side_effect=mock_build_chain_failing), \
             patch("scripts.run_eval.check_providers_or_exit"), \
             pytest.raises(SystemExit) as exc_info:
            from scripts.run_eval import main
            main()

        # Assert: Error exit code
        assert exc_info.value.code == 1

        # Assert: Error message displayed
        captured = capsys.readouterr()
        output = captured.err + captured.out
        assert "error" in output.lower()

    def test_cli_os_error_during_save_exits_gracefully(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI exits gracefully on OSError during save (e.g., disk full).

        Verifies:
        - OSError during save_eval_run is caught
        - Error message is helpful
        - Exit code is 1
        """
        # Arrange: Create golden dataset
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=1)

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001])
        )

        # Arrange: Mock save_eval_run to raise OSError
        def mock_save_failing(eval_run, output_dir):
            raise OSError("No space left on device")

        # Act & Assert: CLI should exit with error
        with patch("sys.argv", ["run_eval.py"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"), \
             patch("scripts.run_eval.save_eval_run", side_effect=mock_save_failing), \
             pytest.raises(SystemExit) as exc_info:
            from scripts.run_eval import main
            main()

        # Assert: Error exit code
        assert exc_info.value.code == 1

        # Assert: Error message displayed
        captured = capsys.readouterr()
        output = captured.err + captured.out
        assert "no space" in output.lower() or "error" in output.lower()

    def test_cli_eval_run_failure_exits_gracefully(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test CLI exits gracefully when eval execution fails.

        Verifies:
        - Exception during run_eval is caught
        - Error message is displayed
        - Exit code is 1
        """
        # Arrange: Create golden dataset
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=1)

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001])
        )

        # Arrange: Mock run_eval to raise exception
        def mock_run_eval_failing(golden_dataset, author_chains):
            raise RuntimeError("Evaluation failed")

        # Act & Assert: CLI should exit with error
        with patch("sys.argv", ["run_eval.py"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"), \
             patch("scripts.run_eval.run_eval", side_effect=mock_run_eval_failing), \
             pytest.raises(SystemExit) as exc_info:
            from scripts.run_eval import main
            main()

        # Assert: Error exit code
        assert exc_info.value.code == 1

        # Assert: Error message displayed
        captured = capsys.readouterr()
        output = captured.err + captured.out
        assert "error" in output.lower()

    def test_cli_error_messages_use_stderr(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test error messages are written to stderr, not stdout.

        Verifies:
        - Error messages appear in stderr
        - Stdout is not polluted with errors
        """
        # Arrange: Empty golden directory to trigger error
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)

        # Act: Run - should fail
        with patch("sys.argv", ["run_eval.py"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.check_providers_or_exit"), \
             pytest.raises(SystemExit):
            from scripts.run_eval import main
            main()

        # Assert: Error appears in stderr
        captured = capsys.readouterr()
        assert "ERROR" in captured.err or "not found" in captured.err.lower()

    def test_cli_threshold_override_applies_to_all_metrics(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test --threshold flag overrides threshold for all metrics.

        Verifies:
        - --threshold flag is parsed correctly
        - Override applies to all registered metrics
        - effective_thresholds in EvalRun reflects the override
        """
        # Arrange: Create golden dataset
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=1)

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001, CHUNK_002])
        )

        # Arrange: Output directory
        output_dir = tmp_path / "runs"

        # Act: Run with --threshold 0.95
        custom_threshold = 0.95
        with patch("sys.argv", ["run_eval.py", "--threshold", str(custom_threshold)]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.DEFAULT_EVAL_ARTIFACTS_PATH", output_dir), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()

        # Assert: Artifact created
        artifact_files = list(output_dir.glob("*.json"))
        assert len(artifact_files) == 1

        # Assert: All metrics in effective_thresholds use the override value
        saved_run = EvalRun.model_validate_json(artifact_files[0].read_text())
        _assert_valid_eval_run(saved_run)
        for metric_name, threshold in saved_run.effective_thresholds.items():
            assert threshold == custom_threshold, (
                f"Expected threshold {custom_threshold} for metric '{metric_name}', "
                f"got {threshold}"
            )

        # Assert: Log message confirms override
        captured = capsys.readouterr()
        assert f"Overriding all metric thresholds to: {custom_threshold}" in captured.err

    def test_cli_threshold_validation_rejects_out_of_range_values(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Test --threshold flag rejects values outside [0.0, 1.0] range.

        Verifies:
        - Values < 0.0 are rejected
        - Values > 1.0 are rejected
        - Helpful error message is shown
        - Exit code is 1
        """
        # Test threshold > 1.0
        high_threshold = "1.5"
        with patch("sys.argv", ["run_eval.py", "--threshold", f"{high_threshold}"]), \
             pytest.raises(SystemExit) as exc_info:
            from scripts.run_eval import main
            main()

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "must be between 0.0 and 1.0" in captured.err
        assert high_threshold in captured.err

        # Test threshold < 0.0
        low_threshold = "-0.1"
        with patch("sys.argv", ["run_eval.py", "--threshold", f"{low_threshold}"]), \
             pytest.raises(SystemExit) as exc_info:
            from scripts.run_eval import main
            main()

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "must be between 0.0 and 1.0" in captured.err
        assert low_threshold in captured.err

    def test_cli_threshold_boundary_values_are_accepted(
        self,
        tmp_path: Path,
        fake_chat_model: FakeChatModel,
    ) -> None:
        """Test --threshold accepts boundary values 0.0 and 1.0.

        Verifies:
        - --threshold 0.0 is valid
        - --threshold 1.0 is valid
        """
        # Arrange: Create golden dataset
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir(parents=True)
        _create_golden_dataset_file(directory=golden_dir, num_examples=1)

        # Arrange: Mock chain
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(
            **_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001])
        )

        # Arrange: Output directory
        output_dir = tmp_path / "runs"

        # Test threshold = 0.0
        zero_threshold  = 0.0
        with patch("sys.argv", ["run_eval.py", "--threshold", f"{zero_threshold}"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.DEFAULT_EVAL_ARTIFACTS_PATH", output_dir), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()

        # Assert: Artifact created with 0.0 thresholds
        artifact_files = list(output_dir.glob("*.json"))
        assert len(artifact_files) == 1
        saved_run = EvalRun.model_validate_json(artifact_files[0].read_text())
        _assert_valid_eval_run(saved_run)
        for threshold in saved_run.effective_thresholds.values():
            assert threshold == zero_threshold

        # Clear output for next test
        for f in artifact_files:
            f.unlink()

        # Test threshold = 1.0
        one_threshold = 1.0
        with patch("sys.argv", ["run_eval.py", "--threshold", f"{one_threshold}"]), \
             patch("scripts.run_eval.DEFAULT_GOLDEN_DATASET_PATH", golden_dir), \
             patch("scripts.run_eval.DEFAULT_EVAL_ARTIFACTS_PATH", output_dir), \
             patch("scripts.run_eval.build_chain", return_value=mock_chain), \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()

        # Assert: Artifact created with 1.0 thresholds
        artifact_files = list(output_dir.glob("*.json"))
        assert len(artifact_files) == 1
        saved_run = EvalRun.model_validate_json(artifact_files[0].read_text())
        _assert_valid_eval_run(saved_run)
        for threshold in saved_run.effective_thresholds.values():
            assert threshold == one_threshold



class TestCLIIndexCorpusCheck:
    """The CLI refuses to score an index built from a different corpus (real tmp Chroma)."""

    @pytest.fixture
    def cli_env(
        self,
        tmp_path: Path,
        stamp_db_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        write_test_manifest: Callable[[Path, str], str],
    ) -> dict[str, Any]:
        golden_dir = tmp_path / "golden"
        golden_dir.mkdir()
        golden_path = _create_golden_dataset_file(directory=golden_dir, num_examples=1)
        (tmp_path / "corpus").mkdir()
        manifest_version = write_test_manifest(tmp_path / "corpus" / "manifest.json", "aa")
        # The default manifest path is relative to the working directory
        monkeypatch.chdir(tmp_path)
        return {
            "argv": ["run_eval.py", "--golden-path", str(golden_path), "--output-path", str(tmp_path / "runs")],
            "output_dir": tmp_path / "runs",
            "manifest_version": manifest_version,
        }

    def _build_index(self, chunks: list[Any], version: str | None) -> None:
        embed_and_store(chunks=chunks, embeddings=FakeEmbeddings(), corpus_version=version)

    def _run_cli(self, argv: list[str], chain: Mock) -> Mock:
        with patch("sys.argv", argv), \
             patch("scripts.run_eval.build_chain", return_value=chain) as build, \
             patch("scripts.run_eval.check_providers_or_exit"):
            from scripts.run_eval import main
            main()
        return build

    def test_matching_index_produces_artifact_carrying_the_index_version(
        self, cli_env: dict[str, Any], sample_index_chunks: list[Any]
    ) -> None:
        self._build_index(sample_index_chunks, cli_env["manifest_version"])
        chain = Mock(spec=Runnable)
        chain.invoke.return_value = ChatResponse(**_chat_response_kwargs(retrieved_passage_ids=[CHUNK_001]))

        self._run_cli(cli_env["argv"], chain)

        artifacts = list(cli_env["output_dir"].glob("*.json"))
        assert len(artifacts) == 1
        saved = EvalRun.model_validate_json(artifacts[0].read_text())
        assert saved.system_snapshot.corpus_version == cli_env["manifest_version"]

    @pytest.mark.parametrize("index_version", [OTHER_CORPUS_VERSION, None])
    def test_mismatched_or_unstamped_index_exits_before_scoring(
        self,
        cli_env: dict[str, Any],
        sample_index_chunks: list[Any],
        index_version: str | None,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        self._build_index(sample_index_chunks, index_version)
        chain = Mock(spec=Runnable)

        with pytest.raises(SystemExit) as exc_info:
            self._run_cli(cli_env["argv"], chain)

        assert exc_info.value.code == 1
        err = capsys.readouterr().err
        assert "embed_and_store.py" in err
        if index_version is None:
            assert "predates corpus versioning" in err
        else:
            assert index_version in err
            assert cli_env["manifest_version"] in err
        chain.invoke.assert_not_called()
        assert not list(cli_env["output_dir"].glob("*.json"))

    def test_mismatch_does_not_even_build_chains(
        self, cli_env: dict[str, Any], sample_index_chunks: list[Any]
    ) -> None:
        self._build_index(sample_index_chunks, OTHER_CORPUS_VERSION)
        chain = Mock(spec=Runnable)

        with patch("sys.argv", cli_env["argv"]), \
             patch("scripts.run_eval.build_chain", return_value=chain) as build, \
             patch("scripts.run_eval.check_providers_or_exit"), \
             pytest.raises(SystemExit):
            from scripts.run_eval import main
            main()

        build.assert_not_called()

    def test_missing_index_exits_telling_user_to_embed(
        self, cli_env: dict[str, Any], capsys: pytest.CaptureFixture[str]
    ) -> None:
        chain = Mock(spec=Runnable)

        with pytest.raises(SystemExit) as exc_info:
            self._run_cli(cli_env["argv"], chain)

        assert exc_info.value.code == 1
        assert "embed_and_store.py" in capsys.readouterr().err
        chain.invoke.assert_not_called()
