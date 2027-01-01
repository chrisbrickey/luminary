"""Unit tests for evaluation runner"""

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from langchain_core.runnables import Runnable

from tests.fake_authors import FAKE_AUTHOR_A, FAKE_AUTHOR_B
from src.configs.common import ENGLISH_ISO_CODE, FRENCH_ISO_CODE
from src.eval.metrics.base import MetricSpec, FALLBACK_THRESHOLD
from src.schemas.chat import ChatResponse
from src.eval.runner import get_system_snapshot
from src.schemas.eval import EvalRun, GoldenDataset, GoldenExample, MetricResult, SystemSnapshot
from src.utils.corpus_manifest import CorpusManifest, compute_corpus_version, write_manifest
from src.utils.ollama_health import OllamaRuntimeState


# -- Shared test constants and methods ---

# Example identifiers
EXAMPLE_ID_001 = "example_001"
EXAMPLE_ID_002 = "example_002"
EXAMPLE_ID_003 = "example_003"
QUESTION_001 = "What is tolerance?"
QUESTION_002 = "Qu'est-ce que la tolérance?"
QUESTION_003 = "What is reason?"

# Use centralized fake author constants from conftest
TEST_AUTHOR_1 = FAKE_AUTHOR_A
TEST_AUTHOR_2 = FAKE_AUTHOR_B

# Chunk and dataset identifiers
CHUNK_001 = "chunk_001"
CHUNK_002 = "chunk_002"
DATASET_SCOPE = "persona"
DATASET_VERSION = "7.0"
DATASET_DATE = "2029-05-09"
DATASET_IDENTIFIER = f"{DATASET_SCOPE}_{TEST_AUTHOR_1}_v{DATASET_VERSION}_{DATASET_DATE}"

# Metric names
METRIC_NAME = "test_metric"
METRIC_NAME_2 = "test_metric_2"


def _golden_example_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return default GoldenExample kwargs, with optional overrides."""
    defaults: dict[str, Any] = {
        "id": EXAMPLE_ID_001,
        "question": QUESTION_001,
        "author": TEST_AUTHOR_1,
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
        "description": "test dataset for evaluation",
        "examples": [],
    }
    defaults.update(overrides)
    return defaults


def _chat_response_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return default ChatResponse kwargs, with optional overrides."""
    defaults: dict[str, Any] = {
        "text": "Sample response.",
        "retrieved_passage_ids": [CHUNK_001, CHUNK_002],
        "retrieved_contexts": ["Context 1", "Context 2"],
        "retrieved_source_titles": ["Source A"],
        "language": ENGLISH_ISO_CODE,
    }
    defaults.update(overrides)
    return defaults


def _metric_result_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return default MetricResult kwargs, with optional overrides."""
    defaults: dict[str, Any] = {
        "name": "test_metric",
        "score": 0.9,
        "details": {},
    }
    defaults.update(overrides)
    return defaults


@pytest.fixture(autouse=True)
def _mock_authors(mock_author_configs):
    """Apply author mocking to all tests in this file."""


class TestRunEval:
    """Tests for run_eval() function."""

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_returns_eval_run(
        self, mock_registry: Mock
    ) -> None:
        """Run eval with mocked chain returns EvalRun with correct structure."""
        # Arrange
        mock_compute = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=1.0
        )))
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        example = GoldenExample(**_golden_example_kwargs())
        dataset = GoldenDataset(**_golden_dataset_kwargs(authors=[TEST_AUTHOR_1], examples=[example]))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        # Import here to avoid circular dependency during collection
        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        # Assert
        assert isinstance(result, EvalRun)

        # Dataset identification - verify EvalRun embeds GoldenDataset
        assert result.golden_dataset.model_dump() == dataset.model_dump()

        # Results structure
        assert len(result.example_results) == 1
        assert isinstance(result.aggregate_scores.averages_by_metric, dict)
        assert 0.0 <= result.overall_pass_rate <= 1.0
        assert METRIC_NAME in result.effective_thresholds
        assert result.effective_thresholds[METRIC_NAME] == FALLBACK_THRESHOLD

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_invokes_chain_per_example(
        self, mock_registry: Mock
    ) -> None:
        """Chain.invoke called once per example."""
        # Arrange
        mock_compute = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.8
        )))
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        example1 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_001))
        example2 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_002))
        example3 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_003))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example1, example2, example3]
        ))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        run_eval(dataset, chains)

        # Assert
        assert mock_chain.invoke.call_count == 3

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_applies_language_specific_metrics(
        self, mock_registry: Mock
    ) -> None:
        """All languages are processed.
        This test will be more meaningful when faithfulness metrics are added.
        """
        mock_compute = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.9
        )))
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        example_en_1 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_001, language=ENGLISH_ISO_CODE, question=QUESTION_001
        ))
        example_fr_1 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_002, language=FRENCH_ISO_CODE, question=QUESTION_002
        ))
        example_en_2 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_003, language=ENGLISH_ISO_CODE, question=QUESTION_003
        ))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example_en_1, example_fr_1, example_en_2]
        ))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        # Assert all languages processed and recorded
        assert len(result.example_results) == 3
        assert result.example_results[0].language == ENGLISH_ISO_CODE
        assert result.example_results[1].language == FRENCH_ISO_CODE
        assert result.example_results[2].language == ENGLISH_ISO_CODE

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_aggregates_scores(
        self, mock_registry: Mock
    ) -> None:
        """Aggregate scores are present."""
        # Arrange
        mock_compute = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.85
        )))
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        example_en_1 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_001, language=ENGLISH_ISO_CODE, question=QUESTION_001
        ))
        example_fr_1 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_002, language=FRENCH_ISO_CODE, question=QUESTION_002
        ))
        example_en_2 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_003, language=ENGLISH_ISO_CODE, question=QUESTION_003
        ))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example_en_1, example_fr_1, example_en_2]
        ))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        assert isinstance(result.aggregate_scores.averages_by_metric, dict)
        assert ENGLISH_ISO_CODE in result.aggregate_scores.averages_by_language_and_metric
        assert FRENCH_ISO_CODE in result.aggregate_scores.averages_by_language_and_metric

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_calculates_pass_rate(
        self, mock_registry: Mock
    ) -> None:
        """Calculates overall pass rate correctly.
        e.g. 2 of 3 examples pass the threshold → overall_pass_rate ≈ 0.67."""
        # Arrange - return different scores for different examples
        scores = [0.9, 0.5, 0.85]  # 2 pass (>= 0.8), 1 fail
        mock_compute = Mock(side_effect=[
            MetricResult(**_metric_result_kwargs(name=METRIC_NAME, score=s))
            for s in scores
        ])

        # Create MetricSpec once and reuse it
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )

        # __iter__ must return a new iterator each time it's called
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        example1 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_001))
        example2 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_002))
        example3 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_003))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example1, example2, example3]
        ))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        # Assert
        # 1 metric: per-metric pass rate = 2/3; mean of 1 metric = 0.667
        assert result.overall_pass_rate == pytest.approx(0.667, abs=0.01)
        # overall_average: mean of per-metric averages = (0.9 + 0.5 + 0.85) / 3 = 0.75
        assert result.overall_average == pytest.approx(0.75, abs=0.01)
        assert result.example_results[0].passed is True # 0.9 >= 0.8 -> pass
        assert result.example_results[1].passed is False # 0.5 < 0.8 -> fail
        assert result.example_results[2].passed is True # 0.85 >= 0.8 -> pass

    @patch("src.eval.runner.get_system_snapshot")
    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_captures_system_snapshot(
        self, mock_registry: Mock, mock_get_system_snapshot: Mock
    ) -> None:
        """system_snapshot has chat_model, commit fields."""
        # Arrange
        chat_model: str = "test-model-v2"
        commit: str = "abc123def456"
        mock_compute = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=1.0
        )))
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        from src.schemas.eval import SystemSnapshot
        expected_system_snapshot = SystemSnapshot(
            commit=commit,
            chat_model=chat_model,
            embedding_model="test-embedding",
            retrieval_chunk_count="6",
            retrieval_chunk_size="800",
        )
        mock_get_system_snapshot.return_value = expected_system_snapshot

        example = GoldenExample(**_golden_example_kwargs())
        dataset = GoldenDataset(**_golden_dataset_kwargs(authors=[TEST_AUTHOR_1], examples=[example]))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        # Assert
        #  run_eval() calls get_system_snapshot(); if it didn't, the mock wouldn't be hit
        #  run_eval() uses the return value instead of ignoring it
        #  run_eval() assigns it to the correct field
        assert result.system_snapshot == expected_system_snapshot

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_uses_custom_metric_thresholds(
        self, mock_registry: Mock
    ) -> None:
        """Custom metric thresholds override defaults and are recorded in EvalRun."""
        # Arrange - return different scores for different examples
        scores = [0.75, 0.65, 0.85]  # With threshold 0.7: 2 pass, 1 fail
        mock_compute = Mock(side_effect=[
            MetricResult(**_metric_result_kwargs(name=METRIC_NAME, score=s))
            for s in scores
        ])

        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
            default_threshold=0.8,  # Default is 0.8
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        example1 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_001))
        example2 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_002))
        example3 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_003))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example1, example2, example3]
        ))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act - override threshold to 0.7 (lower than 0.8 of FALLBACK_THRESHOLD)
        custom_thresholds = {METRIC_NAME: 0.7}
        result = run_eval(dataset, chains, override_thresholds=custom_thresholds)

        # Assert - verify custom threshold is used for pass/fail
        # With threshold 0.7: 0.75 passes, 0.65 fails, 0.85 passes
        assert result.example_results[0].passed is True  # 0.75 >= 0.7 -> pass
        assert result.example_results[1].passed is False  # 0.65 < 0.7 -> fail
        assert result.example_results[2].passed is True  # 0.85 >= 0.7 -> pass
        # 1 metric: per-metric pass rate = 2/3; mean of 1 metric = 0.667
        assert result.overall_pass_rate == pytest.approx(0.667, abs=0.01)
        # overall_average: (0.75 + 0.65 + 0.85) / 3 = 0.75
        assert result.overall_average == pytest.approx(0.75, abs=0.01)

        # Assert - verify custom threshold is recorded in EvalRun
        assert result.effective_thresholds[METRIC_NAME] == 0.7

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_computes_all_registered_metrics(
        self, mock_registry: Mock
    ) -> None:
        """All registered metrics are computed for each example."""
        # Arrange - create two metrics
        mock_compute_1 = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.9
        )))
        mock_compute_2 = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME_2, score=0.85
        )))

        metric_spec_1 = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute_1,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        metric_spec_2 = MetricSpec(
            name=METRIC_NAME_2,
            compute=mock_compute_2,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec_1, metric_spec_2]))

        example1 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_001))
        example2 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_002))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example1, example2]
        ))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        # Assert - both metrics computed for each example
        assert mock_compute_1.call_count == 2  # Called once per example
        assert mock_compute_2.call_count == 2  # Called once per example

        # Assert - both metric results appear in each example's results
        for example_result in result.example_results:
            metric_names = [mr.name for mr in example_result.metrics]
            assert METRIC_NAME in metric_names
            assert METRIC_NAME_2 in metric_names

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_aggregates_multiple_metrics(
        self, mock_registry: Mock
    ) -> None:
        """Aggregate scores include all metrics."""
        # Arrange - create two metrics with different scores
        mock_compute_1 = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.9
        )))
        mock_compute_2 = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME_2, score=0.7
        )))

        metric_spec_1 = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute_1,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        metric_spec_2 = MetricSpec(
            name=METRIC_NAME_2,
            compute=mock_compute_2,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec_1, metric_spec_2]))

        example = GoldenExample(**_golden_example_kwargs())
        dataset = GoldenDataset(**_golden_dataset_kwargs(authors=[TEST_AUTHOR_1], examples=[example]))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        assert METRIC_NAME in result.aggregate_scores.averages_by_metric
        assert METRIC_NAME_2 in result.aggregate_scores.averages_by_metric

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_pass_fail_requires_all_metrics_pass(
        self, mock_registry: Mock
    ) -> None:
        """Example passes only if ALL metrics pass their thresholds."""
        # Arrange - create two metrics with different scores for different examples
        # Example 1: both pass (0.9, 0.85) >= 0.8
        # Example 2: one passes, one fails (0.9, 0.7) - one < 0.8
        # Example 3: both fail (0.5, 0.6) < 0.8
        scores_metric_1 = [0.9, 0.9, 0.5]
        scores_metric_2 = [0.85, 0.7, 0.6]

        mock_compute_1 = Mock(side_effect=[
            MetricResult(**_metric_result_kwargs(name=METRIC_NAME, score=s))
            for s in scores_metric_1
        ])
        mock_compute_2 = Mock(side_effect=[
            MetricResult(**_metric_result_kwargs(name=METRIC_NAME_2, score=s))
            for s in scores_metric_2
        ])

        metric_spec_1 = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute_1,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        metric_spec_2 = MetricSpec(
            name=METRIC_NAME_2,
            compute=mock_compute_2,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec_1, metric_spec_2]))

        example1 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_001))
        example2 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_002))
        example3 = GoldenExample(**_golden_example_kwargs(id=EXAMPLE_ID_003))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example1, example2, example3]
        ))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        # Assert - only example 1 passes (both metrics >= 0.8)
        assert result.example_results[0].passed is True   # Both pass: 0.9, 0.85
        assert result.example_results[1].passed is False  # One fails: 0.9, 0.7
        assert result.example_results[2].passed is False  # Both fail: 0.5, 0.6
        # metric_1 pass rate: 2/3; metric_2 pass rate: 1/3; mean = 0.5
        assert result.overall_pass_rate == pytest.approx(0.5, abs=0.01)
        # overall_average: metric_1 avg=(0.9+0.9+0.5)/3≈0.767; metric_2 avg=(0.85+0.7+0.6)/3≈0.717; mean≈0.742
        assert result.overall_average == pytest.approx(0.742, abs=0.01)

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_records_thresholds_for_all_metrics(
        self, mock_registry: Mock
    ) -> None:
        """Effective thresholds recorded for all metrics."""
        # Arrange - create two metrics with different default thresholds
        mock_compute_1 = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.9
        )))
        mock_compute_2 = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME_2, score=0.85
        )))

        metric_spec_1 = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute_1,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
            default_threshold=0.8,
        )
        metric_spec_2 = MetricSpec(
            name=METRIC_NAME_2,
            compute=mock_compute_2,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
            default_threshold=0.75,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec_1, metric_spec_2]))

        example = GoldenExample(**_golden_example_kwargs())
        dataset = GoldenDataset(**_golden_dataset_kwargs(authors=[TEST_AUTHOR_1], examples=[example]))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        # Assert - both thresholds recorded
        assert METRIC_NAME in result.effective_thresholds
        assert METRIC_NAME_2 in result.effective_thresholds
        assert result.effective_thresholds[METRIC_NAME] == 0.8
        assert result.effective_thresholds[METRIC_NAME_2] == 0.75

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_filters_metrics_by_language(
        self, mock_registry: Mock
    ) -> None:
        """Metrics with language restrictions only apply to matching examples."""
        # Arrange - create two metrics
        # Metric 1: English-only
        # Metric 2: All languages (None)
        mock_compute_1 = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.9
        )))
        mock_compute_2 = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME_2, score=0.85
        )))

        metric_spec_1 = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute_1,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=[ENGLISH_ISO_CODE],  # English only
        )
        metric_spec_2 = MetricSpec(
            name=METRIC_NAME_2,
            compute=mock_compute_2,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,  # All languages
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec_1, metric_spec_2]))

        example_en = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_001, language=ENGLISH_ISO_CODE, question=QUESTION_001
        ))
        example_fr = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_002, language=FRENCH_ISO_CODE, question=QUESTION_002
        ))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example_en, example_fr]
        ))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        # Assert - English example has both metrics
        en_result = result.example_results[0]
        en_metric_names = [mr.name for mr in en_result.metrics]
        assert METRIC_NAME in en_metric_names     # English-only metric applies
        assert METRIC_NAME_2 in en_metric_names   # All-language metric applies

        # Assert - French example has only the all-language metric
        fr_result = result.example_results[1]
        fr_metric_names = [mr.name for mr in fr_result.metrics]
        assert METRIC_NAME not in fr_metric_names  # English-only metric skipped
        assert METRIC_NAME_2 in fr_metric_names    # All-language metric applies

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_routes_to_correct_chain_per_author(
        self, mock_registry: Mock
    ) -> None:
        """Each example routes to its corresponding author's chain."""
        # Arrange - create metric
        mock_compute = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.9
        )))
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        # Create examples for two different authors
        example1 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_001, author=TEST_AUTHOR_1
        ))
        example2 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_002, author=TEST_AUTHOR_2
        ))
        example3 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_003, author=TEST_AUTHOR_1
        ))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1, TEST_AUTHOR_2],
            examples=[example1, example2, example3]
        ))

        # Create two distinct mock chains with different responses
        mock_chain_1 = Mock(spec=Runnable)
        mock_chain_1.invoke.return_value = ChatResponse(**_chat_response_kwargs(
            text="Response from chain 1"
        ))

        mock_chain_2 = Mock(spec=Runnable)
        mock_chain_2.invoke.return_value = ChatResponse(**_chat_response_kwargs(
            text="Response from chain 2"
        ))

        chains = {
            TEST_AUTHOR_1: mock_chain_1,
            TEST_AUTHOR_2: mock_chain_2,
        }

        from src.eval.runner import run_eval

        # Act
        result = run_eval(dataset, chains)

        # Assert - chain 1 called twice (for example1 and example3)
        assert mock_chain_1.invoke.call_count == 2

        # Assert - chain 2 called once (for example2)
        assert mock_chain_2.invoke.call_count == 1

        # Assert - responses match expected chains
        assert result.example_results[0].response.text == "Response from chain 1"
        assert result.example_results[1].response.text == "Response from chain 2"
        assert result.example_results[2].response.text == "Response from chain 1"

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_validates_missing_chains(
        self, mock_registry: Mock
    ) -> None:
        """ValueError raised if required chain is missing."""
        # Arrange
        mock_compute = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.9
        )))
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        # Dataset requires two authors
        example1 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_001, author=TEST_AUTHOR_1
        ))
        example2 = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_002, author=TEST_AUTHOR_2
        ))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1, TEST_AUTHOR_2],
            examples=[example1, example2]
        ))

        # Only provide chain for TEST_AUTHOR_1 (missing TEST_AUTHOR_2)
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act & Assert
        with pytest.raises(ValueError) as exc_info:
            run_eval(dataset, chains)

        assert "Missing chains for authors" in str(exc_info.value)
        assert TEST_AUTHOR_2 in str(exc_info.value)

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_warns_on_extra_chains(
        self, mock_registry: Mock
    ) -> None:
        """Warning issued if extra chains provided that aren't needed."""
        # Arrange
        mock_compute = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.9
        )))
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        # Dataset only requires TEST_AUTHOR_1
        example = GoldenExample(**_golden_example_kwargs())
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example]
        ))

        # Provide chains for both authors (TEST_AUTHOR_2 is extra)
        mock_chain_1 = Mock(spec=Runnable)
        mock_chain_1.invoke.return_value = ChatResponse(**_chat_response_kwargs())

        mock_chain_2 = Mock(spec=Runnable)
        mock_chain_2.invoke.return_value = ChatResponse(**_chat_response_kwargs())

        chains = {
            TEST_AUTHOR_1: mock_chain_1,
            TEST_AUTHOR_2: mock_chain_2,
        }

        from src.eval.runner import run_eval

        # Act & Assert
        with pytest.warns(UserWarning, match="Extra chains provided"):
            result = run_eval(dataset, chains)

        # Assert - eval still succeeds
        assert len(result.example_results) == 1

        # Assert - only chain_1 was invoked (chain_2 is unused)
        assert mock_chain_1.invoke.call_count == 1
        assert mock_chain_2.invoke.call_count == 0

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_passes_language_to_chain(
        self, mock_registry: Mock
    ) -> None:
        """Chain.invoke called with both question and language parameter."""
        # Arrange
        mock_compute = Mock(return_value=MetricResult(**_metric_result_kwargs(
            name=METRIC_NAME, score=0.9
        )))
        metric_spec = MetricSpec(
            name=METRIC_NAME,
            compute=mock_compute,
            required_example_fields=set(),
            required_response_fields=set(),
            languages=None,
        )
        mock_registry.__iter__ = Mock(side_effect=lambda: iter([metric_spec]))

        # Create examples with different languages
        example_en = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_001, language=ENGLISH_ISO_CODE, question=QUESTION_001
        ))
        example_fr = GoldenExample(**_golden_example_kwargs(
            id=EXAMPLE_ID_002, language=FRENCH_ISO_CODE, question=QUESTION_002
        ))
        dataset = GoldenDataset(**_golden_dataset_kwargs(
            authors=[TEST_AUTHOR_1],
            examples=[example_en, example_fr]
        ))

        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())
        chains = {TEST_AUTHOR_1: mock_chain}

        from src.eval.runner import run_eval

        # Act
        run_eval(dataset, chains)

        # Assert - chain.invoke called with language kwarg for each example
        assert mock_chain.invoke.call_count == 2

        # Check first call (English example)
        first_call = mock_chain.invoke.call_args_list[0]
        assert first_call[0][0] == QUESTION_001  # positional arg: question
        assert first_call[1]["language"] == ENGLISH_ISO_CODE  # kwarg: language

        # Check second call (French example)
        second_call = mock_chain.invoke.call_args_list[1]
        assert second_call[0][0] == QUESTION_002  # positional arg: question
        assert second_call[1]["language"] == FRENCH_ISO_CODE  # kwarg: language


# --- get_system_snapshot corpus version ---

MANIFEST_A = CorpusManifest(documents={"test-doc-001": {"page_01.json": "aa"}})
MANIFEST_B = CorpusManifest(documents={"test-doc-001": {"page_01.json": "bb"}})


@pytest.fixture
def no_ollama() -> Any:
    """Keep the snapshot from probing a real Ollama server."""
    with patch("src.eval.runner.capture_ollama_state", return_value=OllamaRuntimeState()):
        yield


class TestGetSystemSnapshotCorpusVersion:
    def test_stamps_version_computed_from_manifest(self, tmp_path: Path, no_ollama: Any) -> None:
        manifest_path = tmp_path / "manifest.json"
        write_manifest(MANIFEST_A, manifest_path)

        snapshot = get_system_snapshot(manifest_path=manifest_path)

        assert snapshot.corpus_version == compute_corpus_version(MANIFEST_A)

    def test_different_manifests_give_different_versions(self, tmp_path: Path, no_ollama: Any) -> None:
        path_a = tmp_path / "a.json"
        path_b = tmp_path / "b.json"
        write_manifest(MANIFEST_A, path_a)
        write_manifest(MANIFEST_B, path_b)

        version_a = get_system_snapshot(manifest_path=path_a).corpus_version
        version_b = get_system_snapshot(manifest_path=path_b).corpus_version

        assert version_a != version_b

    def test_version_is_none_when_manifest_is_missing(self, tmp_path: Path, no_ollama: Any) -> None:
        snapshot = get_system_snapshot(manifest_path=tmp_path / "absent.json")

        assert snapshot.corpus_version is None


STAMPED_VERSION = "abcdefabcdef"


class TestExplicitCorpusVersion:
    def test_explicit_version_wins_over_manifest(self, tmp_path: Path, no_ollama: Any) -> None:
        manifest_path = tmp_path / "manifest.json"
        write_manifest(MANIFEST_A, manifest_path)

        snapshot = get_system_snapshot(manifest_path=manifest_path, corpus_version=STAMPED_VERSION)

        assert snapshot.corpus_version == STAMPED_VERSION

    def test_explicit_version_is_used_even_when_manifest_is_missing(
        self, tmp_path: Path, no_ollama: Any
    ) -> None:
        snapshot = get_system_snapshot(manifest_path=tmp_path / "absent.json", corpus_version=STAMPED_VERSION)

        assert snapshot.corpus_version == STAMPED_VERSION

    @patch("src.eval.runner.METRIC_REGISTRY")
    def test_run_eval_records_the_passed_version(self, mock_registry: Mock, no_ollama: Any) -> None:
        from src.eval.runner import run_eval

        mock_registry.__iter__ = Mock(side_effect=lambda: iter([]))
        example = GoldenExample(**_golden_example_kwargs())
        dataset = GoldenDataset(**_golden_dataset_kwargs(authors=[TEST_AUTHOR_1], examples=[example]))
        mock_chain = Mock(spec=Runnable)
        mock_chain.invoke.return_value = ChatResponse(**_chat_response_kwargs())

        result = run_eval(dataset, {TEST_AUTHOR_1: mock_chain}, corpus_version=STAMPED_VERSION)

        assert result.system_snapshot.corpus_version == STAMPED_VERSION


class TestSnapshotRecordsResolvedModels:
    def test_defaults_record_provider_and_model(self, tmp_path: Path, no_ollama: Any) -> None:
        snapshot = get_system_snapshot(manifest_path=tmp_path / "absent.json")

        assert snapshot.chat_model == "ollama/mistral"
        assert snapshot.embedding_model == "ollama/bge-m3"

    def test_overrides_are_recorded(self, tmp_path: Path, no_ollama: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_MODEL", "test-chat")
        monkeypatch.setenv("EMBEDDING_MODEL", "test-embed")

        snapshot = get_system_snapshot(manifest_path=tmp_path / "absent.json")

        assert snapshot.chat_model == "ollama/test-chat"
        assert snapshot.embedding_model == "ollama/test-embed"


# --- get_system_snapshot Ollama process fields ---

POPULATED_OLLAMA_STATE = OllamaRuntimeState(
    pid="4242", uptime_seconds="42", version="0.0.0-test", loaded_models='{"models":[]}'
)


def populated_ollama_state() -> OllamaRuntimeState:
    """Stand in for the Ollama capture, returning populated values whenever it is asked."""
    return POPULATED_OLLAMA_STATE


def _ollama_fields(snapshot: SystemSnapshot) -> tuple[str | None, str | None, str | None, str | None]:
    return (snapshot.ollama_pid, snapshot.ollama_uptime_seconds, snapshot.ollama_version, snapshot.ollama_loaded_models)


class TestSnapshotOllamaFields:
    @pytest.mark.parametrize(
        ("llm", "embedding"),
        [("ollama", "ollama"), ("mistral", "ollama"), ("ollama", "mistral")],
        ids=["both-ollama", "chat-mistral-embed-ollama", "chat-ollama-embed-mistral"],
    )
    def test_fields_filled_when_any_provider_is_ollama(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, llm: str, embedding: str
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", llm)
        monkeypatch.setenv("EMBEDDING_PROVIDER", embedding)

        snapshot = get_system_snapshot(manifest_path=tmp_path / "absent.json", capture_ollama=populated_ollama_state)

        assert _ollama_fields(snapshot) == (
            POPULATED_OLLAMA_STATE.pid,
            POPULATED_OLLAMA_STATE.uptime_seconds,
            POPULATED_OLLAMA_STATE.version,
            POPULATED_OLLAMA_STATE.loaded_models,
        )

    def test_fields_empty_when_both_providers_are_mistral(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LLM_PROVIDER", "mistral")
        monkeypatch.setenv("EMBEDDING_PROVIDER", "mistral")

        snapshot = get_system_snapshot(manifest_path=tmp_path / "absent.json", capture_ollama=populated_ollama_state)

        assert _ollama_fields(snapshot) == (None, None, None, None)
