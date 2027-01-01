"""Evaluation runner for the RAG system.

Design principle: The runner is pure business logic. It does NOT:
- Load datasets from disk (caller's responsibility)
- Save results to disk (caller's responsibility)
This separation enables programmatic use (e.g., scripts, notebooks) and simplifies testing.
"""

import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.runnables import Runnable

from src.configs.common import CORPUS_MANIFEST_PATH
from src.configs.provider_config import (
    EmbeddingProvider,
    LLMProvider,
    get_embedding_model,
    get_embedding_provider,
    get_llm_model,
    get_llm_provider,
)
from src.configs.vectorstore_config import DEFAULT_K
from src.eval.metrics.base import METRIC_REGISTRY, is_metric_applicable
from src.schemas.chat import ChatResponse
from src.schemas.eval import AggregateScores, EvalRun, ExampleResult, GoldenDataset, MetricResult, SystemSnapshot
from src.utils.chunker import DEFAULT_CHUNK_SIZE
from src.utils.corpus_manifest import compute_corpus_version, load_manifest
from src.utils.ollama_health import OllamaRuntimeState, capture_ollama_state

# Auto-register all metrics; Skip unused import warning
import src.eval.metrics  # noqa: F401


def get_system_snapshot(
    manifest_path: Path = CORPUS_MANIFEST_PATH,
    corpus_version: str | None = None,
    capture_ollama: Callable[[], OllamaRuntimeState] = capture_ollama_state,
) -> SystemSnapshot:
    """Capture system snapshot for reproducibility.

    If git is unavailable or not in a repo, commit will be "unknown".
    An explicit corpus_version wins; otherwise it comes from the manifest, or None if absent.
    This method is intentionally public for testing and extensibility.
    """
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"

    if corpus_version is None:
        try:
            corpus_version = compute_corpus_version(load_manifest(manifest_path))
        except FileNotFoundError:
            corpus_version = None

    # Ollama process fields only make sense when a provider is Ollama
    uses_ollama = get_llm_provider() == LLMProvider.OLLAMA or get_embedding_provider() == EmbeddingProvider.OLLAMA
    ollama_state = capture_ollama() if uses_ollama else OllamaRuntimeState()
    return SystemSnapshot(
        commit=commit,
        chat_model=f"{get_llm_provider()}/{get_llm_model()}",
        embedding_model=f"{get_embedding_provider()}/{get_embedding_model()}",
        retrieval_chunk_count=str(DEFAULT_K),
        retrieval_chunk_size=str(DEFAULT_CHUNK_SIZE),
        ollama_pid=ollama_state.pid,
        ollama_uptime_seconds=ollama_state.uptime_seconds,
        ollama_version=ollama_state.version,
        ollama_loaded_models=ollama_state.loaded_models,
        corpus_version=corpus_version,
    )


def _compute_averages(
    example_results: list[ExampleResult],
) -> AggregateScores:
    """Computes aggregate metric scores across all examples."""
    # Early return if zero results
    if not example_results:
        return AggregateScores()

    # Declare interim structures to collect scores
    by_metric_scores: dict[str, list[float]] = {} # e.g., {"accuracy": [0.8, 0.9, 1.0]}
    by_language_scores: dict[str, dict[str, list[float]]] = {}

    # Record individual scores
    for result in example_results:

        # Initialize language dict if not yet included
        if result.language not in by_language_scores:
            by_language_scores[result.language] = {}

        for metric in result.metrics:

            # Collect by metric
            if metric.name not in by_metric_scores:
                by_metric_scores[metric.name] = []
            by_metric_scores[metric.name].append(metric.score)

            # Collect by language and by metric
            if metric.name not in by_language_scores[result.language]:
                by_language_scores[result.language][metric.name] = []
            by_language_scores[result.language][metric.name].append(metric.score)

    # Compute averages by metric (language agnostic)
    averages_by_metric: dict[str, float] = {}
    for metric_name, scores in by_metric_scores.items():
        averages_by_metric[metric_name] = sum(scores) / len(scores)

    # Compute averages by metric and language
    # This averages smaller subsets of scores to communicate the relative performance by language for each metric.
    averages_by_language: dict[str, dict[str, float]] = {}
    for lang, metrics in by_language_scores.items():
        averages_by_language[lang] = {}
        for metric_name, scores in metrics.items():
            averages_by_language[lang][metric_name] = sum(scores) / len(scores)

    return AggregateScores(
        averages_by_metric=averages_by_metric,
        averages_by_language_and_metric=averages_by_language,
    )

def _build_effective_thresholds(overrides: dict[str, float] | None) -> dict[str, float]:
    """Create record of effective thresholds that will be used to determine success/failure.

    Automatically discovers all thresholds from each metric in the global registry.
    Applies any overrides from the primary entry point.

    Args:
        override_thresholds: Optional dict to override default thresholds per metric.

    Returns:
        Dict of thresholds (0.0 to 1.0) for each registered metric
    """
    # Collect default thresholds from each metric
    effective_thresholds: dict[str, float] = {}
    for spec in METRIC_REGISTRY:
        effective_thresholds[spec.name] = spec.default_threshold

    # Apply any override thresholds
    override_thresholds = {} if overrides is None else overrides
    effective_thresholds.update(override_thresholds)

    return effective_thresholds

def _apply_metrics(
    example: Any,  # GoldenExample
    response: ChatResponse,
) -> list[MetricResult]:
    """Apply all applicable metrics to a single example.

    Automatically discovers and applies metrics from the global registry
    based on their applicability rules (required fields, language constraints).

    Args:
        example: GoldenExample with expected values
        response: ChatResponse from the system

    Returns:
        List of MetricResult objects from all applicable metrics
    """
    metrics = []

    for spec in METRIC_REGISTRY:
        if is_metric_applicable(spec, example, response):
            metric_result = spec.compute(example, response)
            metrics.append(metric_result)

    return metrics


def _check_example_passed(
    metrics: list[MetricResult],
    thresholds: dict[str, float],
) -> bool:
    """Check if all metrics pass their thresholds.

    An example "passes" if every metric's score meets or exceeds its threshold.

    Args:
        metrics: List of MetricResult objects
        thresholds: Dict mapping metric names to threshold scores

    Returns:
        True if all metrics pass, False otherwise
    """
    for metric in metrics:
        if metric.score < thresholds[metric.name]:
            return False
    return True


def _calculate_overall_pass_rate(
    example_results: list[ExampleResult],
    effective_thresholds: dict[str, float],
) -> float:
    """Fraction of examples passing each metric's threshold, averaged across metrics."""
    if not example_results:
        return 0.0
    metric_pass_counts: dict[str, int] = {}
    metric_total_counts: dict[str, int] = {}
    for ex in example_results:
        for m in ex.metrics:
            metric_pass_counts.setdefault(m.name, 0)
            metric_total_counts.setdefault(m.name, 0)
            metric_total_counts[m.name] += 1
            if m.score >= effective_thresholds[m.name]:
                metric_pass_counts[m.name] += 1
    if not metric_pass_counts:
        return 0.0
    return sum(metric_pass_counts[n] / metric_total_counts[n] for n in metric_pass_counts) / len(metric_pass_counts)


# def _calculate_overall_average(aggregate_scores: dict[str, Any]) -> float:
#     """Mean of per-metric average scores from the aggregate, regardless of thresholds."""
#
#     return sum(metric_averages.values()) / len(metric_averages) if metric_averages else 0.0


def _validate_chains(
    dataset_authors: list[str],
    chains: dict[str, Runnable[str, ChatResponse]],
) -> None:
    """Validate that all required chains are provided.

    Args:
        dataset_authors: List of authors from GoldenDataset
        chains: Mapping from author key to chain

    Raises:
        ValueError: If any required chain is missing

    Warns:
        If extra chains are provided that aren't needed by the dataset
    """
    import warnings

    chain_authors = set(chains.keys())
    required_authors = set(dataset_authors)

    missing = required_authors - chain_authors
    if missing:
        raise ValueError(
            f"Missing chains for authors: {sorted(missing)}. "
            f"Dataset requires chains for: {sorted(required_authors)}"
        )

    # Warn on extra chains (helpful for debugging)
    extra = chain_authors - required_authors
    if extra:
        warnings.warn(
            f"Extra chains provided that are not needed by dataset: {sorted(extra)}. "
            f"Dataset only requires: {sorted(required_authors)}",
            UserWarning,
            stacklevel=3,
        )

def run_eval(
    golden_dataset: GoldenDataset,
    author_chains: dict[str, Runnable[str, ChatResponse]],
    override_thresholds: dict[str, float] | None = None,
    corpus_version: str | None = None,
) -> EvalRun:
    """Run evaluation harness on multiple author-specific chains using a golden dataset.

    This is the main entry point for evaluation.
    1. Accepts a golden dataset and a dict of author-specific LangChain runnables
    2. Routes each example to its corresponding author's chain
    3. Invokes the chain with the question and language
    4. Applies metrics to each response
    5. Aggregates scores across all examples
    6. Returns a complete EvalRun object (machine-readable artifact)

    Example usage:
        from src.chains.chat_chain import build_chain

        # Build but do not yet invoke chains for all authors in dataset
        chains = {
            "voltaire": build_chain(author="voltaire"),
            "gouges": build_chain(author="gouges"),
        }

        result = run_eval(golden_dataset, chains)

    Args:
        golden_dataset: GoldenDataset with test examples
        author_chains: Dict mapping author keys to LangChain runnables.
            Each chain takes a question string and returns ChatResponse.
            Must include chains for all authors in golden_dataset.authors.
        override_thresholds: Optional dict to override default thresholds per metric.
            Keys are metric names, values are threshold scores (0.0 to 1.0).
            If not provided, uses default_threshold from each MetricSpec.

    Returns:
        EvalRun object containing all results, scores, and metadata

    Raises:
        ValueError: If any required chain is missing from the chains dict

    Warns:
        If extra chains are provided that aren't needed by the dataset
    """

    # Validate chains before processing
    _validate_chains(golden_dataset.authors, author_chains)

    # Determine thresholds to use for each metric
    effective_thresholds: dict[str, float] = _build_effective_thresholds(override_thresholds)

    # Process each example
    example_results: list[ExampleResult] = []

    for example in golden_dataset.examples:
        # Route to the appropriate author's chain
        chain = author_chains[example.author]

        # Invoke chain with the question and language
        response = chain.invoke(example.question, language=example.language)

        # Apply metrics
        metrics = _apply_metrics(example, response)

        # Check if example passed all metrics
        passed = _check_example_passed(metrics, effective_thresholds)

        # Create ExampleResult
        example_result = ExampleResult(
            example_id=example.id,
            question=example.question,
            language=example.language,
            response=response,
            metrics=metrics,
            passed=passed,
        )
        example_results.append(example_result)

    # Calculate aggregate scores (continuous mean scores by metric and language regardless of thresholds)
    average_scores = _compute_averages(example_results)
    averages_by_metric = average_scores.averages_by_metric
    overall_average = sum(averages_by_metric.values()) / len(averages_by_metric) if averages_by_metric else 0.0

    # Calculate fraction of examples that cleared the effective thresholds
    overall_pass_rate = _calculate_overall_pass_rate(example_results, effective_thresholds)

    # Create and return EvalRun
    return EvalRun(
        golden_dataset=golden_dataset,
        run_timestamp=datetime.now(timezone.utc).isoformat(),
        system_snapshot=get_system_snapshot(corpus_version=corpus_version),
        effective_thresholds=effective_thresholds,
        example_results=example_results,
        aggregate_scores=average_scores,
        overall_average=overall_average,
        overall_pass_rate=overall_pass_rate,
    )
