# Evaluation Harness

## Overview

**Design principles:**
- Traceability: Eval artifacts are linked to versions of golden datasets and system attributes.
- Multi-language by default: Test the multilingual system as users experience it, starting with English and French.
- Iterative approach: Deterministic graders first: fast, reproducible, objective. Add more languages and complex metrics as the eval harness stabilizes.
- Single source of truth: Centralized METRIC_REGISTRY provides the single list of metrics so eval runners and other callers don't need to be updated to detect new metrics.
- Comprehensive coverage: happy paths and edge cases (anachronisms, persona breaks)

**Metrics Categories:**
- Deterministic metrics: retrieval relevance, citation accuracy, language compliance
- Quality metrics: faithfulness to source texts, citation placement, persona maintenance
- Cross-language metrics: translation consistency (FR/EN retrieval overlap)
- LLM-as-judge metrics: relevance, groundedness, coherence

**Metrics Thresholds:**
- Every metric scores 0.0 to 1.0 and passes when its score meets its threshold.
- Metrics declare a `default_threshold` on their `MetricSpec`. If that is not declared, then the threshold will fall back to `FALLBACK_THRESHOLD`.
- The `--threshold` flag overrides every metric at once, which is useful for investigation and exploration, but should generally not be used for an eval cycle.

**Golden datasets:**
- Golden datasets are versioned collections of test cases that validate system behavior. Versioning allows comparing results across time and referencing the correct snapshot of data when creating eval reports. 
- They live in `evals/golden/` (gitignored) with naming convention: `{scope}_{authors}_v{version}_{YYYY-MM-DD}.json`

**Eval Artifacts:**
- Eval runs are saved to `evals/runs/` (gitignored) as timestamped JSON files with filename format: `{YYYY-MM-DD}T{HH-MM-SS}.json`.
- Contains all example results, aggregate scores, and system snapshot metadata for traceability
- The system snapshot includes a `corpus_version` (digest of `corpus/manifest.json`) read from the index stamp, and the eval refuses an index stamped with a different version. See ["Pinned corpus" in docs/ingestion-pipeline-details.md](../../docs/ingestion-pipeline-details.md#pinned-corpus).

**Narrative Evaluation Reports:**
- CLI tooling pre-populates markdown files (stored at `docs/eval_reports/`) engineers can use to document analysis of eval runs and related improvements.
- Aligns the evaluation process with industry best standards: Establishes a quality bar, Documents the "why", Tells the story that numbers alone cannot illuminate 

## Run the evaluation harness

**Prerequisites:**
- Ollama running (macOS app or `ollama serve`)
- Corpus ingested (`uv run python scripts/ingest.py`)
- Golden dataset created (in `evals/golden/` with naming pattern `{scope}_{authors}_v{version}_{YYYY-MM-DD}.json`)

**Consider the state of the model:**
As of December 2026, eval runs are almost entirely reproduceable despite the non-deterministic nature of the LLM due to seeding and low default temperature.
However, greater variation is observed depending on how much the model has been exercised previously (e.g. previous eval runs). 
So consider restarting ollama before every eval run to increase determinism between eval runs.

To restart ollama, use the command that matches how you run it. Both end with a fresh server and no model in memory.

| How Ollama runs | Restart command | Notes |
|---|---|---|
| macOS app | `pkill ollama; sleep 2; open -a Ollama` | Server runs in the background |
| Terminal (`ollama serve`) | `pkill ollama; sleep 2; ollama serve` | Server runs in the foreground and holds the terminal |


**Run evaluation harness:**
```
# Auto-discover latest golden dataset for default author
uv run python scripts/run_eval.py

# Specify dataset explicitly (for reproducibility)
uv run python scripts/run_eval.py --golden-path path/to/golden/dataset
```

Optional flags:

| Flag          | Description                          | Default                                             |
|---------------|--------------------------------------|-----------------------------------------------------|
| --golden-path | Path to golden dataset JSON file     | Auto-discovery of latest dataset for default author |
| --output-path | Output directory for eval artifacts  | `evals/runs`                                        |
| --threshold   | Override threshold for ALL metrics (0.0-1.0) | Uses default_threshold from each metric |
| --verbose     | Enable debug logging                 | False                                               |


**Analyze results and document improvements:**

1. Generate markdown evaluation report (in `docs/eval_reports`) with pre-populated summary of results and metadata from the eval artifact.
    ```
    uv run python scripts/stub_eval_report.py evals/runs/{eval_artifact_filename}.json
    ```

2. Identify failing metrics (score < threshold)
   - Scores: 0.0 to 1.0, where 1.0 is perfect
   - Threshold examples: 0.8 for most metrics
   - Pass / Fail for above/ below threshold
   - **Overall pass rate:** Mean of per-metric pass rates for each metric, compute the fraction of examples passing its threshold; then average across all metrics
   - **Overall average:** Mean of per-metric scores (continuous, threshold-independent) for each metric, compute the mean score across all examples; then average across all metrics

3. Investigate failure modes by manually reviewing outputs for failing metrics in the actual json artifact at `evals/runs/{timestamp}.json`.

4. Complete the narrative sections of the evaluation report, using one `###` subsection per issue or change:
   - `Issue Analysis`: top failure modes, what failed and why, with representative examples
   - `Changes Made`: changes adopted (e.g., code, prompts, configs, datasets), including rationales
   - `Changes Deferred`: changes to be deferred (e.g., known gaps, missing cases), including rationales
   - `Changes Rejected`: changes considered and rejected, including rationales

5. Commit the completed evaluation report


## Generate Golden Datasets

Golden datasets are evaluation test cases. This app is equipped with capability to programmatically use LLM-based generation
to create high-quality datasets that validate response quality independently of the app's ingestion pipeline.

This process evolved as I developed the evaluation harness and learned more about the domain.
For example, initial datasets were generated by co-opting portions of the ingestion pipeline (see the legacy
`src/eval/golden/scripts/query_for_golden_dataset.py` script), which overly coupled the datasets to the app's functionality.
The current LLM-based approach (`generate_golden_dataset.py`) judges chunk relevance independently of the retrieval system.
See [docs/golden-dataset-generation-guide.md](../../docs/golden-dataset-generation-guide.md) for comprehensive documentation including architecture and migration strategy.

### Usage Workflow

**Setup (one-time)**
The script is capable of using local (free) models but I strongly recommend using an Anthropic model to reliably generate golden examples.
Create an Anthropic API key: https://console.anthropic.com/settings/keys and add it to a local `.env` file. See `.env.example`.

   ```bash
   # Create .env file from template
   cp .env.example .env

   # copy/paste your key as the value for this environment variable
   ANTHROPIC_API_KEY=your-api-key-here
   ```

Optionally verify the key works before running the full generation:

   ```bash
   uv run python src/eval/golden/scripts/verify_anthropic_key.py
   ```

**Generate golden dataset**
   ```bash
   # Using Anthropic (recommended - better JSON generation; defaults: provider=anthropic, model=claude-opus-4-7)
   uv run python src/eval/golden/scripts/generate_golden_dataset.py --config src/eval/golden/configs/voltaire_examples.json --verbose
   ```

The script auto-discovers the latest existing dataset (matching `scope` + `authors` in the output directory) and offers an
interactive prompt to bump the version:
- **Decimal increment** (e.g. `1.0 → 1.1`) for minor changes: new examples, tweaks
- **Whole number increment** (e.g. `1.0 → 2.0`) for major changes: new metrics, schema updates

Pass `--version X.Y` to skip the prompt (useful for scripting). If no prior dataset exists, the script starts at `1.0`.

Flags:

| Flag          | Description                                         | Default           |
|---------------|-----------------------------------------------------|-------------------|
| --config      | Path to examples config JSON (required)             | N/A               |
| --output      | Output directory for golden dataset*                | `evals/golden/`   |
| --provider    | LLM provider: `anthropic` or `ollama`               | `anthropic`       |
| --model       | Model name**                                        | provider-specific |
| --version     | Specify version directly (e.g. `1.2`); skips prompt | interactive prompt |
| --verbose     | Enable debug logging                                | false             |

_* `--output` defines a directory. The filename is auto-derived as `{scope}_{authors}_v{version}_{YYYY-MM-DD}.json` from the dataset metadata._
_** Model defaults are tied to provider. Default model for anthropic provider is `claude-opus-4-7`. Default model for ollama provider is `mistral`._



### Potential Future Enhancements

1. **Iterative Refinement**: If LLM output fails validation, automatically retry with error messages as additional context
2. **Multi-Model Consensus**: Generate examples with multiple LLMs (mistral, llama3, etc.) and merge judgments
3. **Human-in-the-Loop**: Allow manual review/editing of generated examples before finalizing dataset
4. **Automated Expansion**: Given a base set of questions, automatically generate variations (different phrasings, languages, difficulty levels)
5. **Quality Metrics for Generators**: Track LLM agreement rates, validation success rates, and human approval rates to optimize prompt templates

## Incorporate New Metrics

When you add a new metric to the evaluation harness, follow these steps to update golden datasets:

**If metric needs NEW GoldenExample fields:**
1. Implement the metric, register it with `required_example_fields` in METRIC_REGISTRY
2. Add new field(s) to `GoldenExample` schema (in `src/schemas/eval.py`) with descriptions
3. Add field to `guidance_map` in `build_field_guidance()` (in `src/eval/golden/dataset_generation.py`) with specific LLM guidance
   - Without guidance: LLM uses generic fallback (may be less accurate)
   - With guidance: LLM gets specific examples and constraints (more accurate)
4. **[Optional]** Update example config (e.g., `src/eval/golden/configs/voltaire_examples.json`) if you want to add new questions that better test the metric
   - The config is just seed data (questions, topics) - the LLM generates expected values
   - Auto-discovery handles new fields automatically, so config updates are optional
   - Add new questions only if existing ones don't adequately exercise the new metric
5. Regenerate golden dataset with version bump (auto-discovers new fields via introspection)
6. Perform evaluation cycle using updated golden dataset

**If metric uses only existing fields:**
1. Implement the metric, including registration 
2. Perform an evaluation cycle (no need to update the golden dataset)

**That's it!** Auto-discovery eliminates manual prompt rewriting when adding metrics.

## Troubleshooting

### Missing metrics

There are multiple levels of protection to ensure that eval runs include all metrics, including an automated metrics registry.
If one or more metrics are still excluded from an eval run, you will see a warning in the terminal: `registered metric(s) were NOT applied to any examples`.

Potential causes:
- Field name mismatch: Metric requires fields that don't exist in ChatResponse schema
- Missing data: Golden dataset examples don't have required fields populated
- Language mismatch: Metric only applies to languages not in this dataset

Recommendations:
- Review metric requirements above\n"
- Check ChatResponse schema for correct field names\n"
- Ensure golden dataset has appropriate test data\n"

### The eval refuses the index (corpus version mismatch)

The eval compares the version stamped on the index with the version computed from `corpus/manifest.json`.
It stops before scoring if they differ, if the index has no stamp (built before corpus versioning), or if there is no index.
The error names both versions. The fix is almost always `uv run python scripts/embed_and_store.py`, which rebuilds the index from the pinned corpus and re-stamps it.

**When the corpus really does change:**
1. Refresh the manifest with `scripts/scrape_wikisource.py --refresh-manifest`, then review and commit the diff. The `corpus_version` changes.
2. Re-run `scripts/embed_and_store.py` (for all authors) so the index carries the new version.
3. Check the golden dataset before trusting scores. Chunk ids come from position, not content, so an edited page can leave `expected_chunk_ids` pointing at different text.
4. Compare the new run to earlier ones with the corpus change in mind. The artifact's `corpus_version` shows which runs share a corpus.

**There is no override flag.** Scoring a mismatched index would attribute results to the wrong corpus. The `--threshold` flag is unrelated; it only changes pass marks.

**For an experiment on the same corpus** (for example a different embedding model), build a separate index and point both scripts at it with the `CHROMA_DB_PATH` environment variable. The new index gets its own stamp, so nothing is bypassed.

### Issues during golden dataset generation

**LLM Returns Invalid JSON**
- **Cause**: LLM adds markdown formatting (```json blocks) or explanations
- **Fix**: Update prompt in `build_prompt()` to emphasize "Return ONLY the JSON object"
- **Workaround**: Parser already handles markdown blocks via regex extraction

**LLM Selects Too Many/Few Chunks**
- **Cause**: Guidance unclear about quantity expectations
- **Fix**: Strengthen guidance in `build_field_guidance()` with specific ranges (3-7 chunks)
- **Alternative**: Post-process to filter marginal chunks

**Fields Missing from Generated Examples**
- **Cause**: Field not in guidance_map or schema introspection failed
- **Fix**: Add field to `guidance_map` in `build_field_guidance()` with clear examples
- **Debug**: Print `discover_required_fields()` output to verify detection

**Generated Dataset Fails Validation**
- **Cause**: LLM output doesn't match GoldenExample schema constraints
- **Fix**: Review validation errors, update prompt guidance for that field
- **Debug**: Print raw LLM output before JSON parsing to see what it's generating

## Notes

### Details on `retrieval_relevance` metric

When this metric was first implemented, it used an **F1 score**. However, this could never achieve `1.0` because it was capped by the gap between K and the number of expected chunks.
Specifically, the F1 score penalized the retriever for returning the 10 chunks requested by the chat chain (K=10) even when the golden dataset oly expected 3-7 chunks. This capped the achievable score at 0.46 to 0.82, which meant that it was impossible to meet the threshold in most cases.
So the reported score was updated to **recall@K**: Of the chunks the judge marked as expected, the fraction that appear anywhere in the K chunks retrieved.

The scoring in the eval report only reflects the recall@K score, but other components are persisted in `MetricResult.details` for auditing.

| Component        | Meaning                                                                                             |
|------------------|-----------------------------------------------------------------------------------------------------|
| `recall_at_k`    | **the reported score** that impacts pass/fail; expected chunks found anywhere in the top-K          |
| `ndcg_at_k`      | whether those chunks landed near the top (more likely for LLM to read)                              |
| `precision_at_n` | relevant share of the top-N slice where N is the expected chunk count                               |
| `f1_score`       | legacy F1 score; retained to compare against eval artifacts generated before the metric was updated |