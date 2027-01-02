# Luminary Dev Guide
Luminary is built, tuned, and evaluated to run entirely on one machine, including the models. The user-facing features (ingestion, retrieval, and chat) use open models served by Ollama on your machine. They cost nothing per token and send no data to outside AI services. Production deployments generally call hosted model servers instead, because common app hosts don't offer GPUs. That limit comes from hosting, not from what the app requires.

_The configuration includes the option to add a paid Anthropic API key, but that is only used for an optional, offline script that assists during generation of golden examples._

## Setup
Follow these steps to run the app on your local machine. 

### 1. Clone the repo

```
git clone <repo-url>
cd luminary
```

### 2. Install dependencies

```
# Install core dependencies
uv sync

# Install with web UI support (adds Streamlit)
uv sync --extra ui
```

### 3. Set up Provider and LLMs

#### Note on environment variables
LLM provider and chat and embedding models are controlled via environment variables so they can be varied by environment.
But you do not need to set these manually if you are running the app locally with defaults and not building upon the eval harness.
The environment variables are listed (for convenience and tracking) in `.env.example`, which you may copy to a local `.env`.
These variables are read from the shell first, then from a local `.env`. If neither sets a value, the app uses sensible defaults.

#### Option A: Use the defaults locally
The default configuration points to local Ollama at http://localhost:11434 and the following models for which it has been optimized: `bge-m3` for embeddings and `mistral` (which translates to `mistral:latest`) for generated responses. Ollama must be installed and the required models pulled to your local machine before you start the app.

Setup Ollama
```
brew install ollama
ollama serve
```

In another terminal, run the below to verify Ollama running at http://localhost:11434:
```
ollama list
```

Pull the default models: `mistral` (chat) and `bge-m3` (embeddings)
```
ollama pull mistral
ollama pull bge-m3
```

#### Option B: Configure your own provider and models

Copy `.env.example` to a local `.env` and update it to your specifications. The app loads `.env` automatically. 

Alternatively, you can set the environment variables in the shell. Environment variables set in the shell take precedence over values in `.env`. 

An unknown provider value fails at startup with an error listing the valid values.

| Variable | Description | Defaults (as of January 2027)|
|----------|-------------|---------|
| `LLM_PROVIDER` | Chat provider. Valid: `ollama`, `mistral` | `ollama` |
| `EMBEDDING_PROVIDER` | Embedding provider. Valid: `ollama`, `mistral` | `ollama` |
| `LLM_MODEL` | Chat model name; overrides the provider default | Ollama: `mistral`; Mistral: `mistral-small-2603` |
| `EMBEDDING_MODEL` | Embedding model name; overrides the provider default | Ollama: `bge-m3`; Mistral: `mistral-embed-2312` |
| `OLLAMA_HOST` | Ollama base URL for chat, embeddings, and the health check | `http://localhost:11434` |
| `OLLAMA_API_KEY` | Optional bearer token sent to the Ollama host | unset |
| `MISTRAL_API_KEY` | Mistral API key; required when either provider is `mistral` | unset |

**To use Mistral commercial API as the model provider:**
- Set `LLM_PROVIDER=mistral` (to use it for LLM generated responses) and/or `EMBEDDING_PROVIDER=mistral` (to use it for embedding).
- Set `MISTRAL_API_KEY`.
- Leave `LLM_MODEL` and `EMBEDDING_MODEL` unset so that each provider uses its pinned default.
- If you change the embedding model, directly with `EMBEDDING_MODEL` or by changing `EMBEDDING_PROVIDER`, you must build a new vectorized corpus index by pointing `CHROMA_DB_PATH` at an empty directory and running ingestion. To prevent silent drift, querying against a mismatched index fails with an error naming both of the mismatched provider/model pairs.

### 4. Run the ingestion pipeline
Ingestion is automated with scripts. Ingestion components are designed to be idempotent so re-running scripts will update existing data rather than creating duplicates.

The unified `ingest.py` script runs the entire ingestion pipeline:
- **Scrape phase:** Fetches source data from online sources, parses HTML, and saves documents as JSON files to target (at `corpus/raw/<document_id>/`, tracked in git)
- **Embed phase:** Loads documents from storage, splits them into overlapping chunks with added metadata, embeds the chunks, and stores in a vector database (at `data/chroma_db/` in local env)

_To run the scrape and embed scripts separately, see [docs/ingestion-pipeline-details.md](docs/ingestion-pipeline-details.md)._

```
# run everything - all parts of ingestion pipeline for all sources and all authors
uv run python scripts/ingest.py

# run all parts of ingestion pipeline for only one author
uv run python scripts/ingest.py --author voltaire
```

Optional flags:

| Flag | Description | Default |
|------|-------------|---------|
| `--author` | Author key to process. | all authors included |
| `--raw-data-path` | Base directory for scraped documents | `corpus/raw` |
| `--skip-scrape` | Skip scraping phase and use existing scraped documents | false |
| `--skip-embed` | Skip embedding phase (only scrape documents) | false |
| `--verbose` | Debugging with verbose logging | false |


### 5. Chat and Debate

#### Option A: UI

Ensure Streamlit is installed. It is an optional requirement that is not included in `uv sync`.
```
uv sync --extra ui
```

Launch the web interface.
```
uv run streamlit run chat_ui.py
```

Open `http://localhost:8501` in your browser if it does not automatically open.
Use the sidebar to change the author persona or clear the conversation. 

_NB: Changes of author will automatically rebuild the chat chain and clear message history._

#### Option B: CLI

Chat with default author (Voltaire as of 2026)
```
uv run python scripts/chat.py
```

To exit: Type `quit` or press Ctrl+C.

**Optional flags:**

| Flag | Description | Default |
|------|-------------|---------|
| `--author` | Author to query (e.g., `voltaire`) | `voltaire` |
| `--show-chunks` | Display retrieved chunks with IDs and contexts | `False` |
| `--verbose` | Enable verbose logging | `False` |


## Run the Test Suite

Run all tests except those tagged as 'external'. This includes unit tests, integration tests, and linting checks.
```
uv run pytest
```

Run tests tagged as 'external', which make network calls to confirm API contracts.
```
uv run pytest -m external 
```

Run tests that require additional API keys, which are generally loaded from `.env`. 
As of January 2027, this includes external tests on Mistral API, an optional model provider. Those tests skip unless `MISTRAL_API_KEY` is set. To run these tests, use the following command which pulls your api key from `.env` only for a single run.  It does not load other `.env` values or change your shell, so there is nothing to reset afterwards.
```
uv run --env-file <(grep '^MISTRAL_API_KEY=' .env) pytest -m external
```

**Automatically clean up unused variables and imports**
```
uv run autoflake --in-place --recursive --remove-all-unused-imports --remove-unused-variables --ignore-init-module-imports src scripts tests
```

## Run the Evaluation Harness

See [src/eval/README.md](src/eval/README.md) for detailed instructions and troubleshooting tips.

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


## Troubleshooting

### Latency
When running the app and services on your local machine, 'low power mode' can throttle the GPU resulting in much higher latency (2-3x longer). Plug in or switch off lower power mode.
