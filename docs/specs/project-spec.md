# Plan: Luminary, an Enlightenment Philosopher RAG Chatbot

## Context
Luminary is a RAG chatbot where Enlightenment philosophers (e.g., Voltaire, Olympe de Gouges) answer questions grounded in their historical texts. 
It will feature an ingestion pipeline (initially integrated with Wikisource), retrieval-augmented chat with per-philosopher persona prompts, bilingual support (French/English), a multi-philosopher salon mode with LangChain agents, a deterministic + LLM-as-judge evaluation harness, and deployment to Heroku with configurable LLM/embedding providers. 
This plan covers the complete system from project scaffolding through production deployment. This plan should be updated throughout development to reflect new decisions. This plan is intended to be read by coding agents. It is intentionally not optimized for human readers.

## Hosting target: Heroku

Public hosting is the Mistral cutover, Heroku preparation, and deploy and domain steps of this plan. All design decisions should keep Heroku deployment in mind:

1. **ChromaDB storage** Heroku has an ephemeral filesystem. Database path configured via `CHROMA_DB_PATH` env var (implemented 2026-03-19). The built index is committed to git (Mistral cutover step) and ships with the build (deploy and domain step); a ChromaDB server mode is iced in the backlog.
2. **LLM + embeddings** Heroku cannot run Ollama, so chat and embedding providers are selected by environment variable. The Mistral API is the reference configuration (Mistral provider support step).
3. **Port binding** `Procfile` binds Streamlit web UI to `$PORT`.

**Design rule:** prefer injectable dependencies (LLM, embeddings, retriever) over hardcoded defaults so local and hosted implementations can be swapped via configuration without touching business logic.

## Python version downgrade

**Note:** The project was initially scaffolded with Python 3.14 (Step 1), but was downgraded to Python 3.13 between Steps 4 and 5 due to a ChromaDB compatibility issue. ChromaDB's internal Pydantic V1 functionality is not compatible with Python 3.14, causing the error: "Core Pydantic V1 functionality isn't compatible with Python 3.14". All references to Python 3.14 in Step 1 are historical; the project now uses Python 3.13.

## Database path configuration (2026-03-19)

**Change:** Removed user-facing database path overrides from all scripts and UI. Database location is now configured solely via environment variable.

- **Before:** Scripts had `--db` CLI flags, UI had "Database Path" input, functions accepted `persist_dir` parameters
- **After:** All removed. `VECTOR_DB_PATH` in `src/configs/common.py` reads from `CHROMA_DB_PATH` environment variable (defaults to "data/chroma_db")
- **Rationale:** Simplifies API by treating database location as infrastructure concern rather than user-facing parameter. Don't anticipate needing more than one vector database per environment or sharding.
- **Impact:** Affects the vector store, retrieval, ingestion, chat, UI, and agent steps; see "DB path override removal (2026-03-19)" deviation notes in affected steps

## Prerequisites (manual)
- Until the Mistral cutover step lands, the default providers are local Ollama:
  - Install Ollama: https://ollama.ai
  - Pull the LLM model: `ollama pull mistral`
  - Pull the embedding model: `ollama pull bge-m3`
  - Start Ollama: `ollama serve` (scripts validate this at startup via `ollama_health.py`)
- From the Mistral cutover step onward, the default is the Mistral API: set `MISTRAL_API_KEY` in `.env`. Ollama becomes an opt-in offline option.

## Test Development Workflow (applies to all sections)

All test development in this plan follows this workflow. In each substep, an "Add tests" item comes before its "Implement" item and must be finished first. Items marked "no TDD" (spikes, eval runs, deploys, docs, one-line swaps) carry their reason in the plan and are exempt; any code that changes behaviour inside them still goes test first.

1. **Write tests first:** Use test-first-developer agent to write tests based on specifications
2. **Verify red:** Confirm tests fail initially, and fail because the behaviour is missing rather than because the test is broken
3. **Implement:** Use tdd-implementer agent to write production code to make tests pass (green). Never change a test to make production code pass
4. **Test behavior (not implementation):**
   - Assert on outcome behavior instead of implementation details (e.g. a specific method is called).
   - Only test public methods. Never test private methods. 
5. **Refactor for DRY:**
   - Extract repeated literals (strings, numbers, dicts) into module-level constants or pytest fixtures
   - Share common setup via conftest.py fixtures or helper factories (not copy-paste)
   - Review all tests to ensure each value is defined once and referenced elsewhere
6. **Ensure generic test data:**
   - Use obviously fake values: "test-user", "sample-text", "item_001", 42, "https://example.com"
   - Never use real-world names, brands, URLs, or domain-specific data
   - Use gender-neutral names (Alex, Sam, Jordan) and avoid stereotypes
7. **Mock appropriately:**
   - Unit tests: Use fake authors (condorcet, wollstonecraft, diderot)
   - Exceptions: Config tests: tests/unit/configs/test_config_authors.py correctly tests real production configs
   - Integration tests: Use real authors from production AUTHOR_CONFIGS (voltaire, gouges)
8. **Flag external tests for exclusion:**
   - Any tests that make rpc calls (real HTTP/gRPC) should be tagged as `external` and excluded from the general test command.
   - Unit tests (fast, no network): `uv run pytest`; External tests (real HTTP/gRPC): `uv run pytest -m external`
9. **Verify complete:** Ensure entire test suite (including mypy) passes before marking subsection complete

---

## ✅ Step 1: Project scaffolding
- `uv init --python 3.14` to specify Python 3.14
- Create only the structure needed for this step's deliverables:
  ```
  src/__init__.py
  src/utils/__init__.py       # utilities package
  tests/unit/utils/
  tests/integration/
  ```
  Subsequent steps add their own directories when first needed.
- Add dependencies: `langchain`, `langchain-ollama`, `langchain-community`, `langchain-chroma`, `chromadb`, `pydantic`
- Add dev dependencies: `pytest`, `pytest-cov`, `mypy`, `types-requests`
- Configure `pyproject.toml`:
  ```
  [tool.pytest.ini_options]
  addopts = "-m 'not external'"
  markers = [
      "external: marks tests that make real network/service calls (deselect with -m 'not external')",
      "integration: marks integration tests that wire multiple internal modules",
  ]

  [tool.mypy]
  python_version = "3.14"
  warn_return_any = true
  warn_unused_configs = true
  disallow_untyped_defs = true
  check_untyped_defs = true
  mypy_path = "src"
  packages = ["src"]
  ```
- Update `.gitignore`: `__pycache__/`, `.venv/`, `.idea/`
- Create `src/utils/ollama_health.py`: `check_ollama_available(base_url="http://localhost:11434") -> None` sends GET to `/api/tags`; raises `RuntimeError("Ollama is not running. Start it with: ollama serve")` on connection failure; called at the top of all CLI scripts that need Ollama
- **Test:** `tests/unit/utils/test_ollama_health.py` mock `urllib.request.urlopen`: assert raises `RuntimeError` with expected message on `ConnectionRefusedError`; assert returns `None` on normal response
- **Test:** `tests/integration/test_mypy.py` run `mypy src scripts` via subprocess; assert exit code 0
- **Verify:** `uv run python -c "import langchain; print('ok')"`
- **README:** Add Technology table (all initial dependencies + purposes); add Setup section (clone, `uv sync`, Ollama install + model pulls); add project structure diagram
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.

## ✅ Step 2: Pydantic schemas
- Create `src/schemas.py` with:
  - `WikisourceCollection`: Pydantic schema for validating Wikisource collection specifications (`document_id`, `document_title`, `author`, `page_title_template`, `total_pages`, `api_url`) moved here in 2026-03-27 refactoring for organizational consistency
  - `ChunkInfo`: `chunk_id` (SHA256 of `document_id:chunk_index`, truncated to 12 chars), `document_id`, `document_title: str | None = None`, `author: str | None = None` (lowercase), `chunk_index`, `source` (+ `extra="allow"` for domain-specific fields)
  - `ChatResponse`: `text`, `retrieved_passage_ids: list[str]`, `retrieved_contexts: list[str]`, `retrieved_source_titles: list[str]`, `language` (ISO 639-1: `^[a-z]{2}$`)
- **Test:** `tests/unit/test_schemas.py` validate construction, required fields, type enforcement, extra fields on ChunkInfo, language regex validation, page_number optional field
- **README:** No user-facing command; update project structure diagram to add `src/schemas.py`
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.
- **Deviations from plan:**
  - **Schema organization refactoring (2026-03-27):** Moved `WikisourceCollection` (originally named `WikisourceCollectionConfig`) from `src/configs/loader_configs.py` to `src/schemas.py` for consistency. Rationale: Since it uses Pydantic validation for external data, it belongs with other schemas rather than with simple config constants. This establishes the pattern: Pydantic validation schemas → `schemas.py`, simple constants/registries → `configs/`. Also renamed constant from `LETTRES_PHILOSOPHIQUES_CONFIG` to `LETTRES_PHILOSOPHIQUES` to avoid "config" terminology for data that's now clearly a schema instance.

## ✅ Step 3: Corpus ingestion loader
- Create new directories with `__init__.py`: `src/configs/`, `src/document_loaders/`; create `scripts/`
- Update `pyproject.toml` mypy config: change `packages = ["src"]` to `packages = ["src", "scripts"]`
- Update `tests/integration/test_mypy.py`: add `"scripts"` to the mypy command
- Update `.gitignore`: add `data/raw/`
- Create `src/configs/loader_configs.py`:
  - `VECTOR_DB_PATH = Path("data/chroma_db")` simplified to relative path (not resolved)
  - `WikisourceCollection` (Pydantic): `document_id`, `document_title`, `author` (lowercase), `page_title_template` (with `{n}` placeholder), `total_pages: int | None` (auto-discovered if None), `api_url` (default: `https://fr.wikisource.org/w/api.php`) **Note:** as of 2026-03-27, this schema is defined in `src/schemas.py` and imported here
  - `LETTRES_PHILOSOPHIQUES`: pre-built collection specification for Voltaire's Lettres philosophiques (renamed from VOLTAIRE_LETTRES_CONFIG, then from LETTRES_PHILOSOPHIQUES_CONFIG in 2026-03-27 refactoring)
  - `INGEST_CONFIGS: dict[str, WikisourceCollection]` registry mapping author key → collection specification; initially `{"voltaire": LETTRES_PHILOSOPHIQUES}`
- Create `src/document_loaders/wikisource_loader.py`:
  - `WikisourceLoader`: class-based loader with `load() -> list[Document]`; fetches HTML via Wikisource API; parses with `_WikisourceHTMLExtractor` (HTMLParser subclass, skip-depth tracking to strip ws-noexport, reference, reflist, script, style)
  - Metadata per Document: `document_id`, `document_title`, `author`, `source` (canonical URL), `page_number`
  - Polite delay (`delay: float = 1.0`) between requests
  - **Retry with exponential backoff** (max 3 retries, base 2s) for transient HTTP errors (429, 5xx, connection timeouts) improvement over rag-chat-1 which had no retry logic
- Create `src/utils/io.py`:
  - `save_documents_to_disk(docs, directory) -> list[Path]`: saves each Document as `page_NN.json`
  - ~~`load_documents_from_disk(directory) -> list[Document]`~~ deferred to Step 7 (not needed until combined ingestion script)
- Create `scripts/scrape_wikisource.py` CLI entrypoint: loads config, calls loader, saves to `data/raw/<document_id>/`; does NOT call `check_ollama_available()` (no Ollama dependency for scraping)
- **Test:** `tests/unit/test_script_scrape_wikisource.py` mock all external dependencies; test successful scraping, invalid author, no documents loaded, loader exception, save exception, custom output directory, output path construction, default scraping all authors (9 tests)
- **Test:** `tests/unit/configs/test_loader_configs.py` validate LETTRES_PHILOSOPHIQUES fields, `INGEST_CONFIGS` has `"voltaire"` key, VECTOR_DB_PATH correctness, WikisourceCollection validation (custom API URL, optional total_pages, default values) (6 tests)
- **Test:** `tests/unit/document_loaders/test_wikisource_loader.py` comprehensive tests for HTML parser and loader with mocked HTTP calls; test retry on 429/5xx, network errors, max retries, non-transient errors, auto-discovery, empty responses, metadata construction (15 tests for parser and loader combined)
- **Test:** `tests/unit/utils/test_io.py` test save operations: directory creation, error handling, Unicode preservation, padding (6 tests for save only; load tests deferred to Step 7)
- **README:** Added Usage > Ingestion section with `scripts/scrape_wikisource.py` command, options table, output location details, and example; updated project structure diagram to add `scripts/` and clarify directories
- **Deviations from plan:**
  - `VECTOR_DB_PATH` simplified to relative path `Path("data/chroma_db")` instead of absolute resolved path; later moved to `src/configs/common.py` in 2026-03-08 refactoring (see Step 6 deviations)
  - Config name changed from `VOLTAIRE_LETTRES_CONFIG` to `LETTRES_PHILOSOPHIQUES_CONFIG`, then to `LETTRES_PHILOSOPHIQUES` in 2026-03-27 refactoring
  - **Schema organization refactoring (2026-03-27):** `WikisourceCollection` schema (originally `WikisourceCollectionConfig`) moved from `src/configs/loader_configs.py` to `src/schemas.py` for organizational consistency. `loader_configs.py` now imports the schema and provides pre-built instances (`LETTRES_PHILOSOPHIQUES`) and registry (`INGEST_CONFIGS`). This establishes clear separation: Pydantic validation schemas live in `schemas.py`, while simple constants and registries live in `configs/`.
  - `--author` flag changed from required to optional (defaults to all configured authors)
  - Enhanced logging with user-friendly progress messages and simplified format to show real-time scraping progress
  - `load_documents_from_disk()` and associated tests deferred to Step 7 (not needed until combined ingestion script)
  - Test organization: created `tests/unit/document_loaders/conftest.py` with shared fixtures and helpers following DRY principles
  - Added integration test `tests/integration/document_loaders/test_wikisource_loader_integration.py` for external API contract testing
  - Refactored `scripts/scrape_wikisource.py` with `scrape_author()` helper function for cleaner code organization

## ✅ Step 4: Corpus ingestion chunking
- Create `src/utils/chunker.py`
- Use LangChain `RecursiveCharacterTextSplitter` (chunk_size=1200 chars, chunk_overlap=150, separators=["\n\n", "\n", ". ", " ", ""] for French prose)
- Attach chunk metadata: `chunk_id` (SHA256 of `document_id:chunk_index`[:12]), `chunk_index` (0-indexed per document); preserve all source metadata
- **Validate chunks via ChunkInfo** construct a `ChunkInfo` from each chunk's metadata before returning, ensuring schema compliance at chunking time (improvement over rag-chat-1 where ChunkInfo was defined but never enforced)
- **Test:** `tests/unit/utils/test_chunker.py` given a known Document, assert chunks are within size bounds, metadata is correct, no text is lost, ChunkInfo validation passes; test empty document edge case
- **README:** No user-facing command; update pipeline diagram to show chunking stage
- **Deviations from plan:**
  - Added 14 comprehensive tests covering all edge cases including deterministic chunk ID generation, multi-document processing, custom parameters, and validation failures
  - Added pipeline stages overview to README showing Scrape → Chunk → Embed flow
  - Used `langchain_text_splitters` import instead of `langchain.text_splitter`

## ✅ Step 5: Embedding + ChromaDB storage
- Create new directories: `src/vectorstores/` with `__init__.py`; `tests/unit/vectorstores/`
- Update `.gitignore`: add `data/chroma_db/`
- Create `tests/conftest.py`: `FakeEmbeddings(Embeddings)` fixture returning constant 8-dim vectors; disable ChromaDB telemetry via `os.environ.setdefault` before import
- Create `src/vectorstores/chroma.py` (renamed from `embed_and_store.py` for better module naming)
- `embed_and_store(chunks, collection_name="philosophes", embeddings=None) -> Chroma`:
  - Uses `VECTOR_DB_PATH` from config (no user-facing persist_dir parameter)
  - Uses `Chroma.from_documents()` with **`ids=` set to each chunk's `chunk_id`** idempotent upserts on re-run (improvement over rag-chat-1 which omitted `ids=`, causing duplicates)
  - Accepts injectable embeddings for testing; defaults to `OllamaEmbeddings(model="nomic-embed-text")`
  - Refactored with private helper functions `_get_embeddings_instance()` and `_extract_and_validate_chunk_ids()` following SRP
- Create `scripts/embed_and_store.py` CLI entrypoint: calls `check_ollama_available()`, loads chunks from disk, embeds and stores (no `--db` flag)
- **Test:** `tests/unit/vectorstores/test_chroma.py` (renamed from `test_embed_and_store.py`) ingest 2-3 fixture chunks with FakeEmbeddings; verify retrievable by similarity search; verify re-running with same IDs does not create duplicates
- **README:** Add ingestion step 2 (`scripts/embed_and_store.py`) with command, output location (`data/chroma_db/` or `$CHROMA_DB_PATH`); update project structure diagram to add `src/vectorstores/`, `data/chroma_db/`; update pipeline diagram to reference `chroma.py`
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.
- **Deviations from plan:**
  - Implemented with Python 3.13 instead of 3.14 (see "Python version downgrade" section above)
  - Module renamed from `embed_and_store.py` to `chroma.py` to eliminate module/function name redundancy and allow room for future ChromaDB utilities
  - Refactored `embed_and_store()` function with private helper functions `_get_embeddings_instance()` and `_extract_and_validate_chunk_ids()` for better separation of concerns
  - Test file renamed from `test_embed_and_store.py` to `test_chroma.py` to match module name
  - Script tests moved to `tests/unit/test_scripts/` directory for better organization
  - Added `load_documents_from_disk()` function to `src/utils/io.py` (originally planned for Step 7) with comprehensive tests for load operations
  - Made `--author` flag optional in `scripts/embed_and_store.py` (defaults to all authors), consistent with `scripts/scrape_wikisource.py`
  - Test suite includes 6 comprehensive tests for vectorstore module + 12 tests for script + 7 tests for I/O operations (vs. suggested "2-3 fixture chunks"): basic functionality, idempotent upserts, custom collection name, missing chunk_id validation, complete metadata preservation, and all CLI argument combinations
  - Fixed chunk ID generation to include `page_number` in hash (`document_id:page_number:chunk_index`) to prevent duplicate IDs across pages within the same document
  - Added ChromaDB telemetry disable and Python 3.14 compatibility workaround to `tests/conftest.py` (the workaround is no longer needed with Python 3.13 but kept for documentation)
  - **Configuration refactoring (2026-03-08):** `chroma.py` and `scripts/embed_and_store.py` updated to use shared constants from `src/configs/vectorstore_config.py` (see Step 6 deviations for full details)
  - **DB path override removal (2026-03-19):** Removed `persist_dir` parameter from `embed_and_store()` function and `--db` flag from script. Database location now configured solely via `CHROMA_DB_PATH` environment variable (defaults to "data/chroma_db"). Simplifies API by treating database location as infrastructure concern rather than user-facing parameter.

## ✅ Step 6: Retrieval chain
- Create `src/vectorstores/retriever.py`
- `build_retriever(collection_name="philosophes", embeddings=None, k=5, author=None) -> VectorStoreRetriever`
  - Uses `VECTOR_DB_PATH` from config (no user-facing persist_dir parameter)
- Wrap ChromaDB as LangChain retriever; apply author filter at retriever level via `search_kwargs={"filter": {"author": author}}` (ChromaDB metadata filter, not post-retrieval)
- **Test:** `tests/unit/vectorstores/test_retriever.py` with small fixture DB, query and assert relevant chunks returned with intact metadata; test author filter; test without filter returns all
- **Test:** `tests/integration/test_retriever.py` wire real ChromaDB + FakeEmbeddings end-to-end; embed fixtures then retrieve; verify round-trip
- **README:** No user-facing command; update pipeline diagram to show retrieval stage
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.
- **Deviations from plan:**
  - Added 7 comprehensive unit tests covering: basic retrieval, author filtering for different authors, retrieval without filter, k parameter limiting, custom collection name
  - Added 3 integration tests covering: full end-to-end round-trip with metadata preservation, multi-author filtering across full pipeline, and persistence across separate sessions
  - All tests pass; total of 10 tests vs. suggested "with small fixture DB" approach
  - Type checking passes via mypy integration test
  - **Configuration refactoring (2026-03-08):** Extracted shared constants to improve maintainability and observability:
    - Created `src/configs/common.py` with `VECTOR_DB_PATH` constant (moved from `loader_configs.py`)
    - Created `src/configs/vectorstore_config.py` with `COLLECTION_NAME`, `DEFAULT_EMBEDDING_MODEL`, and `DEFAULT_K` constants
    - Updated `retriever.py` to use constants as defaults and added logging before opening ChromaDB collection (logger.info with collection name, path, k, and author filter)
    - Updated `chroma.py` to use shared constants instead of hardcoded literals
    - Updated `scripts/embed_and_store.py` to import from new config modules
    - Added comprehensive test coverage: `tests/unit/configs/test_config_common.py` and `tests/unit/configs/test_config_vectorstore.py`
    - Updated existing tests to import constants from new locations
    - Benefits: DRY principle (constants defined once), improved observability (logging), easier maintenance (change values in one place)
  - **Model configuration consolidation (2026-03-27):** Centralized model configuration constants in `common.py`:
    - Added `DEFAULT_CHAT_MODEL = "mistral"` to `src/configs/common.py` (renamed from `DEFAULT_LLM_MODEL` to clarify it's specifically for chat, not embeddings)
    - Added `DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"` to `src/configs/common.py` (moved from `vectorstore_config.py` which now re-exports it)
  - **Chunk ID isolation (2026-03-11):** Added integration test `test_rag_chain_does_not_expose_chunk_ids_to_llm` in `tests/integration/test_rag_pipeline.py` to verify chunk IDs are preserved in metadata but never sent to the LLM in the full pipeline. Integration test count increased from 5 to 6; all 184 tests pass.
  - **DB path override removal (2026-03-19):** Removed `persist_dir` parameter from `build_retriever()` function. Database location now configured solely via `CHROMA_DB_PATH` environment variable (defaults to "data/chroma_db"). Simplifies API by treating database location as infrastructure concern.

## ✅ Step 7: Combined ingestion script
- **Goal:** Create a single `scripts/ingest.py` that can be used instead of running scrape + embed scripts separately
- Keep the two original scripts and their tests so that the two parts of ingestion can be run separately as lower level alternatives
- Create `scripts/ingest.py`: `ingest_author(author, raw_data_path, skip_scrape, skip_embed) -> None` function + `main()` with argparse
  - Flags: `--author` (optional, defaults to all registered in `INGEST_CONFIGS`), `--skip-scrape`, `--skip-embed`, `--raw-data-path` (no `--db` flag)
  - Calls existing `scrape_wikisource.py` and `embed_and_store.py` scripts via `subprocess.run()` (maintains script separation)
  - Calls `check_ollama_available()` unless `--skip-embed` (only embedding needs Ollama)
- **Test:** `tests/unit/test_scripts/test_script_ingest.py` mock all external deps; test default (scrape+embed), skip-scrape, skip-embed, all-authors, single-author, invalid-author, both-skip-flags error, custom directories, ollama availability checks, file-not-found errors, general exceptions (17 tests total covering main() and ingest_author())
- **README:** Moved two-step ingestion instructions to new ## Troubleshooting section at bottom. In section 5 (Run the ingestion pipeline), added unified `scripts/ingest.py` as primary command with comprehensive documentation of all flags and usage examples
- **Deviations from plan:**
  - `ingest_author()` signature uses positional parameters `author, raw_data_path, skip_scrape, skip_embed` (no `db_dir` parameter) directly takes author string and looks up config internally for cleaner interface
  - Added `--raw-data-path` flag for consistency with individual scripts (not in original plan)
  - **Implementation approach:** Uses `subprocess.run()` to call the existing `scrape_wikisource.py` and `embed_and_store.py` scripts rather than importing their functions this maintains complete separation between scripts and avoids the need to make scripts a Python package
  - `ingest_author()` returns `None` instead of `tuple[int, int]` since subprocess calls don't return counts
  - Final summary simplified (no database location shown)
  - Added validation to prevent both `--skip-scrape` and `--skip-embed` flags being used together
  - Added `subprocess.CalledProcessError` handling for script execution failures
  - Added 17 comprehensive tests vs. suggested 6 test scenarios, covering both main() and ingest_author() functions tests mock `subprocess.run()` and verify correct command arguments
  - Test organization follows existing pattern in `tests/unit/test_scripts/`
  - **DB path override removal (2026-03-19):** Removed `db_dir` parameter from `ingest_author()` function signature and `--db` flag from script. Database location now configured solely via `CHROMA_DB_PATH` environment variable.

## ✅ Step 8: Voltaire prompt + chat chain
- Create new directories with `__init__.py`: `src/prompts/`, `src/chains/`; create `tests/unit/chains/`
- Create `src/prompts/voltaire.py` Voltaire system prompt (irony/wit, mandatory inline citations, responds in `{language}`); export `build_voltaire_prompt() -> ChatPromptTemplate`
  - **Bilingual from the start** prompt includes `{language}` placeholder (improvement over rag-chat-1 which had to retrofit this later)
- Create `src/chains/chat_chain.py`:
  - `DEFAULT_AUTHOR = "voltaire"` canonical author key
  - `_AUTHOR_CONFIGS: dict[str, AuthorConfig]` extensible registry (AuthorConfig is a dataclass with `prompt_factory` and `exit_message` fields)
  - `build_chain(author=DEFAULT_AUTHOR, retriever=None, llm=None, prompt=None) -> Runnable[dict, ChatResponse]` unified API supporting both production use (with defaults) and testing use (with mocks); uses `VECTOR_DB_PATH` from config (no user-facing persist_dir parameter); chain accepts dict input `{"question": str, "language": str}` via `.invoke()`
  - Internal `_run(question, language) -> ChatResponse`: retrieves top-k docs, formats context with `[source: {title}, page {page_number}]` labels (page-specific from the start), invokes LLM with language parameter, returns structured ChatResponse
  - Helpers: `_format_docs_with_titles()`, `_extract_chunk_ids()`, `_extract_source_titles()` (combines document_title + page_number; fallback: title-only → source URL → "unknown")
- **Test:** `tests/unit/chains/test_chat_chain.py` mock LLM and retriever; assert chain wires retrieval + prompt correctly; test `_extract_source_titles()` with title+page, title-only, fallback to source URL, missing metadata; test empty retrieval; test unknown author raises ValueError; test language detection integration
- **Test:** `tests/integration/test_chat_chain_integration.py` wire small fixture ChromaDB (FakeEmbeddings) → real retriever → real prompt → FakeChatModel; assert full chain returns ChatResponse with correct retrieved_source_titles and non-empty text
- **README:** Add Architecture Overview section with full pipeline diagram (Ingestion, Query, Debate, Eval); update project structure diagram to add `src/prompts/`, `src/chains/`
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.
- **Deviations from plan:**
  - Created `FakeChatModel` in integration tests (similar to `FakeEmbeddings`) for testing without real LLM calls
  - Language detection support added to chain API chain accepts `language` parameter via `.invoke({"question": str, "language": str})`, but actual detection logic implemented later in Step 12 at call site (CLI/UI), not inside chain
  - Comprehensive test coverage: 21 unit tests covering all helper functions, chain wiring, error cases, and author registry; 2 integration tests covering full end-to-end pipeline with real ChromaDB and retriever
  - All tests pass; mypy type checking passes
  - **Post-implementation refactoring:**
    - Moved `DEFAULT_AUTHOR = "voltaire"` from `chat_chain.py` to `src/configs/common.py` for consistency with Step 6 config pattern; added 2 tests; all future CLI scripts will import this constant for their argparse defaults
    - **Unified API:** Merged `build_default_chain()` and `build_chat_chain()` into single `build_chain()` method. This method takes all parameters with sensible defaults, supporting both production use (`build_chain()` or `build_chain(author="gouges")`) and testing use (`build_chain(retriever=mock, llm=mock, prompt=mock)`). Eliminates API confusion and reduces code duplication. Updated all 25 test call sites. Added 1 new test for injection mode. All 154 tests pass. Single public API is clearer and more maintainable.
    - **Chunk ID isolation (2026-03-11):** Removed chunk IDs from LLM-facing context and prompt instructions. Chunk IDs are internal metadata for debugging (visible only with `--show-chunks` flag) and should never be sent to the LLM or appear in responses. Changes: (1) Updated `src/prompts/voltaire.py` to remove `| chunk_id: xxx` from citation format instruction, (2) Updated `src/chains/chat_chain.py::_format_docs_with_titles()` to format context as `[source: {title}, page {page}]` without chunk IDs, (3) Added unit test `test_prompt_does_not_instruct_chunk_id_citations` to verify prompt doesn't instruct chunk ID citations, (4) Updated existing `test_context_formatting` to assert chunk IDs are NOT in LLM input, (5) Added integration test `test_rag_chain_does_not_expose_chunk_ids_to_llm` to verify end-to-end pipeline isolation. All 184 tests pass.
    - **Prompt refinement (2026-03-15, commit e372784):** Strengthened LLM prompting for better instruction clarity and citation control:
      1. Rewrote Voltaire prompt from French to English LLMs follow English instructions more reliably
      2. Enhanced prompt with explicit formatting examples showing correct vs. incorrect citation placement (citations must appear at end of sentences, never at beginning of paragraphs)
      3. Created dedicated test file `tests/unit/prompts/test_voltaire.py` with comprehensive prompt validation tests
      4. Refactored and reorganized tests in `tests/unit/chains/test_chat_chain.py` for better clarity and maintainability
    - **Personalized exit messages (2026-03-15, commit 8d9cc29):** Extended author configuration to include UI-related metadata:
      1. Changed `AuthorConfig` from tuple `(prompt_factory, language)` to frozen dataclass with fields: `prompt_factory: Callable[[], ChatPromptTemplate]` and `exit_message: str`
      2. Added personalized exit messages displayed when user exits interaction (e.g., "Je vous embrasse - V" for Voltaire)
      3. CLI exit message display: shown when user exits via `quit`, Ctrl+C, or EOFError (3 additional tests in `test_script_chat.py`)
      4. Web UI exit message display: shown via toast notification when user clicks "Clear conversation" button (2 additional tests in `test_chat_ui.py`)
      5. This change establishes pattern for extending author config with non-LLM metadata (UI strings, personality traits, etc.) while keeping prompt logic separate
    - **DB path override removal (2026-03-19):** Removed `persist_dir` parameter from `build_chain()` function. Database location now configured solely via `CHROMA_DB_PATH` environment variable (defaults to "data/chroma_db"). Simplifies API by treating database location as infrastructure concern.

## ✅ Step 9: Chat CLI script
- Create `scripts/chat.py` interactive CLI chat loop; flags: `--author`, `--show-chunks`, `--verbose` (no `--db` flag); calls `check_ollama_available()`; prints deduplicated "Sources:" footer (with page numbers); exits on `quit`, Ctrl+C, EOFError
- **Important:** Import and use `DEFAULT_AUTHOR` from `src.configs.authors` as the default value for `--author` argparse argument
- **Test:** `tests/unit/test_scripts/test_script_chat.py` mock `build_chain` and `input()`; assert CLI flags forwarded, chain invoked per question, source footer always printed, chunks only with `--show-chunks`, all exit paths
- **README:** Add CLI chat section: `scripts/chat.py` command, all flags table; add Example Usage section with French and English chat examples
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.
- **Deviations from plan:**
  - `DEFAULT_AUTHOR` is imported from `src.configs.authors` (not `src.configs.common` as stated in plan) this matches the actual codebase structure from Step 8
  - Created comprehensive test suite with 28 tests (vs. suggested basic mocking) covering:
    - Helper functions: `deduplicate_sources()`, `format_sources_footer()`, `format_chunks_output()` (7 tests)
    - Interactive chat loop: `run_interactive_chat()` (14 tests) all flags, exit paths, error handling, multiple questions
    - Main function: `main()` (7 tests) argument parsing and forwarding
  - All tests use proper mocking via `@patch` decorators and assert on behavior, not implementation
  - Logging tests use `caplog` fixture instead of `capsys` for proper log capture
  - Script includes helper functions for formatting output (following SRP)
  - Enhanced error handling with try/except around chain invocation to allow continuation after errors
  - Verbose logging includes debug messages for chain invocation and initialization steps
  - All 178 tests pass (including existing tests from previous steps)
  - **Chunk ID isolation (2026-03-11):** Added test `test_chunk_ids_not_in_response_output` to verify that chunk IDs never appear in the main chat output (they should only appear in the `--show-chunks` section). This test ensures chunk IDs remain internal debugging metadata and don't leak into user-facing responses. Test count increased from 28 to 29; all 184 tests pass.
  - **DB path override removal (2026-03-19):** Removed `--db` flag and `db_path` parameter from `run_interactive_chat()` function. Database location now configured solely via `CHROMA_DB_PATH` environment variable. Simplifies CLI interface.

## ✅ Step 10: Web UI
- Add dependency: `uv add --optional ui streamlit`
- Create `chat_ui.py` chat interface with:
  - Text input for user questions
  - Response text display with deduplicated sources caption (page-specific)
  - Sidebar: author selector (no DB path input)
- **Test:** `tests/unit/test_chat_ui.py` mock Streamlit API; assert title renders, session_state initialised, question forwarded to chain, messages appended, sources caption shown, early return on no input, st.error on ValueError
- **Verify:** `uv run streamlit run chat_ui.py` manual browser testing
- **README:** Add Streamlit UI section: launch command, URL (`http://localhost:8501`), sidebar config description; update project structure diagram to add `chat_ui.py` at root
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.
- **Deviations from plan:**
  - Created comprehensive test suite with 24 tests (vs. suggested basic mocking) covering:
    - Helper functions: `deduplicate_sources()`, `format_sources_caption()` (5 tests)
    - Session state initialization: empty state, existing state (2 tests)
    - Chain rebuilding: first time, author changed, no change, error handling (8 tests)
    - Main UI function: rendering, sidebar, message display, user input processing, error handling (9 tests)
  - Added `SessionStateMock` custom test fixture to support both dictionary-style and attribute-style access for Streamlit's session_state
  - All tests use proper mocking via `@patch` decorators with context managers for `st.chat_message`, `st.spinner`, and `st.sidebar`
  - Enhanced UI features:
    - Automatic chain rebuild when configuration changes (author only)
    - Message history cleared when switching authors
    - Loading spinner with "Reflecting..." message during response generation
    - Graceful error handling with user-friendly messages for Ollama availability, configuration errors, and chain invocation failures
    - Page configuration with custom title and icon
    - Helpful sidebar caption explaining RAG functionality
  - README updated with comprehensive documentation: Technology table (added Streamlit), project structure (added chat_ui.py), and detailed "Chat via Web UI" section
  - All 208 tests pass (including new chat_ui tests); mypy type checking passes
  - **DB path override removal (2026-03-19):** Removed "Database Path" text input from sidebar and removed `db_path` parameter from `rebuild_chain_if_needed()` function. Database location now configured solely via `CHROMA_DB_PATH` environment variable. Simplifies UI by removing infrastructure concern from user interface.

## ✅ Step 11: User interface localization (i18n)
- **Goal:** Provide localized user-facing strings for chat interfaces (CLI and web UI) with language-appropriate messages
- Add dependencies: `pyyaml`, `types-pyyaml` (dev dependency for type checking)
- Create `locales/` directory at project root with YAML files for each supported language:
  - `locales/en.yaml` English strings
  - `locales/fr.yaml` French strings
  - Structure: nested YAML with categories (chat, status, sources, errors) containing message templates with `{placeholders}` for interpolation
- Create `src/i18n/` package with:
  - `messages.py` core localization module:
    - `SUPPORTED_LANGUAGES: frozenset[str]` explicit set of available locales (`"en"`, `"fr"`)
    - `load_messages(language) -> dict[str, Any]` loads and caches YAML files; falls back to `DEFAULT_RESPONSE_LANGUAGE` if language unsupported
    - `get_message(key, language, **kwargs) -> str` retrieves localized string with optional interpolation; automatically capitalizes author names
    - `clear_cache() -> None` testing utility for cache invalidation
    - Private helper `_get_nested_value()` for dot-notation key traversal
  - `keys.py` type-safe message key constants (e.g., `CHAT_CHATTING_WITH = "chat.chatting_with"`) to prevent typos and enable IDE autocomplete
  - `key_registry.py` dynamic registry that collects all keys from `keys.py` into `ALL_REQUIRED_KEYS: frozenset[str]` for validation purposes
  - `__init__.py` exports `get_message` and `clear_cache` as public API
- Create `src/utils/formatting.py` unified formatting utilities:
  - `deduplicate_sources(response) -> list[str]` preserves order of first appearance
  - `format_sources(response, language) -> str` markdown-formatted source citations using localized labels; works for both CLI (readable plaintext) and web UI (rendered markdown)
- Modify `scripts/chat.py` and `chat_ui.py`:
  - Import localization functions from `src.i18n` and `src.utils.formatting`
  - Replace hardcoded English strings with `get_message()` calls using constants from `src.i18n.keys`
  - Use `format_sources()` for consistent source citation formatting
  - Messages adapt to detected response language for better user experience
- **Test:** `tests/unit/i18n/test_messages.py` comprehensive coverage (241 lines / 42 tests):
  - Locale file loading with caching
  - Fallback to default language for unsupported locales
  - Nested key traversal with dot notation
  - String interpolation with and without author capitalization
  - Error handling for missing files, invalid keys, malformed YAML, non-string values
  - Cache clearing functionality
  - Integration test validating all registered keys exist in all locale files
- **Test:** `tests/unit/utils/test_formatting.py` comprehensive coverage (144 lines / 20 tests):
  - Source deduplication while preserving order
  - Markdown formatting for both languages
  - Edge cases: empty sources, single source, multiple sources, duplicate sources
- **Test:** Update `tests/unit/test_scripts/test_script_chat.py` and `tests/unit/test_chat_ui.py` refactor to use localization (removed ~150 lines of duplicated formatting logic replaced by shared utilities)
- **Test:** Add `tests/conftest.py` fixture: `reset_i18n_cache` for clean test isolation
- **README:** Update project structure diagram to add `locales/` directory and `src/i18n/` package
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.
- **Deviations from plan:**
  - Localization system was not in original plan; added as enhancement after completing Step 10 (Web UI)
  - Design benefits:
    - **DRY principle:** Eliminates ~150 lines of duplicated string literals and formatting logic across CLI and UI modules
    - **Type safety:** Constants in `keys.py` prevent typos and provide IDE autocomplete
    - **Extensibility:** Adding a new language requires only a new YAML file; no code changes
    - **Testability:** Shared formatting utilities have single test suite instead of duplicated tests
    - **User experience:** Messages adapt to detected response language for native feel
  - Implementation approach uses YAML instead of gettext/po files for simplicity and better support for nested message structures
  - Key registry uses dynamic introspection to auto-discover all defined keys, reducing maintenance burden
  - Comprehensive test coverage: 62 tests added (42 for i18n module, 20 for formatting utilities)
  - All 270+ tests pass; mypy type checking passes

## ✅ Step 12: Language detection utility
- **Goal:** Standalone language detection module, decoupled from the chain (chain already has `{language}` placeholder from Step 8)
- Add dependency: `langdetect` (add via `uv add langdetect`)
- Create `src/utils/language.py`: `detect_language(text, default="fr", min_length=15) -> str` using `langdetect.detect_langs()` return LOCALIZATION_LANGUAGES default if text shorter than `min_length` or top language confidence < 0.7; graceful fallback on exception
- Wire into CLI/UI: Both `scripts/chat.py` and `chat_ui.py` call `detect_language(question)` before invoking chain; pass detected language to `chain.invoke({"question": ..., "language": ...})`; chain sets `ChatResponse.language` from input
- **Test:** `tests/unit/utils/test_language.py` French/English detection, empty/whitespace → default, short text → default, low-confidence → default, exception → default
- **Test:** `tests/unit/chains/test_chat_chain.py` add tests verifying chain accepts language parameter and passes it to prompt correctly
- **README:** Update CLI and UI sections to note auto-detected response language; add note about English responses translating French passages
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.
- **Deviations from plan:**
  - Implementation uses `confidence` parameter (default 0.7) instead of `default` parameter `detect_language(text, min_length=15, confidence=0.7)` reads default from `DEFAULT_RESPONSE_LANGUAGE` constant for consistency with config system
  - Chain API changes: Added `language` parameter to `chain.invoke(question, language=...)` for explicit language override; detection happens at call site (CLI/UI), not inside `_run()`. Removed `detect_user_language` boolean parameter. This design:
    - Separates detection (caller's concern) from chain logic (LLM invocation)
    - Makes testing simpler inject desired language directly
    - Allows override for use cases where language is known
  - Comprehensive test coverage: 18 unit tests (vs. suggested 6) covering all edge cases: French, English, Spanish, Swahili, empty/whitespace, short text, custom min_length, custom confidence, low/high confidence thresholds, detection failures, exceptions
  - Added 5 integration tests (`tests/integration/test_language_detection_integration.py`) to verify language flows through full chain with FakeChatModel: French detected, English detected, Italian (not in SUPPORTED_LANGUAGES) detected, config overrides detection, detection failure fallback
  - Added 3 external tests (`tests/external/test_language_detection_external.py`) with real Ollama LLM to verify end-to-end behavior: French question → French response, English question → English response, Portuguese question → Portuguese response (demonstrates support for languages beyond SUPPORTED_LANGUAGES)
  - All 290 tests pass (18 unit + 5 integration + 3 external + existing tests); mypy type checking passes
  - README updated with language detection documentation in Architecture section and CLI/UI usage notes
  - Created `tests/external/` directory for external-only test files (separate from integration tests which don't make real network calls)
  - `SUPPORTED_LANGUAGES` renamed to `LOCALIZATION_LANGUAGES` because this set does not prevent users with other languages from using the app. Language detection improves user experience by providing localized UI elements and guiding the agent to use the user's language. The app is optimized for French and English, but it can handle any natural language that is supported by the underlying chat LLM. So there's no need to block functionality completely if the user submits a prompt in a language for which the app doesn't have translations for UI elements. The UI elements default to English in that case.

## Step 13: Evaluation harness
- Follow detail on eval-harness-spec_v3.md.

## ✅ Step 14: Mistral provider support
- **Goal:** Add the Mistral API as an opt-in chat and embedding provider with pinned models, and stamp the embedding model on the index so a mismatch fails loudly. Ollama stays the default. The Mistral cutover step switches the default and builds the committed index; the Heroku preparation and deploy and domain steps ship exactly that configuration.
- **Why:** Heroku cannot run Ollama as sidecar, so a public site needs a remote model host. Ollama's public API does not support the embedding and chat models that are currently working best for this application. To access those models from a heroku app, the best option at this point in time is to call them via Mistral's public API. The application has the flexibility to use Ollama locally for development and Mistral's API for production, but it is more desirable that we use the same LLM access pattern for both local development and prod to align those two environments. For example, this allows running of the eval harness on dev with the same parameters that are used in prod. Any regressions related to LLM access and performance will be noticed in the dev environment before pushing to prod.
- **Design Decisions:**
  - **Provider:** Mistral API, keeping the Mistral model family with one provider and one key. Ollama Cloud failed its spike (below). Self-hosted Ollama on an EC2 GPU is iced as "[Infra] Host Ollama on an EC2 GPU instance" in `BACKLOG.md`.
  - **Reference configuration:** Mistral is the code default when no environment variables are set, so local development and production run the same models. Ollama stays available as an opt-in offline option and is not routinely evaluated. The default switch happens in the Mistral cutover step, not here.
  - **Pinned models:** `mistral-small-2603` (chat) and `mistral-embed-2312` (embeddings). Never the `-latest` aliases: a repointed embedding alias would embed questions with a different model than the index and silently return wrong chunks, and a repointed chat alias would make eval runs incomparable. A pinned model that is retired fails loudly, and an upgrade is a deliberate change backed by an eval run.
  -** Stamp check scope:** compares (to prevent drift) the embedding model used to produce the current corpus embeddings to the embedding model name configured in the code for vectorization of user prompts. This check intentionally does not look at the model that is actually served from the provider (e.g., Ollama, Mistral API) to prevent brittleness in production. This is an explicit tradeoff. If the LLM provider quietly updates a model, renames it, or adds a new model alias, luminary tolerates that change. The quality of outputs might be slightly different from what is measured in evals, but that is preferable to crashing the app in production. The real risk in production is the retirement of a model. Subsequent steps in this spec add tooling to mitigate that risk.
  - **Index ships in git:** the built Mistral index is committed, so the deployed index is exactly the evaluated one. Building it during deploy would call the API on every deploy and could differ from what was evaluated.
  - **Eval tracking:** one golden dataset for all configurations. Baselines are compared only between runs whose snapshots share chat model, embedding model, and corpus version.
  - **Cost control:** a monthly spending limit on each Mistral key (set on `luminary-local`; hard stop versus alert not verified), plus the app caps added in the Heroku preparation step.
- **Spike testing results:**
  - **Ollama Cloud: failed.** The key authenticated for `/api/tags`, but neither `mistral` nor `bge-m3` is offered; `/api/chat` returned `model 'mistral' not found`; `/api/embed` returned `unauthorized`. Ollama Cloud hosts a curated set of large chat models and no embedding models ([ollama/ollama#17129](https://github.com/ollama/ollama/issues/17129)). Pairing another Ollama Cloud chat model with a separate embeddings provider was rejected: it still forces a re-embed and adds a second provider and key. Revoke the `luminary-local` key on ollama.com.
  - **Mistral API: passed.** 71 models listed. `mistral-small-latest` resolves to `mistral-small-2603` and `mistral-embed` to `mistral-embed-2312`; neither is marked deprecated. Chat returned a normal French reply to "Bonjour" (32 tokens). Embeddings returned a 1024-dimension vector; the input limit is 8,192 tokens, well above our chunk size. Pricing was not recorded, by Product Owner decision.

### A. Stamp the embedding model on the index and refuse a mismatch
- **Why first:** `bge-m3` and `mistral-embed` both produce 1024-dimension vectors, so querying an index with the wrong model raises no error and returns plausible but wrong chunks.
1. **Add tests** (follow the Test Development Workflow)
   - `tests/unit/vectorstores/test_corpus_stamp.py`: a freshly ingested collection carries the embedding provider and model next to the corpus version.
   - `tests/unit/vectorstores/test_retriever.py`: a retriever built with a different configured embedding model fails with an error naming both models; an unstamped index opens with a logged warning and still returns results.
   - Fakes only, no network.
2. **Implement**
   - When ingestion builds the Chroma collection, record the embedding provider and model in the collection metadata, next to the corpus version that `src/vectorstores/chroma.py` already stamps.
   - When the retriever opens the collection, compare the stamp against `get_embedding_provider()` and `get_embedding_model()` and fail with an error naming both values if they differ. An unstamped (older) index logs a warning and keeps working.
3. **Check In:** Confirm with the Product Owner.

### B. Mistral provider as an opt-in option
- **Ollama stays the default in this step.** The Mistral cutover step switches the default together with the Mistral index, so no step leaves the default configuration querying a `bge-m3` index with `mistral-embed`.
1. **Add tests for provider config and builders** (follow the Test Development Workflow)
   - `tests/unit/configs/test_provider_config.py`: `mistral` parses for both `LLMProvider` and `EmbeddingProvider`; with no env vars the provider is still `ollama`; `LLM_PROVIDER=mistral` with no `LLM_MODEL` resolves to `mistral-small-2603`, and `EMBEDDING_PROVIDER=mistral` to `mistral-embed-2312`; `LLM_PROVIDER=ollama` with no `LLM_MODEL` resolves to `mistral`, and `EMBEDDING_PROVIDER=ollama` to `bge-m3`; a Mistral provider with no `MISTRAL_API_KEY` fails with a clear message; the chat builder sets `DEFAULT_TEMPERATURE`, `random_seed=DEFAULT_LLM_SEED`, and `max_tokens=DEFAULT_MAX_RESPONSE_TOKENS`.
   - `tests/unit/configs/test_config_common.py` and `tests/unit/configs/test_config_vectorstore.py`: replace assertions on the single `DEFAULT_CHAT_MODEL` and `DEFAULT_EMBEDDING_MODEL` constants with the per-provider defaults.
   - New `tests/external/test_mistral_external.py` (`external` marker; needs `MISTRAL_API_KEY` and network): one real chat call returns text, one real embedding call returns a 1024-dimension vector.
2. **Implement provider config and builders**
   - Add `langchain-mistralai`. Add `MISTRAL` to `LLMProvider` and `EmbeddingProvider` in `src/configs/provider_config.py`; build `ChatMistralAI` and `MistralAIEmbeddings` from `MISTRAL_API_KEY`.
   - Default models are per provider (a mapping from provider to default model). Replace the single `DEFAULT_CHAT_MODEL` and `DEFAULT_EMBEDDING_MODEL` constants (`src/configs/common.py`, re-exported by `src/configs/vectorstore_config.py`) with that mapping, and update every importer.
   - Chat builder sets temperature `DEFAULT_TEMPERATURE`, `random_seed=DEFAULT_LLM_SEED`, and `max_tokens=DEFAULT_MAX_RESPONSE_TOKENS` (new constant in `src/configs/common.py`), so the eval harness runs with the same response cap as production. Choose the cap above the longest answers in recent eval runs so it does not truncate normal answers. Keep the client's retry on rate limits (429) enabled so eval runs survive per-account limits.
3. **Check In:** Confirm with the Product Owner.
4. **Add tests for startup check and eval snapshot** (follow the Test Development Workflow)
   - New `tests/unit/utils/test_provider_check.py`: Ollama providers run the existing health check; Mistral providers pass with a key present and fail with a clear message without one.
   - Call sites (`tests/unit/test_chat_ui.py`, `tests/unit/test_scripts/test_script_chat.py`, `test_script_ingest.py`, `test_script_embed_and_store.py`, `test_script_run_eval.py`): each runs the provider-aware check at startup instead of the Ollama-only one.
   - `tests/unit/eval/test_runner.py`: `get_system_snapshot` fills the Ollama process fields when a provider is Ollama and leaves them empty when both are Mistral.
5. **Implement startup check and eval snapshot**
   - Replace the Ollama-only startup checks with a provider-aware check: Ollama keeps the existing health check; Mistral checks the key is present. Call sites: `chat_ui.py`, `scripts/chat.py`, `scripts/ingest.py`, `scripts/embed_and_store.py`, `scripts/run_eval.py`.
   - Eval snapshot (`get_system_snapshot` in `src/eval/runner.py`): capture the Ollama process fields only when a provider is Ollama; leave them empty otherwise.
6. **Simple changes (no TDD: a one-line swap and docs, verified by mypy and by running the script)**
   - Switch `src/eval/golden/scripts/query_for_golden_dataset.py` to `build_embeddings_from_env()`. Today it builds `OllamaEmbeddings(model=DEFAULT_EMBEDDING_MODEL)` directly, which ignores the configured provider and breaks once Mistral is selected. Confirm by running the script once.
   - Update `.env.example` and the `DEVELOPMENT.md` variable table with the per-provider default models and how to opt into Mistral. In `.env.example`, show provider and model values as comments, not set values: a copied `LLM_MODEL=mistral` would be sent to the Mistral API and bypass the per-provider default.
7. **Spike (no TDD: exploration of API behavior)**
   - Run `tests/external/test_model_determinism.py` once with `LLM_PROVIDER=mistral`: the API does not guarantee identical output even with a seed. If responses differ, scope that test to Ollama explicitly and carry the finding into the Mistral baseline eval.
8. **Check In:** Confirm with the Product Owner.

- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure. Full suite and mypy pass.
  - Part A
    - Ingestion guards the index: `embed_and_store` refuses at startup to write into an index stamped with a different embedding model or into an unstamped index that already has chunks. This keeps vectors from two models out of one collection. The fix hint points `CHROMA_DB_PATH` at a new directory instead of deleting the current one.
    - Stamp passed explicitly: `embed_and_store` takes the stamp as an argument (like `corpus_version`), so it records the model that did the embedding, not whatever the environment says.
  - Part B
    - After refactoring provider selection to make it agnostic (and before adding mistral api as an option), I ran the eval to confirm that adding the 1500-token cap with the existing configuration did not impact responses. The responses on the new eval (artifact `evals/runs/2026-12-31T19-49-51.json`) match exactly the previous eval artifact for every answer (word for word), metric score, and aggregate.
    - Added capability to retry on 429 errors (rate limiting) and 5XX errors. `langchain-mistralai` includes this functionality in its class for embedding, but not for chat. We will need that capability if we start calling Mistral API for the chat chain.
    - Response cap applies to both providers (`DEFAULT_MAX_RESPONSE_TOKENS = 1500`), so Ollama and Mistral runs differ only by model. The longest stored eval answer is about 750 tokens.
    - Added use of an offline character tokenizer for sizing batches because that is required for Mistral API embeddings. I added one to avoid the default behavior of downloading a gated HuggingFace tokenizer each time the Mistral embeddings client is created. This new tokenizer is only used for sizing batches.
    - Pinned to `langchain-mistralai` 1.1.x because the next version (1.2.x) forces a `langchain-core` upgrade. That upgrade is planned and tracked in BACKLOG.md.
    - Executed the determinism test. Discovered that (unlike responses from Ollama local setup) responses from Mistral API vary between runs despite temperature 0 and a seed. Apparently this is common for commercial providers and may be due to batching activity and floating point rounding issues. Updated `test_model_determinism.py` to run only for deterministic LLM providers. When I cut over from local Ollama to Mistral API for chat LLM provisioning, I plan to update the eval runs to look make multiple calls per example and use the average performance for scoring.
    - Manually validated the changes by exercising the chat pathways using many different combinations of unspecified and specified environment variable. All validation tests passed.

## Step 15: Operational tooling
- **Goal:** Add the model availability check script and record latency and token usage per eval run. Both are standalone operational improvements that do not change runtime behavior.

### A. Model availability check
- **Why:** Mistral retires dated models after notice. A retired chat model takes chat down until the model is switched and re-evaluated; a retired embedding model also requires re-embedding the corpus. This check gives warning before that happens. Run it before every deploy and periodically (see the Heroku runbook).
1. **Add tests** (follow the Test Development Workflow)
   - New `tests/unit/test_scripts/test_script_check_models.py`: with a fake model list, each configured model is reported present, deprecated (showing `deprecation` and `deprecation_replacement_model`), or missing; exit code is zero only when every configured model is present. No network.
   - `tests/external/test_mistral_external.py`: one real call to `https://api.mistral.ai/v1/models` returns entries with the `id`, `deprecation`, and `deprecation_replacement_model` fields the script reads.
2. **Implement**
   - Add `scripts/check_models.py`: reads `https://api.mistral.ai/v1/models` and, for each configured Mistral model, reports present, deprecated, or missing. Exits non-zero when any configured model is deprecated or missing.
3. **Check In:** Confirm with the Product Owner.

### B. Record latency and token usage per eval run
- These are reported only, with no pass/fail thresholds: latency is too noisy in a batch run to gate on. Store token counts rather than dollars so old runs stay valid when prices change.
- **Why here:** the Mistral baseline eval (in the Mistral cutover step) then shows quality, speed, and cost for Mistral in one run. It also serves the "latency measured" criteria on the reranker, hybrid retrieval, and query rewriting stories in `BACKLOG.md`.
1. **Add tests** (follow the Test Development Workflow)
   - `tests/unit/schemas/test_eval.py`: `ExampleResult` accepts response time and input and output token counts, with null token counts allowed; an older artifact without these fields still loads.
   - `tests/unit/eval/test_runner.py`: per-question timing and token counts are recorded (null when the provider does not report tokens); the run summary computes median, 95th percentile, and totals; existing quality metrics and pass/fail results are unchanged.
   - `tests/integration/eval/test_eval_report_template.py`: the report template includes the new speed and token fields.
   - Fakes only, no network.
2. **Implement**
   - For each eval question, record the response time and the input and output token counts on `ExampleResult` in `src/schemas/eval.py`. Each run reports median and 95th percentile response time and total input and output tokens.
   - Add the new fields to the eval report template and the schema guardrail tests.
3. **Check In:** Confirm with the Product Owner.

- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure. Full suite and mypy pass.

## Step 16: Mistral cutover
- **Goal:** Build the Mistral index, switch the default provider to Mistral, and run the baseline eval. This is the default switch; the Heroku preparation and deploy and domain steps ship exactly this configuration.
- **Prerequisite:** the Mistral provider support step and the operational tooling step are complete.

1. **Add tests** (follow the Test Development Workflow)
   - `tests/unit/configs/test_provider_config.py`: with no env vars the provider is `mistral` and the models are `mistral-small-2603` and `mistral-embed-2312`.
   - `tests/unit/configs/test_config_vectorstore.py`: the default `CHROMA_DB_PATH` is `indexes/mistral-embed-2312/`.
   - `tests/integration/eval/test_golden_dataset_integration.py`: every `expected_chunk_ids` entry in the latest golden dataset exists in the committed Mistral index. This reads the real index, so it stays red until the index is built.
   - `tests/integration/test_committed_index_stamp.py`: with no env vars, the embedding stamp on the committed index equals `configured_embedding_stamp()`. A change to the default embedding model without a rebuild then fails the suite instead of production. This reads the real index, so it stays red until the index is built.
   - New `tests/unit/test_scripts/test_script_generate_golden_dataset.py` and `tests/unit/test_scripts/test_script_rechunk_expected_ids.py`: with `EMBEDDING_PROVIDER=mistral` and no `MISTRAL_API_KEY`, the script exits with code 1 at startup for either `--provider` value, before any judge call. With `--provider ollama`, an unreachable Ollama still exits with code 1. Fakes only, no network.
2. **Build the index and switch the default**
   - Build the Mistral index into a clean, empty tracked directory, `indexes/mistral-embed-2312/`. In the same change, make Mistral the default provider for chat and embeddings and make that directory the default `CHROMA_DB_PATH`, so the default embedding model and the default index always match. The Ollama index stays at the gitignored `data/chroma_db/` and is selected with `CHROMA_DB_PATH` when using Ollama. Commit the Mistral index.
   - Chunk ids derive from position, not the embedding model, so the golden dataset's `expected_chunk_ids` should stay valid; the integration test above proves it.
   - Update `.env.example` and the `DEVELOPMENT.md` variable table: Mistral is the default; describe how to opt into Ollama, including `CHROMA_DB_PATH=data/chroma_db/` for the Ollama index.
   - External tests (`tests/external/`) call `build_chain()`, so they now follow the Mistral default and hit the API. Update their prerequisite docstrings.
   - Golden dataset scripts (`src/eval/golden/scripts/generate_golden_dataset.py`, `rechunk_expected_ids.py`) search the index with the app's embedding provider, but their startup check covers only the judge model. Add `check_providers_or_exit` at startup and keep the judge's Ollama check. Without this, a missing `MISTRAL_API_KEY` under the new default fails at the first search instead of at startup, possibly after paid judge calls.
3. **Check In:** Confirm with the Product Owner.
4. **Run the baseline eval (no TDD: an experiment whose output is an eval report, not code)**
   - Run the eval for English and French twice with identical settings, to measure run-to-run noise on the API (local Ollama with a fixed seed was repeatable; the API may not be). Compare per language and per metric against the latest Ollama baseline with the same corpus version, using the roughly plus or minus 0.05 aggregate noise floor from `eval_report_2026-07-13T13-07-25.md`.
   - Interpret retrieval deltas with care: the golden expected chunks were picked by an LLM judge from the top 15 `bge-m3` candidates (`retrieve_candidate_chunks` in `src/eval/golden/dataset_generation.py`), so the answer key leans toward `bge-m3`. A small retrieval drop is weaker evidence against `mistral-embed` than it looks; a gain is stronger evidence for it.
   - The prompts were tuned on the 7B Ollama model. If citation format or voice regress on `mistral-small-2603`, fix the prompt here and re-run, for at most 3 fix-and-rerun rounds. Anything still open after that becomes a story in `BACKLOG.md`. Prompt wording is judged by the eval, not by unit tests; the existing prompt tests in `tests/unit/prompts/test_voltaire.py` must still pass.
   - Report the recorded speed and token usage alongside quality, per language.
   - Write a narrative eval report with an adopt or reject recommendation. On reject, stop and revisit the iced EC2 story with the Product Owner.
5. **Check In:** Confirm with Product Owner.

- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure. Full suite and mypy pass.

## Step 17: Heroku preparation
- **Goal:** Verify that the app fits within Heroku's slug and memory limits, add app-side usage caps, and add runtime logging before launch.
- **Why:** Everything runs only on a local machine, so nobody else can use Luminary. Speed to a public URL is the priority.
- **Prerequisite:** the Mistral cutover step complete and its baseline eval approved by the Product Owner.

### A. Slug size and memory spike (no TDD: exploration of platform limits)
- **Why first:** chromadb plus the committed index is the biggest deploy risk against Heroku's 500MB slug limit and 512MB dyno memory. Find out before building anything else for the deploy.
- `Procfile`: `web: streamlit run chat_ui.py --server.port=$PORT --server.address=0.0.0.0`. Make Streamlit installable by the Heroku uv build (move it into core dependencies or install the `ui` extra).
- Do a throwaway deploy to a Heroku app and record slug size and dyno memory under one chat question. If either is over the limit, stop and revisit the hosting plan with the Product Owner.
- **Check In:** Confirm with the Product Owner.

### B. App changes before launch
1. **Review terms (no TDD: reading):** review Mistral's data retention, training, and data residency (EU hosting) terms for API traffic. The result decides the wording of the data notice below, not whether it is shown.
   - Confirm whether the Mistral monthly spending limit is a hard stop or only an alert, and set one on the production key. If it only alerts, the app caps below are the only hard bound on spend, so choose their values with that in mind.
2. **Add tests** (follow the Test Development Workflow)
   - `tests/unit/test_chat_ui.py`: a question over the length cap is rejected with a localized message and never reaches the chain; once the per-session message cap is reached, further questions are refused with a localized message; questions under both caps behave as today.
   - `tests/unit/test_chat_ui.py`: a one-line data notice renders on every page load, in every locale.
   - `tests/unit/configs/test_config_common.py`: the two cap constants exist and are positive.
   - `tests/unit/utils/test_http_retry.py`: retries stop once a total wait budget is used up, even if retries remain.
   - `tests/unit/test_chat_ui.py`: a chat call that still fails after retries (rate limit or server error) shows a localized "busy, try again" message instead of a raw error.
   - The registered-keys check in `tests/unit/i18n/test_messages.py` covers the new refusal, busy, and notice message keys in every locale.
3. **Implement**
   - A cap on question length and a per-session message cap in `st.session_state`, beside the response-token cap set in the Mistral provider support step. These bound casual abuse; the provider spend limit is the backstop.
   - Add both cap constants to `src/configs/common.py` and the refusal messages and data notice through `src/i18n`.
   - Show the data notice always, because every question is sent to a third party. Base wording: "Questions are sent to Mistral AI to generate answers. Luminary does not store them." Adjust it to match the terms review (for example, if Mistral retains or trains on API traffic).
   - Bound the retry wait for web users: `RetryingTransport` (Mistral provider support step) can wait about 2.5 minutes in total (5 retries, up to 30 seconds each), which would be ok for eval runs but would be too long for a live user. Add a total wait budget to the transport.
4. **Check In:** Confirm with the Product Owner.

### C. Runtime logging
- **Why:** Once the UI runs on Heroku, logs are the only way to see which provider and model answered, how long it took, what it cost in tokens, and whether rate limits are being hit. Today `chat_ui.py` logs nothing and `RetryingTransport` retries silently, so rate limiting would look like plain slowness.
1. **Add tests** (follow the Test Development Workflow, using `caplog`)
   - `tests/unit/test_chat_ui.py` and `tests/unit/test_scripts/test_script_chat.py`: startup logs the chat and embedding provider and model once.
   - `tests/unit/chains/test_chat_chain.py`: each chat turn logs one line with provider, model, response time, and input and output token counts (null when the provider does not report them); the question and answer text are not logged.
   - `tests/unit/utils/test_http_retry.py`: each retry logs a warning with the status code, attempt number, and wait time; a response that is not retried logs nothing.
   - `tests/unit/test_chat_ui.py`: when a chat call fails, the logs contain the exception type and status code but not the question text, the answer text, or a traceback.
   - `tests/unit/test_chat_ui.py`: the web UI's log level is info, so debug lines (such as the question logged by `scripts/chat.py`) never reach production logs.
   - `tests/unit/chains/test_chat_chain.py`: the per-turn line carries no session id, IP address, or other user identifier.
2. **Implement**
   - **Privacy rule:** question and answer text are never logged in the web path, whatever the terms review finds. Nor is anything that identifies a user. Keeping user text for debugging or quality work would be a separate story with consent, a retention limit, and an updated notice.
   - Log the providers and models at startup in the web UI and CLI, beside the provider check.
   - Log one line per chat turn in `src/chains/chat_chain.py`, reading token counts from the model response's usage metadata.
   - Log failed chat calls in the web UI with exception type and status code only. Exception messages and tracebacks from the provider client can contain request content.
   - Log each retry in `src/utils/http_retry.py`.
   - Send the web UI's logs to standard output at info level, which Heroku collects (`heroku logs --tail`). Pin the level in code, not by env var. Heroku buffers these logs and a log drain would copy them to another service, so treat everything logged as shared with a third party.
   - Add reading the logs to the runbook in the Deploy and domain step.
3. **Check In:** Confirm with the Product Owner.

- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure. Full suite and mypy pass.

## Step 18: Deploy and domain
- **Goal:** Serve the chat UI at `https://luminarychat.com` on Heroku, running the Mistral reference configuration: same pinned models, same committed index, same caps. Both parts are no-TDD infrastructure operations verified against the live site.
- **Prerequisite:** the Heroku preparation step complete.

### A. Deploy on the Heroku URL (no TDD: infrastructure and operations, verified against the live site)
- Keys live only in Heroku config vars (`heroku config:set`); `.env` is local only and never deployed. Use a separate production key named `luminary-heroku-prod` on console.mistral.ai, with its own spending limit, so either key can be revoked or rotated without breaking the other. Both are stored as `MISTRAL_API_KEY`.
- Use a paid dyno (no sleeping, managed TLS).
- Write a short runbook covering deploy, redeploy, running the full suite (`uv run pytest`) and `scripts/check_models.py` before every deploy (there is no CI, so this is what catches a committed index whose stamp no longer matches the default model), re-embedding after a model change (rebuild index, eval, commit, redeploy), key rotation, and checking spend.
- **Verify:** the `herokuapp.com` URL serves the chat UI with working retrieval and citations in English and French; the deployed index's stamped corpus version and embedding model match the Mistral baseline eval run; no key is committed.
- **Check In:** Confirm with the Product Owner.

### B. Custom domain (no TDD: DNS, verified against the live site)
- Add `luminarychat.com` with `heroku domains:add` and point DNS at the Heroku target.
- Add the domain renewal date to the runbook.
- **Verify:** `https://luminarychat.com` serves the chat UI over TLS.
- **Check In:** Confirm with the Product Owner.

- **README / DEVELOPMENT.md:** a "Deploying to Heroku" section (required config vars, `heroku config:set` commands, how the index ships); add `Procfile` and `indexes/` to the project structure diagrams.

- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure. Full suite and mypy pass.

## Step 19: Multi-author infrastructure
- **Goal:** Prepare the ingestion and eval infrastructure for multiple authors: support multiple works per author and harden the golden dataset generator.
- **Runs on the Mistral reference configuration** (Mistral API, committed index) established in the Mistral cutover step.

### A. Support multiple works per author
- No new work is added in this part, so the corpus and the committed index are unchanged and no redeploy is needed.
- **Why first:** Gouges's Déclaration des droits de la femme et de la citoyenne is short (a preamble, 17 articles, and a postscript), so Gouges will likely need more than one work for adequate grounding. Registering Gouges as a list from the start avoids rewriting her config later. Voltaire's second work is "[Ingestion] Add Traité sur la tolérance to Voltaire's corpus" in `BACKLOG.md`, which builds on this part.
1. **Add tests** (follow the Test Development Workflow)
   - `tests/unit/test_scripts/test_script_scrape_wikisource.py` and `tests/unit/test_scripts/test_script_embed_and_store.py`: a fake author with two works scrapes and embeds both, each into its own `corpus/raw/<document_id>/` folder.
   - `tests/unit/test_scripts/test_script_ingest.py`: `--author`, `--skip-scrape`, and `--skip-embed` behave as before.
   - `tests/unit/configs/test_config_loader.py`: every `INGEST_CONFIGS` value is a non-empty list of `WikisourceCollection`.
   - `tests/integration/test_corpus_pin_integration.py`: re-running ingestion for Voltaire produces the same chunk ids as before.
2. **Implement**
   - Change `INGEST_CONFIGS` in `src/configs/loader_configs.py` from `dict[str, WikisourceCollection]` to `dict[str, list[WikisourceCollection]]`. Update `scrape_author` (`scripts/scrape_wikisource.py`) and `embed_author` (`scripts/embed_and_store.py`) to loop over an author's works, each still saved under `corpus/raw/<document_id>/`. `validate_author` and `resolve_authors` in `src/utils/cli_helpers.py` keep their behavior.
3. **Check In:** Confirm with the Product Owner.

### B. Harden the golden dataset generator
- **Why before adding Gouges:** every previous dataset update needed manual cleanup of the output JSON for exactly these three failures, and adding Gouges generates a new dataset. Source: "Harden Golden Dataset Generator" in `docs/specs/eval-harness-spec_v3.md`.
1. **Add tests** (follow the Test Development Workflow)
   - `tests/unit/eval/golden/test_dataset_generation.py`: `validate_generated_example` rejects duplicate ids, a language mismatch in both directions, and wrong-language keywords in both directions; a valid example passes.
2. **Implement**
   - Add a `validate_generated_example` pre-save check to the generator (`src/eval/golden/dataset_generation.py`, called from `src/eval/golden/scripts/generate_golden_dataset.py`) that rejects duplicate ids, a mismatch between the `language` field and the question text, and `expected_keywords` written in the wrong language.
   - Tighten the generator prompts to match (no TDD for prompt wording; the Verify run below judges it).
3. **Verify:** regenerating from `src/eval/golden/configs/voltaire_examples.json` produces a dataset that passes validation on every entry without manual editing.
4. **Check In:** Confirm with the Product Owner.

- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure. Full suite and mypy pass.

## Step 20: Gouges persona
- **Goal:** Add Gouges as a second philosopher with her own prompt and registry entry. Extract the shared persona prompt first so the generic rules live in one place.

### A. Extract a shared persona prompt and an author prompt contract
- No behaviour change for Voltaire; this is a refactor reviewed on its own before any new author lands.
- **Why:** without this, adding Gouges means copying the generic rules, and every later prompt fix would need to land in each copy. The contract makes a missing author field fail at load time rather than in production.
1. **Add tests** (follow the Test Development Workflow)
   - `tests/unit/prompts/test_voltaire.py`: pin today's assembled Voltaire prompt (all messages, in order) before touching production code. These tests pass now and must still pass after the refactor; they guard behaviour, so they are not expected to go red.
   - New `tests/unit/prompts/test_base.py`: an author prompt missing a required field (personality and voice, opening phrases, exit message) fails validation with an error naming the field; a complete fake author assembles a prompt containing the shared citation and language rules. These go red first.
2. **Implement**
   - Move everything generic out of `src/prompts/voltaire.py` (citation rules, citation placement, verbatim source titles, response language, formatting examples) into a shared base prompt, `src/prompts/base.py`.
   - Define a validated contract for what each author file must supply: personality and voice, opening phrases for responses, and the exit message. `voltaire.py` keeps only what injects Voltaire's personality.
3. **Check In:** Confirm with the Product Owner.

### B. Gouges prompt
- The prompt only, not yet registered as an author, so the integration tests that run for every registered author stay green.
1. **Add tests** (follow the Test Development Workflow)
   - New `tests/unit/prompts/test_gouges.py`: the prompt template has the `{context}`, `{question}`, and `{language}` placeholders and passes the author prompt contract.
2. **Implement**
   - Create `src/prompts/gouges.py` supplying only Gouges's personality through the contract (Gouges's voice, passionate advocacy for women's rights); the shared base prompt supplies mandatory citations and responding in `{language}`; export `build_gouges_prompt() -> ChatPromptTemplate`.
3. **Check In:** Confirm with the Product Owner.

### C. Register and ingest Gouges
- **Why one part:** the golden dataset and corpus integration tests (`tests/integration/eval/test_golden_dataset_integration.py`, `tests/integration/test_corpus_pin_integration.py`) run for every registered author, so registration and ingestion land together to keep the suite green at the boundary.
1. **Add tests** (follow the Test Development Workflow)
   - `tests/unit/configs/test_config_authors.py`: `"gouges"` is registered in `AUTHOR_CONFIGS` with a non-empty exit message.
   - `tests/unit/chains/test_chat_chain.py`: `build_chain(author="gouges")` with a mock LLM selects the Gouges prompt.
   - `tests/unit/configs/test_config_loader.py`: `GOUGES_DECLARATION` fields are valid and `INGEST_CONFIGS["gouges"]` contains it.
   - `tests/unit/schemas/test_eval.py`: remove the skip on `TestGoldenDataset.test_extra_author_in_metadata_raises` (skipped with "Requires multiple authors in AUTHOR_CONFIGS to test properly").
2. **Implement**
   - Register `"gouges": AuthorConfig(prompt_factory=build_gouges_prompt, exit_message=<personalized message>)` in `AUTHOR_CONFIGS` in `src/configs/authors.py`.
   - Add `GOUGES_DECLARATION` (a `WikisourceCollection` instance) to `src/configs/loader_configs.py` and register `INGEST_CONFIGS["gouges"] = [GOUGES_DECLARATION]`. Check Wikisource for further Gouges works in modern spelling; the Product Owner decides whether to add any here.
3. **Ingest and build the dataset (no TDD: running existing, tested tooling on new data)**
   - Ingest Gouges (`scripts/ingest.py --author gouges`), rebuild the committed index, and redeploy per the Heroku runbook. The integration tests named above go green once her files exist.
   - **Gouges golden dataset:** add `src/eval/golden/configs/gouges_examples.json` with 3 to 4 EN/FR question pairs (women's rights, social contracts), then generate `evals/golden/persona_gouges_v1.0_<date>.json` with `generate_golden_dataset.py --config src/eval/golden/configs/gouges_examples.json`. The Voltaire dataset (latest `evals/golden/persona_voltaire_v3.6_2026-06-29.json`) is unchanged, so its baseline stays comparable.
- **README:** Update Technology table if new deps; update CLI flags docs to show `gouges` as valid `--author` value; note that `scripts/ingest.py --author gouges` populates the Gouges corpus.
4. **Check In:** Confirm with the Product Owner.

- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure. Full suite and mypy pass.

## Step 21: Two-philosopher improvement cycle
- **Goal:** Confirms that eval harness and improvement workflow work for multiple philosophers, not just Voltaire. Determine if system design handles diverse philosophical voices equally well.
- **Prerequisites:** Gouges corpus ingested and the Gouges golden dataset generated (see the Gouges persona step).
- **Runs on the Mistral reference configuration** (Mistral API, committed index). Any corpus change, such as a new chunk size, rebuilds the committed index from an empty directory and is redeployed by following the Heroku runbook.

**No TDD for the analysis:** this is an experiment measured by the eval harness. Any fix that changes code behaviour (shared configs such as chunk size or retrieval parameters, new logic) goes test first under the Test Development Workflow. Prompt wording and golden dataset edits are judged by the re-run eval.

- Run evaluations for both philosophers, one dataset each. Each run reports scores per language (English and French) on its own:
  - `uv run python scripts/run_eval.py --golden-path evals/golden/<latest persona_voltaire file>`
  - `uv run python scripts/run_eval.py --golden-path evals/golden/<persona_gouges file>`
- Compare results:
  - Which philosopher has stronger scores overall?
  - Are there philosopher-specific patterns (e.g., Voltaire better at citations, Gouges better at faithfulness)?
  - Do both philosophers struggle with the same metrics, or different ones?
  - Interpret deltas against the roughly plus or minus 0.05 noise floor and the API run-to-run noise measured in the Mistral baseline eval.
- Analyze Gouges-specific issues:
  - Review results against each metric in the eval artifact.
  - Additionally, determine whether Gouges examples require different chunk size or retrieval parameters than Voltaire?
- Implement fixes:
  - May involve editing `src/prompts/gouges.py`, `src/eval/golden/configs/gouges_examples.json` (then regenerating the Gouges dataset), or shared configs
  - Consider whether fixes should be philosopher-specific or apply to both
- Re-run both evaluations to verify improvements, for at most 3 fix-and-rerun rounds. Anything still open after that becomes a story in `BACKLOG.md`.
- **Document findings:** using the existing eval harness and automated eval_report methodology including comparative scores (Voltaire vs Gouges, before/after).
- **Check In:** Confirm with the Product Owner.

- **Update this plan:** Mark this step completed `✅`. Document deviations below.

## Step 22: Philosopher agent and parity
- **Goal:** Build a LangChain philosopher agent that decides when and how to retrieve (follow-up retrieval, self-critique), replacing the fixed RAG chain for salon turns, and verify it matches the fixed RAG chain on the golden datasets. This is the go/no-go gate for the salon: if an agent cannot match the chain, the salon design is revisited before any engine or UI is built.
- **Context:** The user opens a salon with one question. Each chosen philosopher answers it, then responds to what the others said, across a fixed number of rounds. Every turn is grounded in the speaker's own texts and cites them. Purpose is learning, so there is no host, narration, or stage direction, and no verdict. The salon shows in the web UI turn by turn and downloads as a Markdown transcript.
- **Evaluation note:** the golden datasets are not extended for the salon. Agent parity (this step) and salon checks (the salon evaluation step) hold the evaluation plan.

1. **Add tests** (follow the Test Development Workflow)
   - Create `tests/unit/agents/` (with `__init__.py`).
   - New `tests/unit/agents/test_philosopher_agent.py`: mock LLM and retriever tool; the agent retrieves, returns a `ChatResponse`, handles empty retrieval, and is usable as a `Runnable[str, ChatResponse]` that the eval runner can invoke in place of the chain.
   - `tests/unit/eval/test_runner.py`: the runner accepts an agent in place of the chain and records the tool call count per question (response time is already recorded since the operational tooling step).
   - `tests/unit/schemas/test_eval.py`: `ExampleResult` accepts a tool call count; older artifacts still load.
   - `tests/unit/test_scripts/test_script_run_eval.py`: `--agent` runs the golden dataset through the philosopher agent instead of the chain.
   - New `tests/external/test_philosopher_agent_external.py` (`external` marker; needs `MISTRAL_API_KEY` and the committed index): one real agent call uses the retriever tool through Mistral tool calling and returns a `ChatResponse` with at least one citation.
2. **Implement**
   - Create `src/agents/` (with `__init__.py`).
   - `src/agents/philosopher_agent.py`: `build_philosopher_agent(author, llm=None)`, a ReAct-style agent with the author's ChromaDB retriever as its only tool; `max_iterations=5`; uses `VECTOR_DB_PATH`. Exposed as a `Runnable[str, ChatResponse]`.
   - `scripts/run_eval.py --agent`, and the tool call count on `ExampleResult` in `src/schemas/eval.py` and in the eval report template.
3. **Check In:** Confirm with the Product Owner.
4. **Run the parity eval (no TDD: an experiment whose output is an eval report)**
   - Run the current golden datasets (Voltaire and Gouges) with `--agent`. Compare per metric and per language against the latest chain baseline, using the documented noise floor and the API run-to-run noise from the Mistral cutover step.
   - Any drop beyond noise is fixed or written up as an accepted tradeoff, for at most 3 fix-and-rerun rounds. Code fixes go test first.
   - Write a narrative eval report covering parity, speed, and tool calls, with an adopt or reject recommendation. On reject, stop and revisit the salon design with the Product Owner.
5. **Check In:** Confirm with the Product Owner.

- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure. Full suite and mypy pass.

## Step 23: Salon engine, CLI, and UI
- **Goal:** Build the salon engine, CLI, and web UI. The user opens a salon with one question, each philosopher answers across a fixed number of rounds, and the transcript downloads as Markdown.
- **Prerequisite:** the philosopher agent step passed its parity eval.
- **Out of scope:** the user stepping in mid-salon (icebox: "[Chat] Step into a salon between rounds"); dramatization (icebox: "[UX] Dramatized salon").

### A. Salon engine and CLI
1. **Add tests for the salon schemas and engine** (follow the Test Development Workflow)
   - New `tests/unit/schemas/test_salon.py`: `SalonTurn` requires `author` and a 1-based `round` and carries every `ChatResponse` field; `SalonTranscript` holds `question`, `language`, `authors`, and ordered `turns`.
   - `tests/unit/agents/test_philosopher_agent.py`: given earlier turns, the agent responds to them in round 2+ and still cites only its own texts.
   - New `tests/unit/agents/test_salon.py`: mock agents; turn order is round by round in author order; every agent gets the same question; turns are yielded one at a time; rejects fewer than 2 authors and rounds above the cap.
   - `tests/unit/configs/test_config_common.py`: `DEFAULT_SALON_ROUNDS` is 2 and does not exceed `MAX_SALON_ROUNDS`.
2. **Implement the salon schemas and engine**
   - Add `src/schemas/salon.py`, exported from `src/schemas/__init__.py`:
     - `SalonTurn(BaseModel)`: `author`, `round` (1-based), plus every field of `ChatResponse`, so existing eval metrics apply unchanged.
     - `SalonTranscript(BaseModel)`: `question`, `language`, `authors`, `turns: list[SalonTurn]`.
   - Extend the philosopher agent to receive the turns so far. In round 1 it answers the question; in later rounds it responds to specific points made by the others, citing only its own texts.
   - `src/agents/salon.py`:
     - `run_salon(question, authors, language, rounds=DEFAULT_SALON_ROUNDS, llm=None) -> Iterator[SalonTurn]`: yields each turn as it finishes so frontends can show progress.
     - Turns run sequentially (avoids thread-safety issues with shared ChromaDB), in declared author order within each round.
     - `DEFAULT_SALON_ROUNDS = 2`, `MAX_SALON_ROUNDS = 3` in `src/configs/common.py`; requires at least 2 authors. Cap bounds cost: authors x rounds x up to 5 agent steps.
     - No synthesis or adjudication.
3. **Check In:** Confirm with the Product Owner.
4. **Add tests for the transcript and CLI** (follow the Test Development Workflow)
   - New `tests/unit/salon/test_transcript.py` (create `tests/unit/salon/` with `__init__.py`): Markdown contains the question, a speaker and round header per turn, and per-turn sources.
   - New `tests/unit/test_scripts/test_script_salon.py`: mock `run_salon`; flags forwarded, `--authors` defaults to all registered authors, language comes from `detect_language`, headers printed per turn, `--save` writes the file.
5. **Implement the transcript and CLI**
   - `src/salon/transcript.py`: `render_markdown(transcript) -> str` (question, then each turn under the speaker's name and round, with that turn's sources). Pure function, shared by the CLI and UI.
   - `scripts/salon.py` CLI: `--authors` (default: all registered authors in `AUTHOR_CONFIGS`, `src/configs/authors.py`), `--rounds`, `--show-chunks`, `--save PATH` (writes the Markdown transcript). Language is detected from the question with `detect_language` (`src/utils/language.py`).
6. **Verify:** `uv run python scripts/salon.py --authors voltaire gouges` with a question on rights: round 2 turns refer to the other speaker and still cite only the speaker's own texts.
7. **Check In:** Confirm with the Product Owner.

### B. Salon in the web UI
1. **Add tests** (follow the Test Development Workflow)
   - `tests/unit/test_chat_ui.py`: salon mode renders one message per turn labelled with author and round, each with its sources caption; the download button offers the `render_markdown` transcript; fewer than 2 selected authors blocks the salon; a new question starts a new salon; chat mode is unaffected.
   - `tests/unit/test_chat_ui.py`: a salon counts as authors x rounds messages against the per-session message cap from the Heroku preparation step; a salon that would exceed the remaining allowance is refused with a localized message and never calls `run_salon`.
   - The registered-keys check in `tests/unit/i18n/test_messages.py` covers the new salon message keys in every locale.
2. **Implement**
   - `chat_ui.py`: sidebar mode switch, "Chat" (today's behaviour, unchanged) or "Salon".
   - Salon mode: multiselect of authors (at least 2), rounds selector, `st.chat_input` for the opening question.
   - Charge each salon against the per-session message cap before it starts, since one salon question costs many model calls.
   - Stream each `SalonTurn` into its own `st.chat_message`, labelled with the author's name and round, with that turn's sources caption (reuse `format_sources` from `src/utils/formatting.py`).
   - When the salon finishes, show `st.download_button` with the `render_markdown` output, built in memory (no disk writes; suits Heroku's ephemeral filesystem). A new question starts a new salon.
   - Localize new UI strings through `src/i18n`.
3. **Verify:** run the UI, hold a 2-round salon in French and in English, download and open the transcript.
4. **Check In:** Confirm with the Product Owner.

- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure. Full suite and mypy pass.

## Step 24: Salon evaluation
- **Goal:** Show that a salon keeps each philosopher grounded in their own texts. Agent parity was settled in the philosopher agent step.

1. **Add tests for salon eval support** (follow the Test Development Workflow)
   - New `tests/unit/eval/metrics/test_author_isolation.py`: all-own passages score 1.0, mixed authors score the correct fraction, empty retrieval handled; the metric is registered in `METRIC_REGISTRY` (`tests/unit/eval/metrics/test_metric_registry.py`).
   - `tests/unit/eval/test_runner.py`: salon mode applies the full metric set only to the own author's round 1 turn and author-agnostic metrics (citation consistency, language compliance, `author_isolation`) to every other turn; tool calls and wall-clock time are recorded per turn.
   - `tests/unit/schemas/test_eval.py`: the eval artifact accepts per-turn results with tool call counts and timing; older artifacts still load.
   - `tests/unit/test_scripts/test_script_run_eval.py`: `--salon` runs `run_salon` with all registered authors on each golden question.
2. **Implement salon eval support**
   - Add `scripts/run_eval.py --salon`, which runs `run_salon` with all registered authors on each golden question. Round 1 turn from the question's own author is scored with every applicable metric, as in a normal run; all other turns get author-agnostic metrics only.
   - New deterministic metric `author_isolation`: share of a turn's retrieved and cited passages whose chunk metadata belongs to the speaker.
   - Record tool calls and wall-clock time per turn in the eval artifact.
3. **Check In:** Confirm with the Product Owner.
4. **Run the salon checks (no TDD: an experiment whose output is an eval report)**
   - Run `scripts/run_eval.py --salon`. Target `author_isolation` 1.0 on every turn, including later rounds where the agent has read the others' quotes. Fixes are capped at 3 fix-and-rerun rounds; code fixes go test first.
   - **Report:** narrative eval report covering salon checks and cost, using the existing template.
5. **Check In:** Confirm with the Product Owner.

- **README:** salon CLI section (command, flags table, example question), salon row in Example Usage, UI salon mode, `src/agents/` and `src/salon/` in project structure, and the pipeline below in Architecture Overview:
```
SALON PIPELINE
──────────────────────────────────────────────────────────────
question → round 1..N: [philosopher_agent(a) for a in authors]
  (each agent sees prior turns) → SalonTranscript → UI / Markdown
```
- **Update this plan:** After implementing, mark step `✅`, note deviations, update project structure.

---

## Project structure
```
luminary/
├── src/
│   ├── schemas/
│   ├── configs/
│   ├── document_loaders/
│   ├── utils/
│   ├── vectorstores/
│   ├── prompts/
│   ├── chains/
│   ├── agents/
│   ├── salon/
│   ├── i18n/
│   └── eval/
│       └── metrics/
├── scripts/
├── indexes/
│   └── mistral-embed-2312/
├── data/
│   ├── raw/
│   ├── chroma_db/
│   └── eval/
│       └── reports/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── external/
├── locales/
├── docs/
├── Procfile
└── chat_ui.py
```
