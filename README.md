# Luminary

A multilingual RAG chat application where Enlightenment writers (e.g., Voltaire, Olympe de Gouges) engage in debate 
grounded exclusively in their historical texts with sources cited. Available in both a web UI and an interactive CLI.

![Luminary web UI](docs/images/web-ui-compressed.jpg)

## Key Features

- **Evaluation harness:** Bespoke, automated evaluation harness to drive response quality and prevent regressions.
- **Grounded citations:** All responses include source references with page numbers injected into the text. Additionally, a footer summarizes sources retrieved in a human-readable list.
- **Local-first execution:** Optimized to run entirely locally with Ollama. By default: No external API calls. No data sharing. No usage costs.
- **Multilingual chat:** Automatically detects the user's language, localizes UI content, and directs LLM to respond in the same language.
- **Semantic search over historical corpus:** Uses vector similarity to find relevant passages across all texts, not just keyword matching.
- **Transparent retrieval:** Optional debug mode shows exact text chunks and similarity scores used for each response.

### Example Questions
Ask Voltaire anything grounded in their writings. Here are some questions to get you started:

| English | Français |
| --- | --- |
| In your view, what is the nature of tolerance, and why is it essential for human society? | Selon vous, quelle est la nature de la tolérance, et pourquoi est‑elle essentielle à la vie en société ? |
| How do you reconcile the pursuit of personal happiness with the moral duty to others? | Comment conciliez‑vous la recherche du bonheur personnel avec le devoir moral que nous avons envers autrui ? |
| What is the proper role of the philosopher in challenging injustice? | Quel est, selon vous, le rôle propre du philosophe lorsqu'il s'agit de dénoncer et de combattre l'injustice ? |

### Interfaces
Luminary provides two interfaces for interacting with enlightenment personas. They both launch interactive chat sessions where you can ask questions and receive grounded responses from the selected writer.

- **Web UI**: Browser-based chat interface with message history, sidebar controls, and source citations
- **CLI**: Command-line interactive chat (including injected sources cited) with optional debug output and chunk inspection

## Architecture

### Technology

| Dependency          | Purpose                                |
|---------------------|----------------------------------------|
| python 3.13         | language runtime                       |
| uv                  | package manager                        |
| pydantic            | data validation and schema definitions |
| langchain           | LLM orchestration framework            |
| langdetect          | automatic language detection           |
| chromaDB            | vector store for document embeddings   |
| streamlit           | web UI framework                       |
| pytest + pytest-cov | test runner and coverage               |
| mypy                | static type checking                   |
| autoflake           | unused import detection                |

### Pipelines

Luminary is organized into four pipelines. Three are complete. Multi-agent debate pipeline is under development.

```
I. INGESTION PIPELINE
──────────────────────────────────────────────────────────────
fetch raw data → persist JSON documents → generate overlapping chunks → embed vectors in vector DB

II. QUERY PIPELINE
──────────────────────────────────────────────────────────────
user question → retrieve relevant chunks from vector DB → format context → prompt LLM with agent personas → respond to user

III. EVALUATION PIPELINE
──────────────────────────────────────────────────────────────
load golden dataset -> invoke chat chain → apply all metrics → aggregate scores → persist eval run artifact
```

_See [docs/ingestion-pipeline-details.md](docs/ingestion-pipeline-details.md) for greater detail._

### Project Structure

```
luminary/
├── chat_ui.py               # web ui for chat
├── pyproject.toml           # project metadata, dependencies, and configuration
├── uv.lock                  # locked dependency versions
│
├── corpus/                  (tracked)
│   ├── manifest.json        # sha256 of every raw page; source of the corpus version
│   └── raw/
│       └── <document_id>/   # scraped documents saved as JSON
│
├── data/                    (derived, gitignored)
│   └── chroma_db/           # ChromaDB vector database
│
├── docs/                    # specs and narrative reports that document improvements per eval run
│ 
├── evals/                   (gitignored)
│   ├── golden/              # versioned golden datasets for the evaluation harness
│   └── runs/                # timestamped JSON artifacts from eval runs
│
├── locales/                 # standard user-facing messages that should adapt to detected language
│
├── src/
│   ├── chains/              # RAG chain orchestration with retrieval + LLM
│   ├── configs/             # configurations shared across modules
│   ├── document_loaders/    # fetch and parse data, returning standardised LangChain Documents
│   ├── eval/                # evaluation harness: metrics, runner, and quality measurement
│   ├── i18n/                # localization keys and message loading
│   ├── prompts/             # author-specific persona prompts (e.g., Voltaire, Gouges)
│   ├── schemas/             # shared Pydantic data models to validate data structures
│   ├── utils/               # shared utility functions
│   └── vectorstores/        # ingestion-time storage and query-time retrieval operations
│
├── scripts/                 # CLI entrypoints for ingestion, chat, eval, etc.
│
└── tests/*
```
_*Tests that make http or grpc calls to confirm API contracts are tagged with 'external' annotation._

## Development
See [DEVELOPMENT.md](DEVELOPMENT.md) for details and guidance, including local setup.
