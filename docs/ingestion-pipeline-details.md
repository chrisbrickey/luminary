# Ingestion Pipeline Details
The top-level `README.md` and `DEVELOPMENT.md` contain the most pertinent information for understanding and running the ingestion pipeline.
This file includes supplementary information.


## Pipelines in Detail

```
INGESTION (one-time / on-demand via scripts)
─────────────────────────────────────────────────────────────────────
 *_loader.py             fetches source data, strips formatting, returns LangChain Documents
      │
      ▼
 chunker.py              splits Documents into overlapping chunks and adds metadata
      │
      ▼
 chroma.py               embeds chunks and persists in a vector database


QUERY (real-time via user prompt)
─────────────────────────────────────────────────────────────────────
  raw string             input from user in their natural language on which we detect language code
      │
      ▼
 retriever.py            embeds the prompt, performs similarity search on the vector database and retrieves top-k semantically similar chunks
      │
      ▼
 chat_chain.py           orchestrates retrieval, context formatting with labels, and LLM call including persona prompt and language; returns ChatResponse
      │
      ▼
 ChatResponse            validated and structured response in user's language
 
 
EVALUATION (on-demand quality measurement)
─────────────────────────────────────────────────────────────────────
 GoldenDataset            versioned example cases with expected behaviors (e.g., questions, expected chunks, keywords)
      │
      ▼
 runner.py                invokes chat chain for each example, applies metrics, aggregates scores
      │
      ▼
 metrics/                 deterministic graders such as retrieval_relevance, citation_accuracy, language compliance
      │
      ▼
 EvalRun                  machine-readable artifact with all results, scores, and system snapshot (saved to evals/runs/)
 
 
MULTI-AGENT DEBATE (under development)
─────────────────────────────────────────────────────────────────────

```


## Pinned corpus

The raw pages in `corpus/raw/` are tracked in git and pinned by `corpus/manifest.json`, which lists a sha256 hash for every page.
- The embed phase verifies each document against the manifest and fails on any drift, naming the document and page.
- Scraping never changes the manifest unless you pass `--refresh-manifest` to `scripts/scrape_wikisource.py`. Review the resulting diff and commit it.
- The embed phase stamps the index with the corpus version. The eval refuses an index with a different or missing stamp. Address this by re-embedding the corpus: run `uv run python scripts/embed_and_store.py`.
- Eval artifacts record a `corpus_version` (a 12 character digest of the manifest) so results can be tied to the exact corpus.


## Run ingestion scripts separately

This section contains information on the individual scripts for scraping and embedding that are both used by the single, unified command in the Setup section of top-level `README.md`.

**Script 1 of 2: Scrape** fetches data from designated 3rd party sources, parses the data, formulates LangChain documents, and persists json files

```
uv run python scripts/scrape_wikisource.py

# scrape only documents tagged with author: Voltaire
uv run python scripts/scrape_wikisource.py --author voltaire
```
_Output: corpus/raw/voltaire_lettres_philosophiques-1734/page_01.json, page_02.json, ..._

**Options:**
- `--author` (optional): Author key to scrape. Defaults to all configured authors. Currently available: `voltaire`
- `--output-path` (optional): Base directory for saving scraped documents (default: `corpus/raw`)
- `--manifest-path` (optional): Corpus manifest file (default: `corpus/manifest.json`)
- `--refresh-manifest` (optional): Rebuild the manifest entries of the scraped documents, keeping other documents' entries. Off by default, so scraping never changes the manifest unless asked. Review and commit the diff.
- `--verbose` (optional): Debugging with verbose logging

**Output location:**
Documents are saved to `corpus/raw/<document_id>/` as `page_NN.json` files containing:
- `page_content`: The extracted text content
- `metadata`: Document metadata including `document_id`, `document_title`, `author`, `source` URL, and `page_number`

**Script 2 of 2: Embed and Store** loads JSON files from disk that were persisted in Step 1,
splits each letter into overlapping chunks,
converts each chunk into a vector using Ollama bge-m3 (a multilingual neural network that captures the meaning of text as a list of numbers),
and stores both the vectors and the original text in the vector database (at `data/chroma_db/` in local env).
Once stored, chunks can be retrieved by semantic similarity, the basis for RAG.

```
uv run python scripts/embed_and_store.py

# embed and store only documentes tagged with author: Voltaire
uv run python scripts/embed_and_store.py --author voltaire
```
**Options:**
- `--author` (optional): Author key to process. Defaults to all configured authors. Currently available: `voltaire`
- `--input-path` (optional): Base directory containing scraped documents (default: `corpus/raw`)
- `--manifest-path` (optional): Corpus manifest to verify against (default: `corpus/manifest.json`)
- `--verbose` (optional): Debugging with verbose logging

**Corpus verification:**
Before loading, each document is hashed and compared to `corpus/manifest.json`. Any changed, missing, or extra page stops ingestion with a non-zero exit and names the document and page. A missing manifest also stops ingestion; create it with `--refresh-manifest` on the scrape script. See "Pinned corpus" above.

**Output location:**
Embeddings are stored in the ChromaDB vector database (at `data/chroma_db/` in local env) with collection name `philosophes`.