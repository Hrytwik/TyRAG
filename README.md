# TyRAG

TyRAG is a small, fully local Retrieval-Augmented Generation (RAG) project built in Jupyter notebooks with LangChain, Ollama, and Chroma. It uses a mixed PDF corpus of seven documents—six RAG / agentic-RAG / survey / PDF-parsing papers plus one annual report—and turns them into an inspectable, citation-aware QA system with conversational memory and a stronger retrieval variant based on reranking.[file:233][file:237][file:234][file:236]

## What this project does

This project walks through a complete local RAG pipeline in stages: ingest and chunk PDFs, embed and index them into a persisted Chroma collection, inspect retrieval behavior, answer questions with citations, add conversational memory, and then improve retrieval with a cross-encoder reranker.[file:235][file:233][file:237][file:234][file:236]

The design goal is not enterprise scale. It is a compact, laptop-friendly RAG system that stays transparent at every step: chunk IDs are stable, metadata is preserved, retrieval is exposed directly, and notebook outputs are easy to inspect and debug.[file:233][file:237][file:240]

## Stack

- **Framework:** LangChain-based notebook workflow with a shared Python core module.[file:240]
- **Embeddings:** `nomic-embed-text:latest` through Ollama.[file:233][file:240]
- **LLM:** `gemma4:e4b` through Ollama for local answer generation.[file:240]
- **Vector store:** local Chroma persisted at `artifacts/chroma/rag_corpus`.[file:233][file:240]
- **Retriever variants:** similarity search, MMR, and a cross-encoder reranking pass with `BAAI/bge-reranker-base`.[file:237][file:236][file:240]
- **Memory:** in-session conversational memory using LangChain chat history objects.[file:234][file:240]

## Repository structure

| File | Purpose |
|---|---|
| `01_ingest_and_chunk.ipynb` | Loads PDFs, attaches metadata, trims bibliography-heavy tails, chunks pages, and prepares corpus documents.[file:235][file:240] |
| `02_embed_and_index.ipynb` | Rebuilds the corpus, assigns stable `chunk_id`s, creates the chunk inventory, and persists the Chroma index.[file:233] |
| `03_retrieve.ipynb` | Reloads the vector store and inspects retrieval behavior with similarity, filters, and MMR.[file:237] |
| `04_baseline_qa.ipynb` | Builds the first grounded QA layer on top of retrieval.[file:238][file:240] |
| `05_conversational_memory.ipynb` | Adds multi-turn conversational behavior while keeping document-grounded retrieval explicit.[file:234][file:240] |
| `06_advanced_retrieval.ipynb` | Adds a reranking-based retrieval upgrade and compares outputs against the baseline memory notebook.[file:236][file:240] |
| `rag_core.py` | Shared project module containing config, ingestion, indexing, retrieval, prompting, memory helpers, reranking, and answer orchestration.[file:240] |
| `requirements.txt` | Minimal Python dependencies for the project environment.[file:239] |

## Pipeline overview

### 1. Ingestion and chunking

The corpus is read from `data/` and enriched with document-level metadata such as `doc_id`, `title`, `source_type`, `domain`, and `year`, plus a 1-indexed `page_number` on each loaded page.[file:235][file:240]

The pipeline also detects bibliography sections and drops trailing reference-heavy pages before chunking, then applies a simple noise filter to remove citation-dense junk chunks. Chunking uses `RecursiveCharacterTextSplitter` with an 850-character chunk size and 120-character overlap.[file:233][file:240]

### 2. Stable IDs and indexing

Each chunk gets a stable, human-readable ID of the form `doc_id_pXXX_cXXX`, which makes debugging and citations much easier across notebooks.[file:233][file:240]

A chunk inventory CSV is saved at `artifacts/chunk_inventory.csv`, and the cleaned corpus is embedded with `nomic-embed-text:latest` and written into a local Chroma collection named `rag_corpus`.[file:233][file:240]

### 3. Retrieval

The retrieval notebook reloads the persisted store instead of rebuilding it and explores retrieval explicitly through printed chunk metadata and previews.[file:237]

Baseline retrieval uses similarity search, while controlled variations include metadata-filtered search for document subsets and MMR for diversity.[file:237][file:240]

### 4. Baseline QA

The QA layer formats retrieved chunks into a prompt-friendly context block, asks the local Gemma model to answer from that evidence, and instructs it to cite supporting facts using document and page metadata.[file:240][file:238]

The system is designed to fail honestly with “I don't know from these documents” when grounded support is missing.[file:240]

### 5. Conversational memory

The project then adds short-term conversational memory through LangChain message history, allowing follow-up questions like “explain that again” or “what did I just ask?” without collapsing retrieval and generation into a hidden chain.[file:234][file:240]

The memory is used to rewrite follow-up queries into standalone retrieval queries and to provide a compact chat-history block inside the prompt.[file:234][file:240]

### 6. Advanced retrieval

The final upgrade adds a cross-encoder reranking stage using `BAAI/bge-reranker-base`. The system first retrieves a larger candidate set, then reranks those chunks and keeps only the top few passages for generation.[file:236][file:240]

This gives a cleaner final context window than raw similarity search alone and is implemented as an upgrade on top of the same local index and QA pipeline rather than as a separate architecture.[file:236][file:240]

## Metadata and artifacts

A core feature of the project is that metadata is preserved all the way through the pipeline. Important fields include:

- `chunk_id`
- `doc_id`
- `source_file`
- `title`
- `source_type`
- `domain`
- `year`
- `page_number`[file:233][file:240]

Key artifacts created by the notebooks include:

- `artifacts/chunk_inventory.csv` for chunk-level inspection.[file:233][file:240]
- `artifacts/chroma/rag_corpus` for the persisted local vector store.[file:233][file:240]
- `artifacts/chat/` for conversation-related state used by the memory-enabled workflow.[file:240]

## Current configuration

The shared core module currently sets the main runtime defaults to `gemma4:e4b` for generation, `nomic-embed-text:latest` for embeddings, `DEFAULT_K = 15` retrieved chunks before narrowing, `RERANK_TOP_N = 5` after reranking, and `CHAT_HISTORY_TURNS = 4` turns retained in the generation prompt.[file:240]

These defaults reflect a practical local setup: fetch a broader candidate set from Chroma, compress it with reranking, and keep prompts short enough for a laptop-hosted Ollama model.[file:236][file:240]

## How to run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Make sure Ollama is installed locally and that the required models are available. The project depends on a local embedding model and a local chat model through Ollama.[file:239][file:240]

### 2. Pull the models in Ollama

Typical commands will look like:

```bash
ollama pull nomic-embed-text:latest
ollama pull gemma4:e4b
```

If you want to use the advanced retrieval notebook, make sure the reranker dependencies can download `BAAI/bge-reranker-base` as well.[file:236][file:240]

### 3. Add your PDFs

Place the seven source PDFs in the `data/` directory. The notebooks expect files like `pap1.pdf` through `pap7.pdf`, and document-level metadata is mapped by filename in the core pipeline.[file:235][file:240]

### 4. Run the notebooks in order

Run the project in this order:

1. `01_ingest_and_chunk.ipynb`
2. `02_embed_and_index.ipynb`
3. `03_retrieve.ipynb`
4. `04_baseline_qa.ipynb`
5. `05_conversational_memory.ipynb`
6. `06_advanced_retrieval.ipynb`[file:235][file:233][file:237][file:238][file:234][file:236]

`02_embed_and_index.ipynb` is the destructive indexing step; later notebooks reload the persisted Chroma store rather than rebuilding it.[file:233]

## Example capabilities

With the current setup, the system can:

- answer document-grounded questions about RAG concepts using the survey and research papers.[file:234][file:236]
- restrict retrieval to the annual report using metadata filters for finance-specific queries.[file:237]
- handle conversational follow-ups using local session history.[file:234][file:240]
- improve final context quality using a reranking stage before generation.[file:236][file:240]

## Why this project is interesting

This is a good example of a serious self-project because it stays small but still touches the real engineering problems in RAG: noisy PDF extraction, chunk design, metadata hygiene, citation-ready retrieval, prompt grounding, conversational follow-ups, and retrieval quality improvements.[file:233][file:234][file:236][file:240]

Instead of hiding everything behind a single framework call, the project keeps the RAG pipeline visible and debuggable. That makes it useful both as a portfolio project and as a learning project.[file:237][file:240]

## Limitations

This is still a small local system, so it inherits some practical limits:

- The corpus is tiny and domain-mixed.[file:233]
- PDF parsing quality still affects downstream chunk quality, especially on semi-structured pages.[file:235][file:240]
- The local Gemma model is compact, so answer quality depends heavily on retrieval quality and prompt brevity.[file:240]
- The memory system is conversational short-term memory, not a full long-term personalized memory architecture.[file:234][file:240]

## Future ideas

Some natural extensions would be:

- stronger PDF parsing for tables and layouts
- better citation formatting in final answers
- a small local UI on top of `rag_core.py`
- evaluation scripts for retrieval quality and answer grounding
- separate long-term memory storage apart from chat history

## License

Add your preferred license here.
