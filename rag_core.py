"""
rag_core.py — shared RAG pipeline for TyRAG notebooks.

Usage in any notebook:
    import importlib, rag_core
    importlib.reload(rag_core)        # hot-reload after edits (clears session_store)
    from rag_core import *
"""

# ── stdlib ───────────────────────────────────────────────────────────────────
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── third-party ──────────────────────────────────────────────────────────────
import pandas as pd
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

ARTIFACT_DIR          = Path("artifacts")
CHROMA_DIR            = ARTIFACT_DIR / "chroma" / "rag_corpus"
CHUNK_INVENTORY_PATH  = ARTIFACT_DIR / "chunk_inventory.csv"
CHAT_DIR              = ARTIFACT_DIR / "chat"
PDF_DIR               = Path("data")

COLLECTION_NAME       = "rag_corpus"
EMBEDDING_MODEL_NAME  = "nomic-embed-text:latest"
LLM_MODEL_NAME        = "gemma4:e4b"

DEFAULT_K             = 15   # chunks fetched from vectorstore
RERANK_TOP_N          = 5    # chunks kept after BGE reranking
CHAT_HISTORY_TURNS    = 4    # turns kept in generation prompt
DEFAULT_SESSION_ID    = "demo-session"
EMBED_BATCH_SIZE      = 50   # chunks per Chroma batch (avoids Ollama OOM)

CORPUS_METADATA = {
    "pap1.pdf": {"doc_id": "pap1", "title": "RAG Survey (Gao et al.)",   "source_type": "survey_paper",   "domain": "RAG",     "year": 2024},
    "pap2.pdf": {"doc_id": "pap2", "title": "PDF Parsing Impact on RAG", "source_type": "research_paper", "domain": "RAG",     "year": 2024},
    "pap3.pdf": {"doc_id": "pap3", "title": "<fill in>",                  "source_type": "research_paper", "domain": "RAG",     "year": 2024},
    "pap4.pdf": {"doc_id": "pap4", "title": "<fill in>",                  "source_type": "research_paper", "domain": "RAG",     "year": 2024},
    "pap5.pdf": {"doc_id": "pap5", "title": "<fill in>",                  "source_type": "research_paper", "domain": "RAG",     "year": 2024},
    "pap6.pdf": {"doc_id": "pap6", "title": "Annual Report",              "source_type": "annual_report",  "domain": "finance", "year": 2025},
    "pap7.pdf": {"doc_id": "pap7", "title": "<fill in>",                  "source_type": "research_paper", "domain": "RAG",     "year": 2024},
}

# ═══════════════════════════════════════════════════════════════════════════════
# INGESTION & CHUNKING
# ═══════════════════════════════════════════════════════════════════════════════

def get_pdf_paths(pdf_dir: Path = PDF_DIR) -> List[Path]:
    return sorted(pdf_dir.glob("*.pdf"))


_BIB_HEADING = re.compile(r'^\s*(References|Bibliography|REFERENCES|BIBLIOGRAPHY)\s*$', re.MULTILINE)


def _find_bibliography_page(pages: List[Document]) -> int:
    """Return 0-based index of first bibliography page, or len(pages) if not found."""
    for i, page in enumerate(pages):
        if _BIB_HEADING.search(page.page_content):
            return i
    return len(pages)


def load_pdf_pages(pdf_path: Path) -> List[Document]:
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    doc_meta = CORPUS_METADATA.get(pdf_path.name, {})
    for page in pages:
        page.metadata.update(doc_meta)
        page.metadata["page_number"] = page.metadata.pop("page") + 1

    bib_start = _find_bibliography_page(pages)
    if bib_start < len(pages):
        print(f"  {pdf_path.name}: bibliography at page {bib_start + 1}, dropping {len(pages) - bib_start} pages")
        pages = pages[:bib_start]

    return pages


def _noise_score(text: str) -> int:
    citation_refs = len(re.findall(r'\[\d+\]', text))
    urls          = len(re.findall(r'https?://', text))
    arxiv         = len(re.findall(r'arXiv|arxiv', text, re.IGNORECASE))
    et_al         = len(re.findall(r'et al\.', text))
    doi           = len(re.findall(r'\bdoi:', text, re.IGNORECASE))
    year_refs     = len(re.findall(r',\s*20\d\d[\.\,\)\"]', text))
    return citation_refs * 2 + urls * 2 + arxiv + et_al + doi + year_refs


def chunk_pages(
    pages: List[Document],
    chunk_size: int = 850,
    chunk_overlap: int = 120,
    noise_threshold: int = 10,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
    )
    chunks = splitter.split_documents(pages)
    before = len(chunks)
    chunks = [c for c in chunks if c.page_content.strip() and _noise_score(c.page_content) < noise_threshold]
    after = len(chunks)
    if before != after:
        print(f"  noise filter: dropped {before - after} / {before} chunks")
    return chunks


def load_corpus(pdf_dir: Path = PDF_DIR) -> Tuple[List[Document], List[Document]]:
    """Load all PDFs → chunk → assign chunk_ids. Returns (all_pages, all_chunks)."""
    pdf_paths = get_pdf_paths(pdf_dir)
    all_pages, all_chunks = [], []
    for pdf_path in pdf_paths:
        pages = load_pdf_pages(pdf_path)
        chunks = chunk_pages(pages)
        all_pages.extend(pages)
        all_chunks.extend(chunks)

    page_chunk_counters: Dict = defaultdict(int)
    for chunk in all_chunks:
        doc_id      = chunk.metadata["doc_id"]
        page_number = chunk.metadata["page_number"]
        page_chunk_counters[(doc_id, page_number)] += 1
        idx = page_chunk_counters[(doc_id, page_number)]
        chunk.metadata["source_file"] = chunk.metadata.get("source")
        chunk.metadata["chunk_id"]    = f"{doc_id}_p{page_number:03d}_c{idx:03d}"

    return all_pages, all_chunks


def build_chunk_inventory(all_chunks: List[Document]) -> pd.DataFrame:
    rows = [
        {
            "chunk_id":    c.metadata["chunk_id"],
            "doc_id":      c.metadata["doc_id"],
            "page_number": c.metadata["page_number"],
            "source_type": c.metadata.get("source_type"),
            "domain":      c.metadata.get("domain"),
            "year":        c.metadata.get("year"),
            "title":       c.metadata.get("title"),
            "source_file": c.metadata.get("source_file"),
            "char_length": len(c.page_content),
            "preview":     c.page_content[:200].replace("\n", " ").strip(),
        }
        for c in all_chunks
    ]
    return (
        pd.DataFrame(rows)
        .sort_values(["doc_id", "page_number", "chunk_id"])
        .reset_index(drop=True)
    )

# ═══════════════════════════════════════════════════════════════════════════════
# INDEXING  (destructive — wipes and rebuilds Chroma)
# ═══════════════════════════════════════════════════════════════════════════════

def index_corpus(all_chunks: List[Document], chroma_dir: Path = CHROMA_DIR) -> Chroma:
    """Clear the existing Chroma collection and rebuild from all_chunks.

    Uses the module-level vectorstore connection throughout — no second client
    is created, which avoids the SQLite readonly-on-second-writer error.
    Returns the updated vectorstore.
    """
    global vectorstore, baseline_retriever, mmr_retriever

    # Delete all existing documents through the same connection (avoids second-client lock)
    existing_ids = vectorstore._collection.get(include=[])["ids"]
    if existing_ids:
        vectorstore._collection.delete(ids=existing_ids)
        print(f"  cleared {len(existing_ids)} existing documents")

    # Batch-index through the same vectorstore connection
    chunk_ids = [c.metadata["chunk_id"] for c in all_chunks]
    for start in range(0, len(all_chunks), EMBED_BATCH_SIZE):
        batch = all_chunks[start : start + EMBED_BATCH_SIZE]
        ids   = chunk_ids[start : start + EMBED_BATCH_SIZE]
        vectorstore.add_documents(documents=batch, ids=ids)
        print(f"  indexed {min(start + EMBED_BATCH_SIZE, len(all_chunks))} / {len(all_chunks)}")

    print(f"Chroma collection rebuilt: {COLLECTION_NAME}")

    # Refresh retrievers (vectorstore reference unchanged, but contents are new)
    baseline_retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": DEFAULT_K}
    )
    mmr_retriever = vectorstore.as_retriever(
        search_type="mmr", search_kwargs={"k": DEFAULT_K, "fetch_k": 40, "lambda_mult": 0.5}
    )

    return vectorstore

# ═══════════════════════════════════════════════════════════════════════════════
# MODELS  (singletons — initialized once at import)
# ═══════════════════════════════════════════════════════════════════════════════

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)

vectorstore = Chroma(
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings,
    collection_name=COLLECTION_NAME,
)

baseline_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": DEFAULT_K},
)

mmr_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": DEFAULT_K, "fetch_k": 40, "lambda_mult": 0.5},
)

llm = ChatOllama(
    model=LLM_MODEL_NAME,
    temperature=0.2,
    num_predict=50000,
    num_ctx=8192,
    think=False,
)

reranker = CrossEncoder("BAAI/bge-reranker-base")

# ═══════════════════════════════════════════════════════════════════════════════
# RETRIEVAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def preview_text(text: str, max_chars: int = 220) -> str:
    clean = " ".join(text.split())
    return clean[:max_chars] + ("..." if len(clean) > max_chars else "")


def inspect_results(results, query_text: str, search_label: str = "similarity") -> None:
    print("=" * 100)
    print(f"Query: {query_text}")
    print(f"Search: {search_label} | chunks: {len(results)}")
    print("=" * 100)
    for rank, (doc, score) in enumerate(results, start=1):
        meta = doc.metadata
        score_str = f"{score:.6f}" if score == score else "nan"
        print(f"\nRank {rank} | score={score_str}")
        print(f"  chunk_id    : {meta.get('chunk_id')}")
        print(f"  doc_id      : {meta.get('doc_id')}  page={meta.get('page_number')}  source_type={meta.get('source_type')}")
        print(f"  preview     : {preview_text(doc.page_content)}")


def rerank_docs(query: str, docs: List[Document], top_n: int = RERANK_TOP_N) -> List[Document]:
    """BGE cross-encoder: score each (query, chunk) pair together → keep top_n."""
    if not docs:
        return docs
    pairs  = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    for score, doc in ranked[:top_n]:
        doc.metadata["rerank_score"] = float(score)
    return [doc for _, doc in ranked[:top_n]]

# ═══════════════════════════════════════════════════════════════════════════════
# PROMPT & FORMAT
# ═══════════════════════════════════════════════════════════════════════════════

def format_docs_for_prompt(docs: List[Document], max_chars_per_chunk: int = 1000) -> str:
    chunks = []
    for idx, doc in enumerate(docs, start=1):
        meta   = doc.metadata or {}
        header = (
            f"[docid={meta.get('doc_id', 'unknown_doc')}, "
            f"pagenumber={meta.get('page_number', 'NA')}, "
            f"chunkid={meta.get('chunk_id', f'chunk_{idx}')}]"
        )
        text = doc.page_content.strip().replace("\n", " ")
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rstrip() + " ..."
        chunks.append(f"{header}\n{text}")
    return "\n\n".join(chunks)


def build_prompt(question: str, context: str, chat_history_text: str = "") -> str:
    history_block = f"Conversation so far:\n{chat_history_text}\n\n" if chat_history_text.strip() else ""
    return (
        "You are a research assistant.\n"
        "Use the context below as your main evidence to answer the question.\n"
        "Use the conversation history only to resolve follow-up references such as "
        "'that', 'previous answer', or 'only the annual report'.\n"
        "Do not treat the conversation history as a replacement for the retrieved context.\n"
        "When you use a fact, add a citation like [docid, pagenumber].\n"
        "If nothing in the context is relevant, say: I don't know from these documents.\n\n"
        f"{history_block}"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        "Answer in 3-5 short bullet points, each on its own line, with citations."
    )

# ═══════════════════════════════════════════════════════════════════════════════
# SESSION MEMORY
# ═══════════════════════════════════════════════════════════════════════════════

session_store: Dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str = DEFAULT_SESSION_ID) -> InMemoryChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]


def clear_session_history(session_id: str = DEFAULT_SESSION_ID) -> None:
    session_store[session_id] = InMemoryChatMessageHistory()


def show_session_history(session_id: str = DEFAULT_SESSION_ID) -> None:
    history = get_session_history(session_id)
    print(f"Session: {session_id}")
    print(f"Message count: {len(history.messages)}")
    print("-" * 80)
    for idx, msg in enumerate(history.messages, start=1):
        role    = "user" if isinstance(msg, HumanMessage) else "assistant"
        content = (msg.content or "").strip()
        preview = content[:300] + " ..." if len(content) > 300 else content
        print(f"{idx:02d}. {role}")
        print(preview)
        print("-" * 80)


def format_chat_history_for_prompt(
    session_id: str = DEFAULT_SESSION_ID,
    max_turns: int = CHAT_HISTORY_TURNS,
    max_assistant_chars: int = 150,
) -> str:
    history  = get_session_history(session_id)
    messages = history.messages
    if not messages:
        return ""
    recent    = messages[-(max_turns * 2):]
    formatted = []
    for msg in recent:
        if isinstance(msg, HumanMessage):
            role, content = "User", (msg.content or "").strip()
        elif isinstance(msg, AIMessage):
            role    = "Assistant"
            content = (msg.content or "").strip()
            if len(content) > max_assistant_chars:
                content = content[:max_assistant_chars].rstrip() + " ..."
        else:
            role, content = msg.__class__.__name__, (msg.content or "").strip()
        if content:
            formatted.append(f"{role}: {content}")
    return "\n".join(formatted)

# ═══════════════════════════════════════════════════════════════════════════════
# QA PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def rewrite_query_if_needed(question: str, session_id: str = DEFAULT_SESSION_ID) -> str:
    """Rewrite follow-up questions into standalone queries using prior user questions."""
    history = get_session_history(session_id)
    prior_questions = [
        f"User: {m.content.strip()}"
        for m in history.messages[-(CHAT_HISTORY_TURNS * 2):]
        if isinstance(m, HumanMessage) and m.content.strip()
    ]
    if not prior_questions:
        return question
    rewrite_prompt = (
        "Given the user's prior questions below and a follow-up, rewrite the "
        "follow-up as a standalone question that fully captures the user's intent "
        "without relying on the prior context. Output only the rewritten question, "
        "nothing else.\n\n"
        f"Prior questions:\n{chr(10).join(prior_questions)}\n\n"
        f"Follow-up: {question}\n\n"
        "Standalone question:"
    )
    response  = llm.invoke([HumanMessage(content=rewrite_prompt)])
    rewritten = (response.content or "").strip()
    return rewritten if rewritten else question


def answer_question(
    question: str,
    session_id: str = DEFAULT_SESSION_ID,
    use_mmr: bool = False,
    metadata_filter: Optional[Dict] = None,
    use_reranker: bool = True,
) -> Tuple[str, List[Document], str]:
    """
    Full RAG pipeline: rewrite → retrieve (DEFAULT_K) → optional rerank (RERANK_TOP_N)
    → generate → store turn in session history.

    Args:
        use_reranker: True = advanced (BGE reranker). False = baseline (no reranking).

    Returns:
        (answer_text, docs, context_string)
    """
    retriever         = mmr_retriever if use_mmr else baseline_retriever
    chat_history_text = format_chat_history_for_prompt(session_id=session_id)
    retrieval_query   = rewrite_query_if_needed(question, session_id=session_id)

    if metadata_filter:
        if use_mmr:
            docs = vectorstore.max_marginal_relevance_search(
                query=retrieval_query, k=DEFAULT_K, fetch_k=40, lambda_mult=0.5, filter=metadata_filter,
            )
        else:
            docs = vectorstore.similarity_search(query=retrieval_query, k=DEFAULT_K, filter=metadata_filter)
    else:
        docs = retriever.invoke(retrieval_query)

    if use_reranker:
        docs = rerank_docs(retrieval_query, docs)

    context  = format_docs_for_prompt(docs)
    prompt   = build_prompt(question=retrieval_query, context=context, chat_history_text=chat_history_text)
    response = llm.invoke([HumanMessage(content=prompt)])

    answer_text = (
        (response.content or "").strip()
        if isinstance(response, AIMessage)
        else (getattr(response, "content", "") or str(response)).strip()
    )
    if not answer_text:
        answer_text = "I don't know from these documents."

    history = get_session_history(session_id)
    history.add_message(HumanMessage(content=question))
    history.add_message(AIMessage(content=answer_text))

    return answer_text, docs, context


print(f"rag_core loaded | model={LLM_MODEL_NAME} | k={DEFAULT_K} | rerank_top_n={RERANK_TOP_N}")
