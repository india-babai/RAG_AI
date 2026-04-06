"""
ingestor.py — Document ingestion pipeline.
Handles: PDF, TXT, MD → chunking → local embeddings → ChromaDB
Tracks page numbers for PDF sources.
"""

import os
import pdfplumber
import chromadb
from sentence_transformers import SentenceTransformer

import config

# ── Initialise (loaded once at import) ────────────────────────────────────────
print("[INIT] Loading embedding model (first run downloads ~90MB)...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

os.makedirs(config.CHROMA_DIR, exist_ok=True)
chroma_client = chromadb.PersistentClient(path=config.CHROMA_DIR)
collection = chroma_client.get_or_create_collection("my_papers")
print("[INIT] ChromaDB ready.")


# ── Text Extraction ────────────────────────────────────────────────────────────

def extract_text(filepath: str) -> str:
    """Extract raw text from PDF, TXT, or MD files."""
    lower = filepath.lower()
    try:
        if lower.endswith(".pdf"):
            with pdfplumber.open(filepath) as pdf:
                pages = [p.extract_text() or "" for p in pdf.pages]
            return "\n".join(pages)
        elif lower.endswith((".txt", ".md")):
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
    except Exception as e:
        print(f"[ERROR] Could not read {filepath}: {e}")
    return ""


def extract_pages(filepath: str) -> list[tuple[int, str]]:
    """
    Extract text page-by-page from a PDF. Returns [(page_num, text), ...].
    For TXT/MD files, returns [(1, full_text)].
    """
    lower = filepath.lower()
    try:
        if lower.endswith(".pdf"):
            pages = []
            with pdfplumber.open(filepath) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text() or ""
                    if text.strip():
                        pages.append((i + 1, text))  # 1-based page numbers
            return pages
        elif lower.endswith((".txt", ".md")):
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                return [(1, f.read())]
    except Exception as e:
        print(f"[ERROR] Could not read {filepath}: {e}")
    return []


# ── Chunking ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = config.CHUNK_SIZE) -> list[str]:
    """Split text into overlapping chunks for better retrieval."""
    overlap = size // 5  # 20% overlap between chunks
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def chunk_pages(pages: list[tuple[int, str]], size: int = config.CHUNK_SIZE) -> list[tuple[str, int]]:
    """
    Chunk text page-by-page, preserving which page each chunk came from.
    Returns [(chunk_text, page_num), ...].
    """
    overlap = size // 5
    result = []
    for page_num, text in pages:
        start = 0
        while start < len(text):
            end = start + size
            chunk = text[start:end].strip()
            if chunk:
                result.append((chunk, page_num))
            start += size - overlap
    return result


# ── Ingest / Remove ────────────────────────────────────────────────────────────

def ingest_file(filepath: str):
    """Ingest a single file: extract → chunk → embed → store in ChromaDB."""
    pages = extract_pages(filepath)
    if not pages:
        print(f"[SKIP] No text extracted from {filepath}")
        return

    remove_file(filepath)  # delete old version if re-ingesting

    chunked = chunk_pages(pages)
    if not chunked:
        return

    chunks = [c[0] for c in chunked]
    page_nums = [c[1] for c in chunked]

    embeddings = embedder.encode(chunks).tolist()
    fname = os.path.basename(filepath)
    ids = [f"{fname}::chunk_{i}" for i in range(len(chunks))]
    mtime = str(os.path.getmtime(filepath))

    metadatas = [
        {
            "source": fname,
            "filepath": filepath,
            "page": page_num,
            "mtime": mtime,
        }
        for page_num in page_nums
    ]

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )
    print(f"[INGEST] {fname} → {len(chunks)} chunks indexed (pages tracked)")


def remove_file(filepath: str):
    """Remove all chunks for a file from ChromaDB."""
    fname = os.path.basename(filepath)
    try:
        existing = collection.get(where={"source": fname})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
            print(f"[REMOVE] {fname} → {len(existing['ids'])} chunks deleted")
    except Exception as e:
        print(f"[ERROR] remove_file: {e}")


def _get_indexed_mtime(fname: str) -> str | None:
    """Return the stored mtime for a file, or None if not indexed."""
    try:
        existing = collection.get(where={"source": fname})
        if existing["metadatas"]:
            return existing["metadatas"][0].get("mtime")
    except Exception:
        pass
    return None


def ingest_folder(folder: str):
    """Ingest new or modified files in a folder on startup. Skip unchanged ones."""
    os.makedirs(folder, exist_ok=True)
    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(config.SUPPORTED_EXTENSIONS)
    ]
    if not files:
        print(f"[INFO] No documents found in {folder}")
        return

    skipped = 0
    ingested = 0
    for f in files:
        filepath = os.path.join(folder, f)
        current_mtime = str(os.path.getmtime(filepath))
        indexed_mtime = _get_indexed_mtime(f)

        if indexed_mtime == current_mtime:
            skipped += 1
            continue

        ingest_file(filepath)
        ingested += 1

    print(f"[STARTUP] {ingested} ingested, {skipped} unchanged (skipped).")


# ── Retrieval ──────────────────────────────────────────────────────────────────

def retrieve(query: str, k: int = config.TOP_K) -> tuple[list[str], list[dict]]:
    """
    Retrieve top-k relevant chunks for a query.
    Returns (chunks, metadatas) where each metadata has: source, page, etc.
    """
    try:
        count = collection.count()
        if count == 0:
            return [], []

        query_embedding = embedder.encode([query]).tolist()
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=min(k, count)
        )
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        return docs, metas
    except Exception as e:
        print(f"[ERROR] retrieve: {e}")
        return [], []


def list_indexed_files() -> list[str]:
    """Return unique filenames currently in the vector store."""
    try:
        all_meta = collection.get()["metadatas"]
        return sorted(set(m["source"] for m in all_meta if m))
    except Exception:
        return []


def get_document_count() -> int:
    """Return total number of chunks in the store."""
    try:
        return collection.count()
    except Exception:
        return 0
