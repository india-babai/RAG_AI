"""
app.py — Streamlit UI entry point.
Run with: streamlit run app.py
"""

import os
import streamlit as st

import config
from ingestor import ingest_folder, list_indexed_files, get_document_count
from watcher import start_watcher, get_status
from chat_engine import ask
from llm_client import is_llm_available

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="My NotebookLM",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .source-badge {
        background: #1e3a5f;
        color: #7eb8f7;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        margin-right: 4px;
    }
    .status-bar {
        font-size: 0.8rem;
        color: #888;
        padding: 4px 0;
    }
    [data-testid="stChatMessageContent"] p { margin-bottom: 0.5rem; }
</style>
""", unsafe_allow_html=True)


# ── One-time Startup ───────────────────────────────────────────────────────────
def initialise():
    """Run once per session: ingest existing docs + start watcher."""
    if "initialised" not in st.session_state:
        os.makedirs(config.PAPERS_DIR, exist_ok=True)
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        ingest_folder(config.PAPERS_DIR)   # index everything already in folder
        start_watcher(config.PAPERS_DIR)   # watch for future changes
        st.session_state["initialised"] = True
        st.session_state["history"] = []
        st.session_state["llm_available"] = is_llm_available()


initialise()


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 My NotebookLM")
    st.caption("Drop documents into the papers/ folder. The assistant will use them automatically.")

    st.divider()

    # Watcher status
    st.markdown(f'<div class="status-bar">{get_status()}</div>', unsafe_allow_html=True)

    # Folder path info
    abs_path = os.path.abspath(config.PAPERS_DIR)
    st.code(abs_path, language=None)

    st.divider()

    # Document list
    st.subheader("📄 Indexed Documents")
    files = list_indexed_files()
    count = get_document_count()

    if files:
        for f in files:
            st.markdown(f"• {f}")
        st.caption(f"{len(files)} document(s) · {count} chunks")
    else:
        st.info("No documents yet.\nDrop files into papers/ folder.")

    st.divider()

    # Settings
    st.subheader("⚙️ Settings")

    # Dynamic Top-K slider
    st.slider("Top-K retrieval", min_value=1, max_value=20, value=config.TOP_K, key="top_k")

    # Chunk size (info only — set at ingest time)
    st.caption(f"**Chunk size:** {config.CHUNK_SIZE} chars (set at ingest time)")

    # LLM toggle
    llm_available = st.session_state["llm_available"]
    st.toggle(
        "Use AI Summary",
        value=llm_available,
        disabled=not llm_available,
        key="use_llm",
    )
    if llm_available:
        st.caption(f"**Provider:** `{config.LLM_PROVIDER}`")
    else:
        st.caption("No API key configured. Search-only mode.")

    st.divider()

    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state["history"] = []
        st.rerun()

    # Refresh document list
    if st.button("🔄 Refresh Document List"):
        st.rerun()


# ── Helper: format source label with page number ─────────────────────────────
def _source_label(meta: dict) -> str:
    """Format a source label like 'Document.pdf · Page 23'."""
    name = meta.get("source", "Unknown")
    page = meta.get("page")
    if page:
        return f"{name} · Page {page}"
    return name


# ── Helper: render source badges ──────────────────────────────────────────────
def _render_sources(metadatas: list[dict]):
    if metadatas:
        # Deduplicate source labels, preserve order
        labels = list(dict.fromkeys(_source_label(m) for m in metadatas))
        src_html = " ".join(
            f'<span class="source-badge">📄 {label}</span>'
            for label in labels
        )
        st.markdown(f"**Sources:** {src_html}", unsafe_allow_html=True)


# ── Helper: render search-only results ────────────────────────────────────────
def _render_chunks(chunks: list[str], metadatas: list[dict], expanded: bool = True):
    if not chunks:
        st.write("No relevant chunks found.")
        return
    for i, (chunk, meta) in enumerate(zip(chunks, metadatas)):
        label = f"Result {i + 1} — {_source_label(meta)}"
        with st.expander(label, expanded=expanded):
            st.markdown(chunk)


# ── Main Chat UI ───────────────────────────────────────────────────────────────
st.header("Ask your documents anything")

# Render past turns
for turn in st.session_state["history"]:
    with st.chat_message("user"):
        st.write(turn["user"])
    with st.chat_message("assistant"):
        if turn.get("mode") == "search_only":
            _render_chunks(
                turn.get("chunks", []),
                turn.get("metadatas", []),
                expanded=False,
            )
        else:
            st.write(turn["assistant"])
            _render_sources(turn.get("metadatas", []))

# Chat input
query = st.chat_input("Ask anything about your documents...")

if query:
    top_k = st.session_state.get("top_k", config.TOP_K)
    use_llm = st.session_state.get("use_llm", False)

    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        spinner_msg = "Searching documents and thinking..." if use_llm else "Searching documents..."
        with st.spinner(spinner_msg):
            answer, metadatas, chunks = ask(
                query, st.session_state["history"],
                top_k=top_k, use_llm=use_llm,
            )

        if use_llm and answer:
            st.write(answer)
            _render_sources(metadatas)
        else:
            _render_chunks(chunks, metadatas, expanded=True)

    # Save to history
    st.session_state["history"].append({
        "user": query,
        "assistant": answer,
        "metadatas": metadatas,
        "chunks": chunks,
        "mode": "ai_summary" if (use_llm and answer) else "search_only",
    })
