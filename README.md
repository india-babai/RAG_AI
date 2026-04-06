# 📚 My NotebookLM

A private, self-hosted document Q&A assistant.  
Drop documents into a folder — the assistant reads, indexes, and chats with them automatically.  
Built for restricted corporate environments with **zero mandatory data leakage**.

---

## What it does

- **Auto-ingests** PDFs, TXT, and MD files from a watched folder
- **No manual upload** needed — just drop files into `papers/`
- **Live updates** — add/remove/replace documents while the app is running
- **Multi-turn chat** — remembers conversation context
- **Source citations** — every answer shows which document it came from
- **Pluggable LLM** — switch between OpenAI, Azure OpenAI, Claude, or Ollama (offline)

---

## Folder Structure

```
my_notebook_lm/
├── app.py              ← Streamlit UI (main entry point)
├── cli.py              ← Terminal chat (no browser needed)
├── chat_engine.py      ← RAG + LLM orchestration
├── ingestor.py         ← PDF parsing, chunking, ChromaDB
├── watcher.py          ← Live folder monitoring
├── llm_client.py       ← Unified LLM client (all providers)
├── config.py           ← Settings loader
├── requirements.txt    ← Python dependencies
├── .env.example        ← Copy this to .env and fill in your keys
├── papers/             ← DROP YOUR DOCUMENTS HERE
└── chroma_store/       ← Auto-created: local vector database
```

---

## Quick Start

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

> **First run** will download the embedding model (~90MB). After that it runs fully offline.

### Step 2 — Configure your LLM

```bash
cp .env.example .env
```

Open `.env` and set your provider. Examples:

**OpenAI:**
```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

**Azure OpenAI (recommended for banks):**
```
LLM_PROVIDER=azure
AZURE_OPENAI_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-org.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-4o
```

**Fully offline with Ollama:**
```
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3
```
_(Install Ollama from https://ollama.com, then run `ollama pull llama3`)_

### Step 3 — Add documents

Drop any `.pdf`, `.txt`, or `.md` files into the `papers/` folder.

### Step 4 — Run the app

**Browser UI (recommended):**
```bash
streamlit run app.py
```

**Terminal only:**
```bash
python cli.py
```

---

## How it works

```
papers/ folder
     │
     ▼
[Watchdog]  ← detects new/changed/deleted files in background
     │
     ▼
[pdfplumber]  ← extracts text from PDFs
     │
     ▼
[Chunker]  ← splits text into 500-char overlapping chunks
     │
     ▼
[sentence-transformers]  ← embeds chunks LOCALLY (no API call)
     │
     ▼
[ChromaDB]  ← stores vectors in ./chroma_store/ on disk
     │
     ▼
User asks question
     │
     ▼
[Embed query]  →  [ChromaDB similarity search]  →  Top-5 chunks
     │
     ▼
[LLM API call]  ← only this requires outbound internet
     │
     ▼
Answer + Source citations
```

---

## What needs internet vs what's offline

| Component | Needs internet? |
|---|---|
| PDF parsing | ❌ Fully local |
| Text embedding (`all-MiniLM-L6-v2`) | ❌ After first download |
| ChromaDB vector store | ❌ Fully local (just a folder) |
| Streamlit UI | ❌ Runs on localhost |
| LLM answer generation | ✅ One API call per question |
| **Ollama mode (fully offline)** | ❌ Everything local |

---

## Switching LLM providers

Just change `LLM_PROVIDER` in your `.env` — no code changes needed:

| Value | Description |
|---|---|
| `openai` | OpenAI GPT-4o |
| `azure` | Azure OpenAI (stays inside your org's network) |
| `anthropic` | Anthropic Claude |
| `ollama` | Local LLM via Ollama (completely offline) |

---

## For restricted / corporate environments

1. **Embeddings are local** — no document content leaves your machine during indexing
2. **Only the LLM call sends data** — use `azure` or `ollama` to keep everything inside your intranet
3. **ChromaDB is a local folder** — no external database, no SaaS account
4. **Streamlit runs on localhost** — not exposed to the internet unless you choose to deploy it

**Ideal setup for large banks:**
```
LLM_PROVIDER=azure   ← stays on your org's internal Azure tenant
```

---

## Supported file types

| Format | Notes |
|---|---|
| `.pdf` | Text-based PDFs (not scanned images) |
| `.txt` | Plain text files |
| `.md` | Markdown files |

---

## Troubleshooting

**"No documents indexed yet"**
→ Make sure files are in the `papers/` folder and have a supported extension.

**Embedding model slow on first run**
→ It downloads `all-MiniLM-L6-v2` (~90MB) once. Subsequent runs are instant.

**LLM API errors**
→ Check your `.env` keys and that your network allows outbound HTTPS to the API endpoint.

**Ollama not responding**
→ Make sure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull llama3`).

---

## Requirements

- Python 3.10+
- 500MB disk space (embedding model + ChromaDB)
- Network access to your chosen LLM API (or Ollama installed locally)
