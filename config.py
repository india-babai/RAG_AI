"""
config.py — Central configuration loader.
Reads .env and exposes typed settings to the rest of the app.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
PAPERS_DIR  = os.getenv("PAPERS_DIR",  "./papers")
CHROMA_DIR  = os.getenv("CHROMA_DIR",  "./chroma_store")
OUTPUT_DIR  = "./output"

# ── RAG Settings ───────────────────────────────────────────────────────────────
CHUNK_SIZE   = int(os.getenv("CHUNK_SIZE",   500))
TOP_K        = int(os.getenv("TOP_K_RESULTS", 5))

# ── LLM Provider ───────────────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o")

# Azure OpenAI
AZURE_KEY        = os.getenv("AZURE_OPENAI_KEY", "")
AZURE_ENDPOINT   = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
AZURE_API_VER    = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")

# Anthropic
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL   = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250514")

# Ollama
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── Supported file types ───────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")
