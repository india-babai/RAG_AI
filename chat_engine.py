"""
chat_engine.py — RAG-powered chat logic.
Retrieves relevant chunks and builds the LLM prompt.
Supports multi-turn conversation history.
LLM is optional — works as pure semantic search when disabled.
"""

import config
from ingestor import retrieve, get_document_count
from llm_client import get_llm_response


SYSTEM_PROMPT = """You are a research assistant with access to a private document library.

Your job:
- Answer questions ONLY using the context provided below.
- Always cite which document(s) your answer comes from.
- If the answer is not in the context, say clearly: "I couldn't find this in the available documents."
- Be concise, accurate, and professional.
- Do not hallucinate or make up information.
"""


def ask(
    query: str,
    history: list[dict],
    top_k: int = config.TOP_K,
    use_llm: bool = True,
) -> tuple[str, list[dict], list[str]]:
    """
    Ask a question against the indexed documents.

    Args:
        query:   The user's question.
        history: List of past turns.
        top_k:   Number of chunks to retrieve (dynamic, from UI slider).
        use_llm: If False, skip LLM and return raw chunks only.

    Returns:
        (answer_text, metadatas, retrieved_chunks)
        metadatas: list of dicts with keys: source, page, filepath, mtime
    """
    # Check if any documents are indexed
    if get_document_count() == 0:
        return (
            "No documents are indexed yet. "
            "Please drop PDF, TXT, or MD files into the **papers/** folder.",
            [],
            []
        )

    # Retrieve relevant chunks + metadata
    chunks, metadatas = retrieve(query, k=top_k)
    if not chunks:
        return (
            "I couldn't find relevant information in the documents for your question.",
            [],
            []
        )

    # Search-only mode — return chunks directly, no LLM call
    if not use_llm:
        return "", metadatas, chunks

    # Build context block
    context = "\n\n---\n\n".join(chunks)

    # Build message history for multi-turn support
    messages = [
        {
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\n\nCONTEXT FROM DOCUMENTS:\n{context}"
        }
    ]

    # Inject past conversation turns
    for turn in history[-6:]:  # Keep last 6 turns to avoid token overload
        messages.append({"role": "user",      "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})

    # Add current question
    messages.append({"role": "user", "content": query})

    # Get LLM response
    answer = get_llm_response(messages)

    return answer, metadatas, chunks
