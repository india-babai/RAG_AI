"""
llm_client.py — Unified LLM client.
Swap providers by changing LLM_PROVIDER in .env.
Supports: openai | azure | anthropic | ollama
"""

import config

# Client cache — avoids re-creating connections on every call
_clients: dict = {}


def is_llm_available() -> bool:
    """Check if the configured LLM provider has a valid API key."""
    provider = config.LLM_PROVIDER
    if provider == "openai":    return bool(config.OPENAI_API_KEY)
    if provider == "azure":     return bool(config.AZURE_KEY)
    if provider == "anthropic": return bool(config.ANTHROPIC_API_KEY)
    if provider == "ollama":    return True
    return False


def _get_client(provider: str):
    """Return a cached client for the given provider."""
    if provider in _clients:
        return _clients[provider]

    if provider == "openai":
        if not config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set. Check your .env file.")
        from openai import OpenAI
        client = OpenAI(api_key=config.OPENAI_API_KEY)

    elif provider == "azure":
        if not config.AZURE_KEY:
            raise ValueError("AZURE_OPENAI_KEY is not set. Check your .env file.")
        from openai import AzureOpenAI
        client = AzureOpenAI(
            api_key=config.AZURE_KEY,
            azure_endpoint=config.AZURE_ENDPOINT,
            api_version=config.AZURE_API_VER
        )

    elif provider == "anthropic":
        if not config.ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY is not set. Check your .env file.")
        import anthropic
        client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    elif provider == "ollama":
        client = None  # ollama uses module-level function, no client object

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{provider}'. "
            "Choose from: openai, azure, anthropic, ollama"
        )

    _clients[provider] = client
    return client


def get_llm_response(messages: list[dict]) -> str:
    """
    Send a list of messages to the configured LLM and return the reply text.
    messages format: [{"role": "system"|"user"|"assistant", "content": "..."}]
    """
    provider = config.LLM_PROVIDER

    try:
        client = _get_client(provider)

        # ── OpenAI ────────────────────────────────────────────────────────
        if provider == "openai":
            response = client.chat.completions.create(
                model=config.OPENAI_MODEL,
                messages=messages
            )
            return response.choices[0].message.content

        # ── Azure OpenAI ──────────────────────────────────────────────────
        elif provider == "azure":
            response = client.chat.completions.create(
                model=config.AZURE_DEPLOYMENT,
                messages=messages
            )
            return response.choices[0].message.content

        # ── Anthropic Claude ──────────────────────────────────────────────
        elif provider == "anthropic":
            system_msg = ""
            user_messages = []
            for m in messages:
                if m["role"] == "system":
                    system_msg = m["content"]
                else:
                    user_messages.append(m)

            response = client.messages.create(
                model=config.ANTHROPIC_MODEL,
                max_tokens=2048,
                system=system_msg,
                messages=user_messages
            )
            return response.content[0].text

        # ── Ollama (fully offline) ────────────────────────────────────────
        elif provider == "ollama":
            import ollama
            response = ollama.chat(
                model=config.OLLAMA_MODEL,
                messages=messages
            )
            return response["message"]["content"]

    except ValueError:
        raise  # Re-raise config errors as-is
    except Exception as e:
        return f"[LLM Error] {provider} call failed: {e}"
