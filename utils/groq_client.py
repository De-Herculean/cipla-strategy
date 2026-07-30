"""
Groq API client.

Groq is a genuinely free-to-use LLM inference provider (no credit card,
no billing) offering open-weight models (Llama 3.1/3.3, GPT-OSS, Qwen3) at
very high inference speed. Its free tier currently allows roughly 30
requests/minute vs. Gemini Flash's free-tier 10-15 RPM — meaningfully more
headroom for a pipeline that fires several LLM calls in quick succession.

Trade-off to be upfront about: Groq's free tier token-per-minute budget
(~6,000 TPM on most models) is *tighter* than Gemini's, so very long
prompts (e.g. a lot of retrieved RAG context) can hit that ceiling even
before the request-count limit. Keeping retrieved-context chunks short
(already the case in agents/base.py) helps stay under this.

Same key-source precedence and graceful-degradation pattern as
utils/gemini_client.py: st.secrets -> env var -> local secrets file ->
not configured (agents fall back to rule-based output either way).
"""

from __future__ import annotations

import time
from typing import Optional

import requests

from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "llama-3.1-8b-instant"  # highest free-tier RPD (14,400/day), fast, good enough for structured JSON tasks
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


def get_groq_api_key() -> str:
    """Same precedence pattern as utils.config_manager.get_gemini_api_key():
    st.secrets (Cloud) > env var > local secrets file.
    """
    try:
        import streamlit as st

        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

    import os

    env_key = os.environ.get("GROQ_API_KEY", "")
    if env_key:
        return env_key

    from utils.config_manager import load_secrets
    return load_secrets().get("groq_api_key", "")


def is_configured() -> bool:
    return bool(get_groq_api_key())


def validate_api_key(api_key: str) -> bool:
    try:
        resp = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": DEFAULT_MODEL, "messages": [{"role": "user", "content": "Reply with the single word: OK"}], "max_tokens": 5},
            timeout=15,
        )
        return resp.status_code == 200
    except Exception as e:
        logger.warning(f"Groq key validation failed: {e}")
        return False


def generate_text(prompt: str, model_name: str = DEFAULT_MODEL, system_instruction: Optional[str] = None,
                   max_retries: int = 3) -> str:
    api_key = get_groq_api_key()
    if not api_key:
        return "[Groq not configured — showing rule-based summary instead. Add a Groq API key in Strategy Configuration.]"

    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    last_error = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                GROQ_API_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model_name, "messages": messages, "temperature": 0.4},
                timeout=30,
            )
            if resp.status_code == 429:
                if attempt < max_retries - 1:
                    wait_s = 2 ** attempt
                    logger.warning(f"Groq rate-limited (attempt {attempt + 1}/{max_retries}), backing off {wait_s}s")
                    time.sleep(wait_s)
                    continue
                return ("[Groq free-tier rate limit hit. Showing rule-based summary instead. "
                        "Free tier is ~30 requests/min — see Strategy Configuration → AI Agent Mode to reduce calls.]")
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            last_error = e
            break

    logger.error(f"Groq generation failed: {last_error}")
    return f"[Groq call failed: {last_error}. Showing rule-based summary instead.]"
