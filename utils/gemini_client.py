"""
Thin wrapper around google-generativeai so the rest of the app never
imports the SDK directly. The API key is NEVER hardcoded -- it's read at
call-time from the environment variable GEMINI_API_KEY or the local
(gitignored) config/secrets.local.json file, both managed through
utils.config_manager.

Every function degrades gracefully: if no key is configured, or the SDK
/ network isn't available, callers get a clearly-flagged fallback result
instead of a crash, so the rest of the platform (scoring, dashboard,
scenario simulator) keeps working with the rule-based engine even with
zero Gemini connectivity.
"""

from __future__ import annotations

import time
from typing import List, Optional

from utils.config_manager import get_gemini_api_key
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_EMBED_MODEL = "text-embedding-004"


def is_configured() -> bool:
    return bool(get_gemini_api_key())


def validate_api_key(api_key: str) -> bool:
    """Makes a minimal live call to confirm the key actually works."""
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(DEFAULT_MODEL)
        resp = model.generate_content("Reply with the single word: OK")
        return bool(resp and resp.text)
    except Exception as e:
        logger.warning(f"Gemini key validation failed: {e}")
        return False


def generate_text(prompt: str, model_name: str = DEFAULT_MODEL, system_instruction: Optional[str] = None,
                   max_retries: int = 3) -> str:
    """Generate text with Gemini. Returns a fallback message (never raises)
    if Gemini isn't configured/reachable, so calling agents can just check
    for the fallback marker if they need to branch.

    Retries with exponential backoff (1s, 2s, 4s) specifically on 429 /
    rate-limit / resource-exhausted errors, since Gemini's free tier is
    RPM-limited (as low as 10-15 requests/minute) and a multi-agent
    pipeline firing several calls in quick succession routinely hits this.
    Does NOT retry on other error types (invalid key, bad prompt, etc.) --
    those won't succeed on retry and would just waste the attempt budget.
    """
    api_key = get_gemini_api_key()
    if not api_key:
        return "[Gemini not configured — showing rule-based summary instead. Add an API key in Settings to enable AI-generated narrative.]"

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name, system_instruction=system_instruction)
    except Exception as e:
        logger.error(f"Gemini setup failed: {e}")
        return f"[Gemini setup failed: {e}. Showing rule-based summary instead.]"

    last_error = None
    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            last_error = e
            err_str = str(e).lower()
            is_rate_limit = any(marker in err_str for marker in ("429", "rate limit", "resource_exhausted", "quota"))
            if is_rate_limit and attempt < max_retries - 1:
                wait_s = 2 ** attempt  # 1s, 2s, 4s
                logger.warning(f"Gemini rate-limited (attempt {attempt + 1}/{max_retries}), backing off {wait_s}s")
                time.sleep(wait_s)
                continue
            break

    logger.error(f"Gemini generation failed after retries: {last_error}")
    if last_error and any(m in str(last_error).lower() for m in ("429", "rate limit", "resource_exhausted", "quota")):
        return ("[Gemini free-tier rate limit hit (too many requests/minute). Showing rule-based summary instead. "
                "See Strategy Configuration → AI Agent Mode to reduce API calls, or switch providers in Settings.]")
    return f"[Gemini call failed: {last_error}. Showing rule-based summary instead.]"


def embed_texts(texts: List[str], model_name: str = DEFAULT_EMBED_MODEL) -> Optional[List[List[float]]]:
    """Returns embeddings for a batch of texts, or None if Gemini isn't
    available (ChromaDB will fall back to its own default embedding, or the
    KnowledgeStore falls back to TF-IDF entirely).
    """
    api_key = get_gemini_api_key()
    if not api_key:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        result = genai.embed_content(model=f"models/{model_name}", content=texts)
        embeddings = result.get("embedding")
        # embed_content returns a single list for single input, list-of-lists for batch
        if embeddings and isinstance(embeddings[0], float):
            return [embeddings]
        return embeddings
    except Exception as e:
        logger.warning(f"Gemini embedding failed, falling back: {e}")
        return None
