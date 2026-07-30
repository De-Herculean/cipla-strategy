"""
Shared plumbing every intelligence agent (Market, Competition, Disease,
Innovation, Pricing, Policy, Macro...) uses so each agent file stays a thin,
declarative description of WHAT to analyze, not HOW to call Gemini/Chroma.

Pattern per agent:
    1. Retrieve top-k relevant chunks from the KnowledgeStore for this
       agent's category (RAG, never a live web search -- per spec).
    2. Ask Gemini to reason over (retrieved context + relevant dataset
       stats) and return the agent's structured JSON.
    3. If Gemini isn't configured, fall back to a rule-based structured
       summary built directly from the dataset stats, so the pipeline
       never breaks end-to-end.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from utils.llm_client import generate_text, specialist_agents_should_call_llm
from vector_db.store import KnowledgeStore

_store: Optional[KnowledgeStore] = None


def get_store() -> KnowledgeStore:
    global _store
    if _store is None:
        _store = KnowledgeStore()
    return _store


def retrieve_context(agent_category: str, query: str, k: int = 5) -> List[Dict[str, Any]]:
    """RAG retrieval scoped to one intelligence category (e.g. 'Disease Intelligence')."""
    store = get_store()
    try:
        return store.query(query, n_results=k, where={"category": agent_category})
    except Exception:
        return []


def run_llm_agent(agent_name: str, category: str, instructions: str,
                   dataset_stats: Dict[str, Any], query: str,
                   fallback_builder) -> Dict[str, Any]:
    """Generic agent runner: retrieve -> prompt Gemini for structured JSON ->
    parse, or fall back to a rule-based JSON builder if Gemini isn't
    available or returns malformed output.
    """
    context_hits = retrieve_context(category, query)
    context_text = "\n---\n".join(h["text"][:1200] for h in context_hits) if context_hits else "(no uploaded resources found in this category yet)"

    if not specialist_agents_should_call_llm():
        result = fallback_builder(dataset_stats, context_hits)
        result["_source"] = "rule_based_fallback"
        result["_context_used"] = [h.get("metadata", {}) for h in context_hits]
        return result

    prompt = f"""You are the {agent_name} inside Cipla Strategy Copilot, an internal
pharma strategy decision-support tool. {instructions}

Dataset statistics you must ground your analysis in:
{json.dumps(dataset_stats, indent=2, default=str)}

Relevant retrieved context from the internal knowledge base:
{context_text}

Respond with ONLY valid JSON (no markdown fences, no preamble) matching this
shape: {{"summary": str, "key_findings": [str], "risks": [str], "confidence": int}}"""

    raw = generate_text(prompt)
    parsed = _safe_parse_json(raw)
    if parsed is None:
        parsed = fallback_builder(dataset_stats, context_hits)
        parsed["_source"] = "rule_based_fallback_parse_error"
    else:
        parsed["_source"] = "gemini"
    parsed["_context_used"] = [h.get("metadata", {}) for h in context_hits]
    return parsed


def _safe_parse_json(raw: str) -> Optional[Dict[str, Any]]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    try:
        return json.loads(cleaned)
    except Exception:
        return None
