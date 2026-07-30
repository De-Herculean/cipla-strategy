"""
Unified LLM dispatcher.

Every agent that needs LLM text generation goes through THIS module now,
instead of importing utils.gemini_client directly -- so the provider
(Gemini vs. Groq vs. none/rule-based-only) and the call-budget mode
(how many of the ~9 possible LLM calls per pipeline run actually fire)
are both controlled in one place: Strategy Configuration.

Why this exists: the 11-agent pipeline can make up to 9 separate LLM calls
in a few seconds (Market, Competition, Disease, Innovation, Pricing,
Policy, Macro, Right-to-Win, then Gemini Strategy). Free-tier Gemini
(10-15 requests/minute) and even Groq's more generous free tier (~30/min)
can both get exhausted by that pattern, especially across a couple of
reruns. Two independent levers fix this:
  1. Switch provider to Groq (higher free RPM) via Strategy Configuration.
  2. Switch "AI Agent Mode" to "Final Synthesis Only" -- this collapses
     8 of the 9 calls into rule-based fallbacks (which are quite
     informative on their own, since they're grounded in real dataset
     stats and retrieved Knowledge Base context) and only spends 1 LLM
     call on the final Gemini/Groq Strategy narrative.
"""

from __future__ import annotations

from typing import Optional

from utils.config_manager import load_app_settings

VALID_PROVIDERS = {"gemini", "groq", "none"}
VALID_AGENT_MODES = {"off", "final_only", "full"}


def get_provider() -> str:
    p = load_app_settings().get("llm_provider", "gemini")
    return p if p in VALID_PROVIDERS else "gemini"


def get_agent_mode() -> str:
    m = load_app_settings().get("llm_agent_mode", "final_only")
    return m if m in VALID_AGENT_MODES else "final_only"


def is_configured() -> bool:
    provider = get_provider()
    if provider == "none":
        return False
    if provider == "groq":
        from utils.groq_client import is_configured as groq_configured
        return groq_configured()
    from utils.gemini_client import is_configured as gemini_configured
    return gemini_configured()


def specialist_agents_should_call_llm() -> bool:
    """Whether Market/Competition/Disease/Innovation/Pricing/Policy/Macro/RTW
    agents should spend an LLM call each, vs. all running on rule-based
    fallback and leaving the one LLM call for final synthesis.
    """
    return get_agent_mode() == "full" and is_configured()


def final_synthesis_should_call_llm() -> bool:
    return get_agent_mode() in ("full", "final_only") and is_configured()


def generate_text(prompt: str, system_instruction: Optional[str] = None) -> str:
    provider = get_provider()
    if provider == "groq":
        from utils.groq_client import generate_text as groq_generate
        return groq_generate(prompt, system_instruction=system_instruction)
    from utils.gemini_client import generate_text as gemini_generate
    return gemini_generate(prompt, system_instruction=system_instruction)
