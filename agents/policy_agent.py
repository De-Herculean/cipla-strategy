"""Policy Intelligence Agent.

Assesses government schemes, healthcare reforms, and pricing regulation
that could act as tailwinds or headwinds for each opportunity space, based
on uploaded government/policy resources.
"""

from __future__ import annotations

from typing import Any, Dict

from agents.base import run_llm_agent
from agents.state import CopilotState


def _fallback(stats: Dict[str, Any], context_hits) -> Dict[str, Any]:
    if context_hits:
        return {
            "summary": f"Found {len(context_hits)} relevant policy resource(s). Add a Gemini API key in Settings for full narrative synthesis.",
            "key_findings": [h.get("metadata", {}).get("resource_name", "uploaded resource") for h in context_hits],
            "risks": ["No live LLM synthesis available -- findings are raw resource references only."],
            "confidence": 40,
        }
    return {
        "summary": "No government/policy resources uploaded yet. Upload NPPA circulars, PLI scheme documents, or Ayushman Bharat updates in Resource Manager to ground this agent.",
        "key_findings": [],
        "risks": ["This agent is currently running with zero grounded external evidence."],
        "confidence": 25,
    }


def run(state: CopilotState) -> CopilotState:
    output = run_llm_agent(
        agent_name="Policy Intelligence Agent",
        category="Policy Intelligence",
        instructions="Assess government schemes, healthcare reforms, and pricing regulation relevant to each cardiac opportunity space.",
        dataset_stats={"note": "no direct dataset columns; relies on uploaded resources"},
        query="government scheme healthcare reform pricing regulation India cardiac",
        fallback_builder=_fallback,
    )
    state["agent_outputs"]["policy"] = output
    return state
