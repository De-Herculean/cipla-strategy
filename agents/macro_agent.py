"""Macro Intelligence Agent.

Assesses macro demand drivers -- pollution, urbanisation, GDP growth, and
an ageing population -- that shape long-run cardiac demand, based on
uploaded macro/demographic resources.
"""

from __future__ import annotations

from typing import Any, Dict

from agents.base import run_llm_agent
from agents.state import CopilotState


def _fallback(stats: Dict[str, Any], context_hits) -> Dict[str, Any]:
    if context_hits:
        return {
            "summary": f"Found {len(context_hits)} relevant macro resource(s). Add a Gemini API key in Settings for full narrative synthesis.",
            "key_findings": [h.get("metadata", {}).get("resource_name", "uploaded resource") for h in context_hits],
            "risks": ["No live LLM synthesis available -- findings are raw resource references only."],
            "confidence": 40,
        }
    return {
        "summary": "No macro/demographic resources uploaded yet. Upload UN population, World Bank GDP, or CPCB pollution data in Resource Manager to ground this agent.",
        "key_findings": [
            "India's ageing 60+ population and rising urban PM2.5 exposure are commonly cited structural tailwinds for cardiovascular disease incidence -- upload a source to quantify this.",
        ],
        "risks": ["This agent is currently running with zero grounded external evidence."],
        "confidence": 25,
    }


def run(state: CopilotState) -> CopilotState:
    output = run_llm_agent(
        agent_name="Macro Intelligence Agent",
        category="Macro Intelligence",
        instructions="Assess macro demand drivers (pollution, urbanisation, GDP growth, ageing population) relevant to each cardiac opportunity space.",
        dataset_stats={"note": "no direct dataset columns; relies on uploaded resources"},
        query="pollution urbanisation GDP ageing population cardiovascular disease India",
        fallback_builder=_fallback,
    )
    state["agent_outputs"]["macro"] = output
    return state
