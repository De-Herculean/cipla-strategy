"""Disease Intelligence Agent.

Assesses disease burden and future prevalence trends (WHO, IHME, and any
uploaded epidemiology resources) relevant to each cardiac opportunity space.
This agent leans entirely on the Knowledge Intelligence Layer (RAG) since
disease-burden data isn't present in the internal MAT dataset -- exactly
the "external signal" layer the case brief asks for.
"""

from __future__ import annotations

from typing import Any, Dict

from agents.base import run_llm_agent
from agents.state import CopilotState


def _fallback(stats: Dict[str, Any], context_hits) -> Dict[str, Any]:
    if context_hits:
        return {
            "summary": f"Found {len(context_hits)} relevant disease-burden resource(s) in the knowledge base; add a Gemini API key in Settings to generate a full narrative synthesis.",
            "key_findings": [h.get("metadata", {}).get("resource_name", "uploaded resource") for h in context_hits],
            "risks": ["No live LLM synthesis available -- findings are raw resource references only."],
            "confidence": 40,
        }
    return {
        "summary": "No disease-burden resources (WHO/IHME reports) uploaded yet. Upload epidemiology sources in Resource Manager to ground this agent.",
        "key_findings": [
            "India's hypertension and dyslipidemia prevalence is widely reported as rising with urbanisation and dietary shift -- upload a WHO/ICMR source to quantify this for the model.",
        ],
        "risks": ["This agent is currently running with zero grounded external evidence."],
        "confidence": 25,
    }


def run(state: CopilotState) -> CopilotState:
    output = run_llm_agent(
        agent_name="Disease Intelligence Agent",
        category="Disease Intelligence",
        instructions="Assess current disease burden and projected future prevalence (hypertension, dyslipidemia, angina, arrhythmia etc.) relevant to each cardiac opportunity space, using WHO/IHME and any uploaded epidemiology sources.",
        dataset_stats={"note": "no direct dataset columns; relies on uploaded resources"},
        query="cardiovascular disease burden prevalence hypertension dyslipidemia India trend",
        fallback_builder=_fallback,
    )
    state["agent_outputs"]["disease"] = output
    return state
