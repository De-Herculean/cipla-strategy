"""Innovation Intelligence Agent.

Scans clinical trial activity, FDA/CDSCO approvals, and patent landscape
signals (from uploaded ClinicalTrials/FDA/CDSCO/patent resources) relevant
to each opportunity space.
"""

from __future__ import annotations

from typing import Any, Dict

from agents.base import run_llm_agent
from agents.state import CopilotState


def _fallback(stats: Dict[str, Any], context_hits) -> Dict[str, Any]:
    if context_hits:
        return {
            "summary": f"Found {len(context_hits)} relevant innovation-pipeline resource(s). Add a Gemini API key in Settings for full narrative synthesis.",
            "key_findings": [h.get("metadata", {}).get("resource_name", "uploaded resource") for h in context_hits],
            "risks": ["No live LLM synthesis available -- findings are raw resource references only."],
            "confidence": 40,
        }
    return {
        "summary": "No clinical-trial, FDA/CDSCO, or patent resources uploaded yet. Upload these in Resource Manager to ground this agent.",
        "key_findings": [],
        "risks": ["This agent is currently running with zero grounded external evidence."],
        "confidence": 25,
    }


def run(state: CopilotState) -> CopilotState:
    output = run_llm_agent(
        agent_name="Innovation Intelligence Agent",
        category="Innovation Intelligence",
        instructions="Assess clinical trial pipeline activity, FDA/CDSCO approvals, and patent landscape relevant to each cardiac opportunity space.",
        dataset_stats={"note": "no direct dataset columns; relies on uploaded resources"},
        query="clinical trials FDA CDSCO approval patent cardiac molecule",
        fallback_builder=_fallback,
    )
    state["agent_outputs"]["innovation"] = output
    return state
