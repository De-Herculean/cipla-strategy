"""Competition Intelligence Agent.

Analyzes competitors, market share concentration (HHI), and leading
players per opportunity space, plus any uploaded annual reports / investor
presentations retrieved from the knowledge base.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from agents.base import run_llm_agent
from agents.state import CopilotState


def _fallback(stats: Dict[str, Any], context_hits) -> Dict[str, Any]:
    fragmented = stats.get("most_fragmented", [])
    concentrated = stats.get("most_concentrated", [])
    return {
        "summary": (
            f"Most fragmented (whitespace-friendly) spaces: "
            f"{', '.join(x['Opportunity Space'] for x in fragmented[:3])}. "
            f"Most concentrated (harder to enter): {', '.join(x['Opportunity Space'] for x in concentrated[:3])}."
        ),
        "key_findings": [
            f"{x['Opportunity Space']}: HHI {x['HHI']:.0f}, leader {x['Leading Competitor']} ({x['Leading Competitor Share (%)']:.1f}% share)"
            for x in (fragmented[:3] + concentrated[:3])
        ],
        "risks": ["HHI computed on internal MAT-value shares only; doesn't capture pipeline-stage competitive threats."],
        "confidence": 68,
    }


def run(state: CopilotState) -> CopilotState:
    table: pd.DataFrame = state["opportunity_table"]
    cols = ["Opportunity Space", "HHI", "Leading Competitor", "Leading Competitor Share (%)", "No. of Companies"]
    fragmented = table.nsmallest(5, "HHI")[cols].to_dict("records")
    concentrated = table.nlargest(5, "HHI")[cols].to_dict("records")

    stats = {"most_fragmented": fragmented, "most_concentrated": concentrated}

    output = run_llm_agent(
        agent_name="Competition Intelligence Agent",
        category="Competition Intelligence",
        instructions="Analyze competitive intensity, market share concentration, leading competitors, and recent product launches or annual-report signals per opportunity space.",
        dataset_stats=stats,
        query="competitors market share concentration product launches annual report",
        fallback_builder=_fallback,
    )
    state["agent_outputs"]["competition"] = output
    return state
