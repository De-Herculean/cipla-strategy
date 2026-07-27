"""Right to Win Agent.

Evaluates Cipla's existing portfolio presence, manufacturing/distribution
reuse, and brand trust per opportunity space. The quantitative "Right to
Win" score itself is already computed in the opportunity table (see
utils/scoring_engine.py); this agent's job is to explain *why*, using that
number plus any uploaded portfolio/manufacturing resources.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from agents.base import run_llm_agent
from agents.state import CopilotState


def _fallback(stats: Dict[str, Any], context_hits) -> Dict[str, Any]:
    strong = stats.get("strong_rtw", [])
    weak = stats.get("weak_rtw", [])
    return {
        "summary": (
            f"Cipla's strongest existing right-to-win: {', '.join(x['Opportunity Space'] for x in strong[:3])}. "
            f"Weakest / greenfield spaces: {', '.join(x['Opportunity Space'] for x in weak[:3])}."
        ),
        "key_findings": [
            f"{x['Opportunity Space']}: Cipla value share {x['Cipla Value Share (%)']:.1f}%, RTW score {x['Right to Win']:.0f}"
            for x in (strong[:3] + weak[:3])
        ],
        "risks": ["Right-to-Win here is footprint-based (share + portfolio adjacency); doesn't yet capture salesforce specialization or KOL relationships -- upload commercial-capability resources to refine."],
        "confidence": 65,
    }


def run(state: CopilotState) -> CopilotState:
    table: pd.DataFrame = state["opportunity_table"]
    cols = ["Opportunity Space", "Right to Win", "Cipla Value Share (%)", "Cipla Present in Parent Segment"]
    strong = table.nlargest(5, "Right to Win")[cols].to_dict("records")
    weak = table.nsmallest(5, "Right to Win")[cols].to_dict("records")

    stats = {"strong_rtw": strong, "weak_rtw": weak}

    output = run_llm_agent(
        agent_name="Right to Win Agent",
        category="Competition Intelligence",
        instructions="Evaluate Cipla's existing portfolio strength, manufacturing scale, distribution reach, and brand trust as a Right-to-Win signal per opportunity space.",
        dataset_stats=stats,
        query="Cipla portfolio manufacturing distribution brand trust cardiac",
        fallback_builder=_fallback,
    )
    state["agent_outputs"]["right_to_win"] = output
    return state
