"""Pricing Intelligence Agent.

Analyzes pricing pressure using the dataset's PR (Price to Retailer) trend
columns, plus NPPA / patent-expiry / API-cost signals retrieved from any
uploaded resources.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from agents.base import run_llm_agent
from agents.state import CopilotState


def _fallback(stats: Dict[str, Any], context_hits) -> Dict[str, Any]:
    rising = stats.get("rising_price", [])
    falling = stats.get("falling_price", [])
    return {
        "summary": (
            f"Price-to-retailer rising fastest in: {', '.join(x['Opportunity Space'] for x in rising[:3])}. "
            f"Falling / under price pressure: {', '.join(x['Opportunity Space'] for x in falling[:3])}."
        ),
        "key_findings": [
            f"{x['Opportunity Space']}: PR change {x['PR Change (%)']:.1f}% (Dec'25 -> Feb'26)"
            for x in (rising[:3] + falling[:3])
        ],
        "risks": ["3-month PR window is a short-term proxy; validate against NPPA ceiling-price notifications and patent-expiry calendars."],
        "confidence": 55,
    }


def run(state: CopilotState) -> CopilotState:
    df: pd.DataFrame = state["raw_dataset"]
    group_col = "CARDIAC SUB SEGMENTS"
    g = df[df[group_col].notna() & (df[group_col] != "-")].groupby(group_col)
    pr_dec = g["PR_DEC'25"].mean()
    pr_feb = g["PR_FEB'26"].mean()
    pr_change = ((pr_feb - pr_dec) / pr_dec * 100).fillna(0)

    pr_table = pd.DataFrame({
        "Opportunity Space": pr_change.index,
        "PR Change (%)": pr_change.values.round(2),
    })
    rising = pr_table.nlargest(5, "PR Change (%)").to_dict("records")
    falling = pr_table.nsmallest(5, "PR Change (%)").to_dict("records")

    stats = {"rising_price": rising, "falling_price": falling}

    output = run_llm_agent(
        agent_name="Pricing Intelligence Agent",
        category="Pricing Intelligence",
        instructions="Analyze pricing pressure, patent-expiry driven price erosion, and API cost trends per cardiac opportunity space.",
        dataset_stats=stats,
        query="NPPA price control patent expiry API cost pricing pressure cardiac",
        fallback_builder=_fallback,
    )
    state["agent_outputs"]["pricing"] = output
    return state
