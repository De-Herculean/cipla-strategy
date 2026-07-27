"""Opportunity Scoring Agent.

Combines all previous agent outputs by applying the selected strategy's
weights to the normalized opportunity table, producing the final
Opportunity Score, Confidence Score, and trade-off notes per space.
This is a deterministic math step (utils.scoring_engine), not an LLM call
-- reproducibility matters more here than narrative flourish.
"""

from __future__ import annotations

from utils.scoring_engine import apply_strategy_weights
from agents.state import CopilotState


def run(state: CopilotState) -> CopilotState:
    weights = state["strategy_weights"]
    scored = apply_strategy_weights(state["opportunity_table"], weights)
    state["scored_table"] = scored

    top5 = scored.head(5)
    trade_offs = []
    for _, row in top5.iterrows():
        notes = []
        if row["Market Attractiveness"] > 70 and row["Growth Potential"] < 40:
            notes.append("large but maturing market (size vs. growth trade-off)")
        if row["Growth Potential"] > 70 and row["Competition"] < 40:
            notes.append("fast-growing but crowded (growth vs. competition trade-off)")
        if row["Market Attractiveness"] > 70 and row["Right to Win"] < 40:
            notes.append("attractive but currently underpenetrated by Cipla (attractiveness vs. right-to-win trade-off)")
        trade_offs.append({"Opportunity Space": row["Opportunity Space"], "trade_offs": notes or ["balanced profile across metrics"]})

    state["agent_outputs"]["opportunity_scoring"] = {
        "summary": f"Ranked {len(scored)} opportunity spaces under the active strategy weighting.",
        "top_5": top5[["Opportunity Space", "Opportunity Score", "Confidence Score"]].to_dict("records"),
        "trade_offs": trade_offs,
        "_source": "deterministic_weighted_sum",
    }
    return state
