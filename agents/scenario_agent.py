"""Scenario Analysis Agent.

Powers the Scenario Simulator page: takes user-adjusted assumption sliders
(Disease Growth, Competition, Patent Expiry, Pricing Pressure, Government
Incentives, Doctor Adoption, Market Growth), maps them onto the relevant
opportunity-table metric columns, recomputes the Opportunity Score, and
(if Gemini is configured) explains why rankings changed.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from utils.llm_client import generate_text, final_synthesis_should_call_llm
from utils.scoring_engine import apply_strategy_weights

# Maps a user-facing assumption slider to the underlying metric column(s)
# it should scale. Values are multipliers (1.0 = no change).
ASSUMPTION_TO_METRIC = {
    "Disease Growth": "Growth Potential",
    "Market Growth": "Growth Potential",
    "Competition": "Competition",
    "Patent Expiry": "Risk",
    "Pricing Pressure": "Risk",
    "Government Incentives": "Right to Win",
    "Doctor Adoption": "Right to Win",
}


def build_multipliers(assumption_sliders: Dict[str, float]) -> Dict[str, float]:
    """assumption_sliders: {assumption_name: multiplier}, e.g. {'Disease Growth': 1.2}
    Combines multiple assumptions mapping to the same metric column by
    averaging their multipliers.
    """
    from collections import defaultdict

    grouped = defaultdict(list)
    for assumption, mult in assumption_sliders.items():
        col = ASSUMPTION_TO_METRIC.get(assumption)
        if col:
            grouped[col].append(mult)
    return {col: sum(mults) / len(mults) for col, mults in grouped.items()}


def run_scenario(opportunity_table: pd.DataFrame, weights: Dict[str, float],
                  assumption_sliders: Dict[str, float],
                  baseline_scored: pd.DataFrame) -> Dict[str, Any]:
    multipliers = build_multipliers(assumption_sliders)
    new_scored = apply_strategy_weights(opportunity_table, weights, assumption_multipliers=multipliers)

    baseline_rank = {row["Opportunity Space"]: i + 1 for i, row in baseline_scored.reset_index(drop=True).iterrows()}
    new_rank = {row["Opportunity Space"]: i + 1 for i, row in new_scored.reset_index(drop=True).iterrows()}

    rank_changes = []
    for space, new_r in new_rank.items():
        old_r = baseline_rank.get(space, new_r)
        if old_r != new_r:
            rank_changes.append({
                "Opportunity Space": space,
                "old_rank": old_r,
                "new_rank": new_r,
                "movement": old_r - new_r,  # positive = moved up
            })
    rank_changes.sort(key=lambda x: abs(x["movement"]), reverse=True)

    explanation = _explain(rank_changes, assumption_sliders)

    return {
        "scored_table": new_scored,
        "rank_changes": rank_changes[:10],
        "explanation": explanation,
    }


def _explain(rank_changes, assumption_sliders: Dict[str, float]) -> str:
    if not rank_changes:
        return "The adjusted assumptions did not materially change the ranking."

    active = {k: v for k, v in assumption_sliders.items() if abs(v - 1.0) > 0.01}
    movers = ", ".join(f"{c['Opportunity Space']} ({'+' if c['movement']>0 else ''}{c['movement']})" for c in rank_changes[:5])

    if not final_synthesis_should_call_llm():
        assumption_desc = ", ".join(f"{k} x{v:.2f}" for k, v in active.items()) or "no material change"
        return (
            f"With assumptions set to {assumption_desc}, the biggest rank movers were: {movers}. "
            f"(Add a Gemini API key in Settings for a fuller narrative explanation.)"
        )

    prompt = f"""Assumptions adjusted (multiplier vs baseline 1.0): {active}
Biggest rank changes: {movers}
In 3-4 sentences, explain in plain business language why these opportunity
spaces moved in the ranking given the adjusted assumptions."""
    return generate_text(prompt)
