"""
Full agent workflow:

  Planner -> Market -> Competition -> Disease -> Innovation -> Pricing ->
  Policy -> Macro -> Right-to-Win -> Opportunity Scoring -> Gemini Strategy
  -> Final Recommendation

Built as a LangGraph StateGraph when the `langgraph` package is installed
(the spec's required framework). If it isn't available in a given
environment, `run_pipeline()` transparently falls back to calling the same
node functions in the same order without LangGraph -- the business logic
and output are identical either way, only the execution engine differs.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from agents import (
    planner_agent, market_agent, competition_agent, disease_agent,
    innovation_agent, pricing_agent, policy_agent, macro_agent,
    right_to_win_agent, opportunity_scoring_agent, gemini_strategy_agent,
)
from agents.state import CopilotState
from utils.scoring_engine import build_opportunity_table

_NODE_ORDER = [
    ("planner", planner_agent.run),
    ("market", market_agent.run),
    ("competition", competition_agent.run),
    ("disease", disease_agent.run),
    ("innovation", innovation_agent.run),
    ("pricing", pricing_agent.run),
    ("policy", policy_agent.run),
    ("macro", macro_agent.run),
    ("right_to_win", right_to_win_agent.run),
    ("opportunity_scoring", opportunity_scoring_agent.run),
    ("gemini_strategy", gemini_strategy_agent.run),
]


def _build_langgraph_app():
    from langgraph.graph import StateGraph, END

    graph = StateGraph(CopilotState)
    for name, fn in _NODE_ORDER:
        graph.add_node(name, fn)

    graph.set_entry_point(_NODE_ORDER[0][0])
    for (name, _), (next_name, _) in zip(_NODE_ORDER, _NODE_ORDER[1:]):
        graph.add_edge(name, next_name)
    graph.add_edge(_NODE_ORDER[-1][0], END)

    return graph.compile()


def run_pipeline(raw_dataset: pd.DataFrame, strategy_name: str,
                  strategy_weights: Dict[str, float],
                  enabled_resource_ids: list | None = None) -> CopilotState:
    """Executes the full 11-node workflow and returns the final state,
    which includes every agent's structured JSON output plus the final
    scored opportunity table.
    """
    opportunity_table = build_opportunity_table(raw_dataset)

    initial_state: CopilotState = {
        "raw_dataset": raw_dataset,
        "opportunity_table": opportunity_table,
        "strategy_name": strategy_name,
        "strategy_weights": strategy_weights,
        "enabled_resource_ids": enabled_resource_ids or [],
        "agent_outputs": {},
        "retrieved_context": {},
    }

    try:
        app = _build_langgraph_app()
        final_state = app.invoke(initial_state)
    except Exception:
        # LangGraph not installed / failed to build -> deterministic fallback
        final_state = initial_state
        for _, fn in _NODE_ORDER:
            final_state = fn(final_state)

    final_state["final_recommendation"] = final_state["agent_outputs"].get("gemini_strategy", {})
    return final_state
