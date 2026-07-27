"""
Shared state object threaded through every node of the LangGraph workflow.

Every agent reads what it needs from `CopilotState` and writes its own
structured-JSON output into `state["agent_outputs"][<agent_name>]`, so the
final agents (Opportunity Scoring, Gemini Strategy) can look back over the
full trail, and the UI can show exactly which agent produced which insight
(source traceability).
"""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict

import pandas as pd


class CopilotState(TypedDict, total=False):
    raw_dataset: pd.DataFrame
    opportunity_table: pd.DataFrame          # normalized metrics, no weights applied yet
    scored_table: pd.DataFrame                # after strategy weights applied
    strategy_name: str
    strategy_weights: Dict[str, float]
    enabled_resource_ids: List[str]           # resources user has toggled ON for this run
    agent_outputs: Dict[str, Any]             # every agent's structured JSON, keyed by agent name
    retrieved_context: Dict[str, List[Dict[str, Any]]]  # per-agent RAG hits, for traceability
    final_recommendation: Dict[str, Any]
    subtasks: List[str]
