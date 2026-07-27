"""Market Intelligence Agent.

Analyzes market size, prescription volume, growth and brand rankings per
opportunity space, directly off the Cardiac dataset (this agent is
data-grounded first, RAG/Gemini second -- the dataset IS the primary
market-intelligence source per the case brief).
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from agents.base import run_llm_agent
from agents.state import CopilotState


def _fallback(stats: Dict[str, Any], context_hits) -> Dict[str, Any]:
    top = stats.get("top_by_size", [])
    fastest = stats.get("top_by_growth", [])
    top_names = ", ".join(t["Opportunity Space"] for t in top[:3])
    fastest_names = ", ".join(t["Opportunity Space"] for t in fastest[:3])
    size_col = "Market Size (MAT FEB'26, Rs.)"
    findings = []
    for t in top[:5]:
        size_val = t.get(size_col, 0)
        findings.append(f"{t['Opportunity Space']}: MAT FEB'26 Rs.{size_val:,.0f}, CAGR {t['2yr CAGR (%)']:.1f}%")

    return {
        "summary": f"Largest opportunity spaces by MAT value: {top_names}. Fastest-growing by 2yr CAGR: {fastest_names}.",
        "key_findings": findings,
        "risks": ["Market sizing based on internal MAT data only; validate against IQVIA/external market reports for cross-check."],
        "confidence": 70,
    }


def run(state: CopilotState) -> CopilotState:
    table: pd.DataFrame = state["opportunity_table"]
    top_by_size = table.nlargest(5, "Market Size (MAT FEB'26, Rs.)")[
        ["Opportunity Space", "Market Size (MAT FEB'26, Rs.)", "2yr CAGR (%)"]
    ].to_dict("records")
    top_by_growth = table.nlargest(5, "2yr CAGR (%)")[
        ["Opportunity Space", "2yr CAGR (%)", "Market Size (MAT FEB'26, Rs.)"]
    ].to_dict("records")

    stats = {"top_by_size": top_by_size, "top_by_growth": top_by_growth}

    output = run_llm_agent(
        agent_name="Market Intelligence Agent",
        category="Market Intelligence",
        instructions="Analyze market size, prescription volume, growth trajectory, and brand rankings across Cardiac opportunity spaces.",
        dataset_stats=stats,
        query="cardiac market size growth prescription volume brand rankings",
        fallback_builder=_fallback,
    )
    state["agent_outputs"]["market"] = output
    return state
