"""Gemini Strategy Agent.

Receives ONLY the structured JSON produced by every prior agent (never
raw documents, never live web access -- per spec) and turns it into an
executive summary, top-opportunity narrative, strategic implications,
investment recommendations, and risk analysis.

Falls back to a clean rule-based narrative built directly from the scored
table if Gemini isn't configured, so the AI Analysis page always renders
something useful.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from agents.state import CopilotState
from utils.llm_client import generate_text, final_synthesis_should_call_llm


def _rule_based_narrative(state: CopilotState) -> Dict[str, Any]:
    scored = state["scored_table"]
    top5 = scored.head(5)
    strategy = state.get("strategy_name", "Balanced (Cipla Default)")

    size_col = "Market Size (MAT FEB'26, Rs.)"
    bullets = []
    for _, row in top5.iterrows():
        market_size = row[size_col]
        bullets.append(
            f"{row['Opportunity Space']} (Score {row['Opportunity Score']:.0f}/100): "
            f"Rs.{market_size:,.0f} market, {row['2yr CAGR (%)']:.1f}% 2yr CAGR, "
            f"Cipla share {row['Cipla Value Share (%)']:.1f}%."
        )

    double_down = top5[(top5["Right to Win"] > 55) & (top5["Opportunity Score"] > 55)]["Opportunity Space"].tolist()
    build_capability = top5[(top5["Right to Win"] <= 55) & (top5["Market Attractiveness"] > 55)]["Opportunity Space"].tolist()

    return {
        "executive_summary": (
            f"Under the '{strategy}' strategy, the top opportunity spaces in the Cardiac portfolio are "
            f"{', '.join(top5['Opportunity Space'].head(3).tolist())}. Prioritization balances market size, "
            f"growth, competitive intensity, Cipla's right to win, and risk per the configured weights."
        ),
        "top_opportunities": bullets,
        "strategic_implications": [
            f"Double down (strong RTW + high score): {', '.join(double_down) if double_down else 'none clearly qualify yet'}.",
            f"Build capability (attractive, but RTW needs work): {', '.join(build_capability) if build_capability else 'none clearly qualify yet'}.",
        ],
        "investment_recommendations": [
            "Prioritize the top 2-3 ranked spaces for near-term investment; monitor the next tier for a 12-18 month re-entry decision.",
        ],
        "risk_analysis": [
            "Scores rely on internal MAT data plus whatever external resources have been uploaded to the Knowledge Base -- upload disease, pricing, and policy sources to sharpen confidence.",
        ],
        "_source": "rule_based_fallback",
    }


def run(state: CopilotState) -> CopilotState:
    if not final_synthesis_should_call_llm():
        result = _rule_based_narrative(state)
        state["agent_outputs"]["gemini_strategy"] = result
        return state

    structured_input = {
        "strategy": state.get("strategy_name"),
        "planner": state["agent_outputs"].get("planner"),
        "market": state["agent_outputs"].get("market"),
        "competition": state["agent_outputs"].get("competition"),
        "disease": state["agent_outputs"].get("disease"),
        "innovation": state["agent_outputs"].get("innovation"),
        "pricing": state["agent_outputs"].get("pricing"),
        "policy": state["agent_outputs"].get("policy"),
        "macro": state["agent_outputs"].get("macro"),
        "right_to_win": state["agent_outputs"].get("right_to_win"),
        "opportunity_scoring": state["agent_outputs"].get("opportunity_scoring"),
    }

    prompt = f"""You are the Gemini Strategy Agent inside Cipla Strategy Copilot.
You receive ONLY the structured JSON below (never raw documents) from prior
specialist agents analyzing the Cardiac market. Produce a strategy
narrative for a pharma strategy team.

STRUCTURED INPUT:
{json.dumps(structured_input, indent=2, default=str)}

Respond with ONLY valid JSON (no markdown fences) matching:
{{
  "executive_summary": str,
  "top_opportunities": [str],
  "strategic_implications": [str],
  "investment_recommendations": [str],
  "risk_analysis": [str]
}}"""

    raw = generate_text(prompt)
    try:
        cleaned = raw.strip().strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        result = json.loads(cleaned)
        result["_source"] = "gemini"
    except Exception:
        result = _rule_based_narrative(state)
        result["_source"] = "rule_based_fallback_parse_error"

    state["agent_outputs"]["gemini_strategy"] = result
    return state
