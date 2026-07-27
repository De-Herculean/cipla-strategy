"""Planner Agent: first node in the LangGraph workflow.

Breaks "identify and prioritize opportunity spaces in the Cardiac market"
into the concrete subtasks each downstream specialist agent should execute.
Deliberately simple and deterministic (no LLM dependency) since planning
the fixed 12-agent pipeline doesn't need creativity -- it needs to always
run the same way so the workflow is reproducible.
"""

from __future__ import annotations

from agents.state import CopilotState


def run(state: CopilotState) -> CopilotState:
    strategy = state.get("strategy_name", "Balanced (Cipla Default)")
    subtasks = [
        "Quantify market size, growth, and prescription volume per opportunity space (Market Agent)",
        "Map competitive intensity, brand rankings, and recent launches per opportunity space (Competition Agent)",
        "Assess disease burden and future prevalence trends relevant to each opportunity space (Disease Agent)",
        "Scan innovation pipeline: clinical trials, patents, and new approvals (Innovation Agent)",
        "Evaluate pricing pressure, patent expiries, and API cost trends (Pricing Agent)",
        "Assess policy tailwinds/headwinds: schemes, reforms, pricing regulation (Policy Agent)",
        "Assess macro demand drivers: pollution, urbanisation, ageing, GDP (Macro Agent)",
        "Score Cipla's Right to Win: portfolio, manufacturing, distribution, brand trust (RTW Agent)",
        f"Combine all signals into a single Opportunity Score using the '{strategy}' weighting (Opportunity Scoring Agent)",
        "Translate the scored table into an executive narrative and recommendations (Gemini Strategy Agent)",
    ]
    state["subtasks"] = subtasks
    state.setdefault("agent_outputs", {})
    state["agent_outputs"]["planner"] = {
        "summary": f"Decomposed the opportunity-prioritization task into {len(subtasks)} subtasks under the '{strategy}' strategy.",
        "subtasks": subtasks,
    }
    return state
