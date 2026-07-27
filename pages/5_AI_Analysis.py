from __future__ import annotations

import plotly.express as px
import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from agents.pipeline import run_pipeline
from utils.gemini_client import is_configured

st.set_page_config(page_title="AI Analysis — Cipla Strategy Copilot", page_icon="🤖", layout="wide")
init_session_state()
render_sidebar_status()

st.title("🤖 AI Analysis")
st.caption("Runs the full agent workflow: Planner → Market → Competition → Disease → Innovation → Pricing → Policy → Macro → Right to Win → Opportunity Scoring → Gemini Strategy.")

if not is_configured():
    st.info("Gemini API key not configured — agents will run with rule-based fallback narratives. Add a key in Strategy Configuration for full AI-generated synthesis.")

if st.session_state.raw_dataset is None:
    st.error("No dataset loaded. Go to Dataset Manager first.")
    st.stop()

enabled_ids = [r["id"] for r in st.session_state.resource_registry["resources"] if r.get("enabled", True)]

if st.button("▶️ Run Full Analysis", type="primary"):
    weights = st.session_state.strategy_weights_all.get(st.session_state.strategy_name, {})
    with st.spinner("Running 11-agent pipeline..."):
        state = run_pipeline(
            st.session_state.raw_dataset,
            st.session_state.strategy_name,
            weights,
            enabled_resource_ids=enabled_ids,
        )
    st.session_state.pipeline_state = state
    st.session_state.activity_log.add(
        "analysis", f"Ran full AI analysis under '{st.session_state.strategy_name}' strategy",
        {"n_resources_enabled": len(enabled_ids)},
    )
    st.success("Analysis complete.")

state = st.session_state.pipeline_state
if not state:
    st.stop()

scored = state["scored_table"]
outputs = state["agent_outputs"]
strategy_out = outputs.get("gemini_strategy", {})

st.divider()
st.subheader("Executive Summary")
st.info(strategy_out.get("executive_summary", ""))

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Top Opportunities**")
    for line in strategy_out.get("top_opportunities", []):
        st.markdown(f"- {line}")
with col2:
    st.markdown("**Strategic Implications**")
    for line in strategy_out.get("strategic_implications", []):
        st.markdown(f"- {line}")

st.markdown("**Investment Recommendations**")
for line in strategy_out.get("investment_recommendations", []):
    st.markdown(f"- {line}")

st.markdown("**Risk Analysis**")
for line in strategy_out.get("risk_analysis", []):
    st.markdown(f"- {line}")

st.divider()
st.subheader("Full Ranked Opportunity Table")
st.dataframe(
    scored[["Opportunity Space", "Opportunity Score", "Confidence Score", "Growth Potential",
            "Right to Win", "Market Attractiveness", "Competition", "Risk",
            "Cipla Value Share (%)", "Leading Competitor"]],
    use_container_width=True, height=400,
)

fig = px.bar(scored.head(10), x="Opportunity Score", y="Opportunity Space", orientation="h", color="Confidence Score")
fig.update_layout(yaxis={"categoryorder": "total ascending"})
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Agent-by-Agent Trail (source traceability)")
agent_labels = {
    "planner": "🧭 Planner", "market": "📈 Market Intelligence", "competition": "⚔️ Competition Intelligence",
    "disease": "🦠 Disease Intelligence", "innovation": "🧪 Innovation Intelligence", "pricing": "💰 Pricing Intelligence",
    "policy": "📜 Policy Intelligence", "macro": "🌍 Macro Intelligence", "right_to_win": "🏆 Right to Win",
    "opportunity_scoring": "🎯 Opportunity Scoring", "gemini_strategy": "🧠 Gemini Strategy",
}
for key, label in agent_labels.items():
    out = outputs.get(key)
    if not out:
        continue
    with st.expander(label):
        st.json(out)
