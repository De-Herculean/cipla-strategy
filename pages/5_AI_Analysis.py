from __future__ import annotations

import plotly.express as px
import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from agents.pipeline import run_pipeline
from utils.llm_client import is_configured, get_provider, get_agent_mode
from utils.scoring_engine import build_competitor_breakdown, generate_rationale

st.set_page_config(page_title="AI Analysis — Cipla Strategy Copilot", page_icon="🤖", layout="wide")
init_session_state()
render_sidebar_status()

st.title("🤖 AI Analysis")
st.caption("Runs the full agent workflow: Planner → Market → Competition → Disease → Innovation → Pricing → Policy → Macro → Right to Win → Opportunity Scoring → Gemini Strategy.")

mode_labels = {"off": "Rule-based only (0 LLM calls)", "final_only": "Final Synthesis Only (1 LLM call)", "full": "Full Agent Synthesis (up to 9 LLM calls)"}
if not is_configured():
    st.info(f"AI Provider ({get_provider().title()}) not configured — agents will run with rule-based fallback narratives. "
            f"Add a key in Strategy Configuration for AI-generated synthesis.")
else:
    st.caption(f"AI Provider: **{get_provider().title()}** · Call budget: **{mode_labels.get(get_agent_mode(), get_agent_mode())}** "
               f"— change either in Strategy Configuration.")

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
raw_df = state["raw_dataset"]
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

# ============================================================ WHY THESE OPPORTUNITIES
st.divider()
st.subheader("🎯 Why These Opportunities — Rationale")
st.caption("Rule-based, always-available explanation grounded in the actual numbers — works with or without an LLM configured.")

top_n = st.slider("Number of opportunities to explain", 3, 5, 5)
for rank, (_, row) in enumerate(scored.head(top_n).iterrows(), start=1):
    with st.container(border=True):
        st.markdown(generate_rationale(row, rank))

# ============================================================ FULL RANKED TABLE
st.divider()
st.subheader("Full Ranked Opportunity Table")
st.caption("Includes both the normalized 0-100 scores used for weighting AND the raw market-size/share/growth figures behind them.")

display_cols = [
    "Opportunity Space", "Opportunity Score", "Confidence Score",
    "Market Size (MAT FEB'26, Rs.)", "2yr CAGR (%)",
    "Cipla Value Share (%)", "Cipla Company Growth (2yr CAGR %)", "Cipla vs Market Growth Gap (pp)",
    "Growth Potential", "Right to Win", "Market Attractiveness", "Competition", "Risk",
    "Leading Competitor", "Leading Competitor Share (%)",
]
st.dataframe(scored[display_cols], use_container_width=True, height=400)

with st.expander("ℹ️ About 'Cipla Company Growth' and why it's shown but not weighted"):
    st.markdown(
        "**Cipla Company Growth** is Cipla's own 2-year sales CAGR *within this specific opportunity space* — "
        "distinct from '2yr CAGR (%)', which is the whole market's growth. The gap between them "
        "(**Cipla vs Market Growth Gap**) tells you whether Cipla is gaining share momentum (positive) or "
        "losing it (negative) in that space, independent of whether the space itself is growing.\n\n"
        "**Why it's a diagnostic column, not a 6th weighted metric:** Right-to-Win already captures Cipla's "
        "*current* share level. Adding company growth as its own weighted metric would double-count the same "
        "underlying signal (a rising company-growth trend and a rising current share are highly correlated) "
        "and risk over-rewarding spaces where Cipla happens to have a low base (making any absolute growth look "
        "dramatic in percentage terms). It's more honest — and more useful — surfaced here as context for the "
        "rationale and trade-off discussion than folded into the score itself."
    )

fig = px.bar(scored.head(10), x="Opportunity Score", y="Opportunity Space", orientation="h", color="Confidence Score")
fig.update_layout(yaxis={"categoryorder": "total ascending"})
st.plotly_chart(fig, use_container_width=True)

# ============================================================ COMPETITOR BREAKDOWN
st.divider()
st.subheader("⚔️ Competitor Breakdown")
st.caption("Per-company Market Share, Company Growth, Brand Strength, and Competitor Threat within each opportunity space.")

space_options = scored["Opportunity Space"].head(10).tolist()
selected_space = st.selectbox("Select an opportunity space", space_options)

if selected_space:
    breakdown = build_competitor_breakdown(raw_df, selected_space)
    if breakdown.empty:
        st.info("No competitor data available for this space.")
    else:
        st.dataframe(breakdown, use_container_width=True, hide_index=True)
        fig2 = px.scatter(
            breakdown, x="Company Growth (2yr CAGR %)", y="Market Share (%)", size="Brand Strength",
            color="Competitor Threat", text="Company", color_continuous_scale="Reds", height=420,
        )
        fig2.update_traces(textposition="top center")
        fig2.update_layout(title=f"Competitive landscape — {selected_space}")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption(
            "**Brand Strength** blends brand-portfolio breadth (no. of distinct brands) with market share. "
            "**Competitor Threat** blends market share (60%) with growth momentum (40%) — a competitor with "
            "both high share and high growth is the biggest threat; high share with flat/declining growth is "
            "a defensible-but-fading incumbent, not an urgent threat."
        )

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
