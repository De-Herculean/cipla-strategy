from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.scoring_engine import build_opportunity_table, apply_strategy_weights
from utils.trend_signals import compute_trend_suggested_scenario
from agents.scenario_agent import run_scenario

st.set_page_config(page_title="Scenario Simulator — Cipla Strategy Copilot", page_icon="🎛️", layout="wide")
init_session_state()
render_sidebar_status()

st.title("🎛️ Scenario Simulator")
st.caption("Adjust assumptions and see Opportunity Scores recalculate immediately.")

if st.session_state.raw_dataset is None:
    st.error("No dataset loaded. Go to Dataset Manager first.")
    st.stop()

weights = st.session_state.strategy_weights_all.get(st.session_state.strategy_name, {})

@st.cache_data(show_spinner="Computing baseline metrics...")
def _cached_table(df):
    return build_opportunity_table(df)

opportunity_table = _cached_table(st.session_state.raw_dataset)
baseline_scored = apply_strategy_weights(opportunity_table, weights)

ASSUMPTIONS = ["Disease Growth", "Market Growth", "Competition", "Patent Expiry",
               "Pricing Pressure", "Government Incentives", "Doctor Adoption"]

# ============================================================ AI-SUGGESTED SCENARIO
st.subheader("🤖 AI-Suggested Scenario (from recent trend signals)")
st.caption(
    "Instead of guessing slider values from scratch, this looks at actual recent trends in your dataset "
    "(recent sales momentum, price movement) and proposes a starting scenario — with the reasoning shown "
    "for every value, including where the data has nothing to say and it's defaulting to neutral."
)

if st.button("Generate AI-Suggested Scenario from Recent Trends"):
    with st.spinner("Analyzing recent trend signals..."):
        result = compute_trend_suggested_scenario(st.session_state.raw_dataset, opportunity_table)
    st.session_state.ai_suggested_scenario = result
    st.session_state.activity_log.add("analysis", "Generated AI-suggested scenario from recent trend signals")

if "ai_suggested_scenario" in st.session_state:
    ai_result = st.session_state.ai_suggested_scenario
    with st.expander("📋 AI-suggested values and reasoning (click to expand)", expanded=True):
        for assumption in ASSUMPTIONS:
            mult = ai_result["multipliers"].get(assumption, 1.0)
            reason = ai_result["rationale"].get(assumption, "")
            st.markdown(f"**{assumption}: ×{mult:.2f}** — {reason}")

st.divider()

# ============================================================ MANUAL ASSUMPTIONS
st.subheader("Your Custom Scenario")
st.caption("Each slider is a multiplier applied to the underlying metric (1.00 = no change). "
           "Use the AI-suggested values above as a starting point, or set your own.")

ai_defaults = st.session_state.get("ai_suggested_scenario", {}).get("multipliers", {})

def _default(name, fallback=1.0):
    return float(ai_defaults.get(name, fallback))

c1, c2, c3, c4 = st.columns(4)
with c1:
    disease_growth = st.slider("Disease Growth", 0.5, 1.5, _default("Disease Growth"), 0.05)
    market_growth = st.slider("Market Growth", 0.5, 1.5, _default("Market Growth"), 0.05)
with c2:
    competition = st.slider("Competition", 0.5, 1.5, _default("Competition"), 0.05)
    patent_expiry = st.slider("Patent Expiry", 0.5, 1.5, _default("Patent Expiry"), 0.05)
with c3:
    pricing_pressure = st.slider("Pricing Pressure", 0.5, 1.5, _default("Pricing Pressure"), 0.05)
    govt_incentives = st.slider("Government Incentives", 0.5, 1.5, _default("Government Incentives"), 0.05)
with c4:
    doctor_adoption = st.slider("Doctor Adoption", 0.5, 1.5, _default("Doctor Adoption"), 0.05)

custom_assumptions = {
    "Disease Growth": disease_growth, "Market Growth": market_growth, "Competition": competition,
    "Patent Expiry": patent_expiry, "Pricing Pressure": pricing_pressure,
    "Government Incentives": govt_incentives, "Doctor Adoption": doctor_adoption,
}

custom_result = run_scenario(opportunity_table, weights, custom_assumptions, baseline_scored)
custom_scored = custom_result["scored_table"]

# ============================================================ COMPARISON
st.divider()
st.subheader("Comparison: Baseline vs. Your Custom Scenario vs. AI-Suggested Scenario")

cols_to_show = ["Opportunity Space", "Opportunity Score"]
comparison_cols = st.columns(3 if "ai_suggested_scenario" in st.session_state else 2)

with comparison_cols[0]:
    st.markdown("**Baseline**")
    st.dataframe(baseline_scored.head(10)[cols_to_show], use_container_width=True, hide_index=True)

with comparison_cols[1]:
    st.markdown("**Your Custom Scenario**")
    st.dataframe(custom_scored.head(10)[cols_to_show], use_container_width=True, hide_index=True)

if "ai_suggested_scenario" in st.session_state:
    ai_multipliers = st.session_state.ai_suggested_scenario["multipliers"]
    ai_result_scored = run_scenario(opportunity_table, weights, ai_multipliers, baseline_scored)
    with comparison_cols[2]:
        st.markdown("**AI-Suggested Scenario**")
        st.dataframe(ai_result_scored["scored_table"].head(10)[cols_to_show], use_container_width=True, hide_index=True)

    # Highlight where custom and AI-suggested scenarios actually disagree
    st.divider()
    st.subheader("Where does your custom scenario diverge from the AI-suggested one?")
    custom_rank = {row["Opportunity Space"]: i + 1 for i, row in custom_scored.reset_index(drop=True).iterrows()}
    ai_rank = {row["Opportunity Space"]: i + 1 for i, row in ai_result_scored["scored_table"].reset_index(drop=True).iterrows()}
    diffs = []
    for space in custom_rank:
        c_r = custom_rank[space]
        a_r = ai_rank.get(space, c_r)
        if abs(c_r - a_r) >= 2:
            diffs.append({"Opportunity Space": space, "Your Custom Rank": c_r, "AI-Suggested Rank": a_r, "Difference": c_r - a_r})
    if diffs:
        st.dataframe(pd.DataFrame(diffs).sort_values("Difference", key=abs, ascending=False), use_container_width=True, hide_index=True)
    else:
        st.caption("No material ranking divergence (all differences < 2 positions) between your custom scenario and the AI-suggested one.")

st.divider()
st.subheader("Rank changes (Your Custom Scenario vs. Baseline)")
if custom_result["rank_changes"]:
    changes_df = pd.DataFrame(custom_result["rank_changes"])
    st.dataframe(changes_df, use_container_width=True, hide_index=True)

    fig = px.bar(changes_df, x="movement", y="Opportunity Space", orientation="h",
                 color="movement", color_continuous_scale="RdYlGn",
                 labels={"movement": "Rank movement (+ = moved up)"})
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=400)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.caption("No rank changes yet — move a slider away from 1.00 to see the effect.")

st.divider()
st.subheader("Why did rankings change?")
st.info(custom_result["explanation"])

if st.button("💾 Save this scenario as the active analysis"):
    if st.session_state.pipeline_state:
        st.session_state.pipeline_state["scored_table"] = custom_scored
        st.session_state.activity_log.add("analysis", "Saved scenario simulation as active analysis result", {"assumptions": custom_assumptions})
        st.success("Scenario saved. The Dashboard and Report Generator will now reflect it.")
    else:
        st.warning("Run the AI Analysis pipeline at least once first so there's a baseline recommendation to update.")
