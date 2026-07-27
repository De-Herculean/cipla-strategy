from __future__ import annotations

import plotly.express as px
import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.scoring_engine import build_opportunity_table, apply_strategy_weights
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

st.subheader("Assumptions")
st.caption("Each slider is a multiplier applied to the underlying metric (1.00 = no change).")

c1, c2, c3, c4 = st.columns(4)
with c1:
    disease_growth = st.slider("Disease Growth", 0.5, 1.5, 1.0, 0.05)
    market_growth = st.slider("Market Growth", 0.5, 1.5, 1.0, 0.05)
with c2:
    competition = st.slider("Competition", 0.5, 1.5, 1.0, 0.05)
    patent_expiry = st.slider("Patent Expiry", 0.5, 1.5, 1.0, 0.05)
with c3:
    pricing_pressure = st.slider("Pricing Pressure", 0.5, 1.5, 1.0, 0.05)
    govt_incentives = st.slider("Government Incentives", 0.5, 1.5, 1.0, 0.05)
with c4:
    doctor_adoption = st.slider("Doctor Adoption", 0.5, 1.5, 1.0, 0.05)

assumptions = {
    "Disease Growth": disease_growth,
    "Market Growth": market_growth,
    "Competition": competition,
    "Patent Expiry": patent_expiry,
    "Pricing Pressure": pricing_pressure,
    "Government Incentives": govt_incentives,
    "Doctor Adoption": doctor_adoption,
}

result = run_scenario(opportunity_table, weights, assumptions, baseline_scored)
new_scored = result["scored_table"]

st.divider()
col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Baseline ranking (Top 10)")
    st.dataframe(baseline_scored.head(10)[["Opportunity Space", "Opportunity Score"]], use_container_width=True, hide_index=True)
with col_b:
    st.subheader("Scenario ranking (Top 10)")
    st.dataframe(new_scored.head(10)[["Opportunity Space", "Opportunity Score"]], use_container_width=True, hide_index=True)

st.divider()
st.subheader("Rank changes")
if result["rank_changes"]:
    import pandas as pd
    changes_df = pd.DataFrame(result["rank_changes"])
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
st.info(result["explanation"])

if st.button("💾 Save this scenario as the active analysis"):
    if st.session_state.pipeline_state:
        st.session_state.pipeline_state["scored_table"] = new_scored
        st.session_state.activity_log.add("analysis", "Saved scenario simulation as active analysis result", {"assumptions": assumptions})
        st.success("Scenario saved. The Dashboard and Report Generator will now reflect it.")
    else:
        st.warning("Run the AI Analysis pipeline at least once first so there's a baseline recommendation to update.")
