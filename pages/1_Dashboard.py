from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.llm_client import is_configured, get_provider
from utils.scoring_engine import build_opportunity_table

st.set_page_config(page_title="Dashboard — Cipla Strategy Copilot", page_icon="📊", layout="wide")
init_session_state()
render_sidebar_status()

st.title("📊 Dashboard")

if st.session_state.raw_dataset is None:
    st.error("No dataset loaded. Go to Dataset Manager to load the Cardiac dataset.")
    st.stop()

# ------------------------------------------------------------------ status row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Strategy mode", st.session_state.strategy_name)
c2.metric("AI Provider", f"{get_provider().title()} — {'Connected' if is_configured() else 'Not configured'}")
c3.metric("Knowledge base", "Initialized")
c4.metric("Dataset rows", f"{len(st.session_state.raw_dataset):,}")
last_run = "Not yet run" if not st.session_state.pipeline_state else "Available"
c5.metric("Latest AI recommendation", last_run)

st.divider()

# ------------------------------------------------------------- opportunity table
@st.cache_data(show_spinner="Computing opportunity metrics...")
def _cached_table(df):
    return build_opportunity_table(df)

table = _cached_table(st.session_state.raw_dataset)

weights = st.session_state.strategy_weights_all.get(st.session_state.strategy_name, {})
from utils.scoring_engine import apply_strategy_weights
scored = apply_strategy_weights(table, weights)

st.subheader("Top Opportunities")
top5 = scored.head(5)
cols = st.columns(5)
for i, (_, row) in enumerate(top5.iterrows()):
    with cols[i]:
        st.metric(row["Opportunity Space"], f"{row['Opportunity Score']:.0f}/100", f"CAGR {row['2yr CAGR (%)']:.1f}%")

st.divider()

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Opportunity Score — Top 10")
    fig = px.bar(scored.head(10), x="Opportunity Score", y="Opportunity Space", orientation="h",
                 color="Opportunity Score", color_continuous_scale="Blues")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
    st.plotly_chart(fig, use_container_width=True)

with col_b:
    st.subheader("Market Share of Opportunity Spaces")
    pie_df = table.nlargest(8, "Market Size (MAT FEB'26, Rs.)")
    fig2 = px.pie(pie_df, names="Opportunity Space", values="Market Size (MAT FEB'26, Rs.)", hole=0.4)
    fig2.update_layout(height=420)
    st.plotly_chart(fig2, use_container_width=True)

col_c, col_d = st.columns(2)

with col_c:
    st.subheader("Radar — Top 5 Opportunity Profiles")
    metrics = ["Growth Potential", "Right to Win", "Market Attractiveness", "Competition", "Risk"]
    radar_fig = go.Figure()
    for _, row in top5.iterrows():
        radar_fig.add_trace(go.Scatterpolar(
            r=[row[m] for m in metrics] + [row[metrics[0]]],
            theta=metrics + [metrics[0]],
            fill="toself",
            name=row["Opportunity Space"],
        ))
    radar_fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), height=450)
    st.plotly_chart(radar_fig, use_container_width=True)

with col_d:
    st.subheader("Competitive Intensity vs. Market Growth")
    fig3 = px.scatter(
        table, x="2yr CAGR (%)", y="HHI", size="Market Size (MAT FEB'26, Rs.)",
        color="Cipla Value Share (%)", hover_name="Opportunity Space",
        color_continuous_scale="RdYlGn", height=450,
    )
    fig3.update_layout(xaxis_title="2yr CAGR (%) — Growth", yaxis_title="HHI — Competitive Concentration")
    st.plotly_chart(fig3, use_container_width=True)

st.divider()
st.subheader("Latest AI Recommendation")
if st.session_state.pipeline_state:
    narrative = st.session_state.pipeline_state["agent_outputs"].get("gemini_strategy", {})
    st.info(narrative.get("executive_summary", "No summary available."))
else:
    st.caption("Run the full pipeline from the AI Analysis page to populate this section.")
