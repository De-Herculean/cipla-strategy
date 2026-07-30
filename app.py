"""
Cipla Strategy Copilot — main entry point.

Run with: streamlit run app.py

This file bootstraps shared session state (utils/session.py, reused by
every page since Streamlit doesn't guarantee app.py re-runs when a page is
opened directly) and renders the landing page. Every other page lives in
pages/ and is picked up automatically by Streamlit's multipage navigation.
"""

from __future__ import annotations

import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.llm_client import is_configured, get_provider

st.set_page_config(
    page_title="Cipla Strategy Copilot",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
render_sidebar_status()

st.title("Cipla Strategy Copilot")
st.subheader("AI Decision Intelligence Platform — Cardiac Opportunity Prioritization")

st.markdown(
    """
Welcome. This platform helps the strategy team identify and prioritize
**Cardiac market opportunity spaces** where Cipla has a strong and
sustainable right to win, over a 3–5 year horizon — combining the internal
MAT dataset with external intelligence you build in the **Resource Manager**.

**Suggested workflow:**
1. **Dataset Manager** — confirm the Cardiac dataset is loaded and looks right.
2. **Resource Manager** — upload external resources (WHO reports, annual reports, clinical trial data, policy documents...).
3. **Strategy Configuration** — pick Growth / Balanced / Defensive / Custom weighting and (optionally) add your Gemini API key.
4. **AI Analysis** — run the full 11-agent pipeline and review the structured recommendation.
5. **Scenario Simulator** — stress-test the ranking against different assumptions.
6. **Report Generator** — export a polished Word / PowerPoint / PDF report.
    """
)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Dataset rows", f"{len(st.session_state.raw_dataset):,}" if st.session_state.raw_dataset is not None else "—")
with col2:
    st.metric("Strategy mode", st.session_state.strategy_name)
with col3:
    st.metric("AI Provider", f"{get_provider().title()} — {'Connected' if is_configured() else 'Not configured'}")
with col4:
    st.metric("Activity log entries", len(st.session_state.activity_log.all()))

st.divider()
st.markdown("### Recent activity")
recent = st.session_state.activity_log.recent(8)
if not recent:
    st.caption("No activity yet — actions across every page will appear here.")
else:
    for e in recent:
        st.markdown(f"`{e['timestamp']}` **{e['event_type']}** — {e['message']}")
