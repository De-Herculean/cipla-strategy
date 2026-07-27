from __future__ import annotations

import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.report_builder import build_docx_report, build_pptx_report, build_pdf_report

st.set_page_config(page_title="Report Generator — Cipla Strategy Copilot", page_icon="📄", layout="wide")
init_session_state()
render_sidebar_status()

st.title("📄 Report Generator")
st.caption("Generate a professional report from the latest AI Analysis run.")

state = st.session_state.pipeline_state
if not state:
    st.warning("No analysis available yet. Run the pipeline from the AI Analysis page first.")
    st.stop()

st.subheader("Report contents preview")
strategy_out = state["agent_outputs"].get("gemini_strategy", {})
st.markdown(f"**Strategy mode:** {state.get('strategy_name')}")
st.markdown("**Executive summary:**")
st.info(strategy_out.get("executive_summary", ""))

st.markdown("Report will include: Executive Summary · Methodology · Opportunity Rankings · Trade-offs · Recommendations · Risk Analysis · Appendix · References.")

st.divider()
st.subheader("Choose format(s) to export")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("📝 Generate Word Report", use_container_width=True):
        with st.spinner("Building .docx..."):
            path = build_docx_report(state)
        st.session_state.activity_log.add("report", f"Generated Word report: {path.name}")
        with open(path, "rb") as f:
            st.download_button("⬇️ Download Word Report", f, file_name=path.name,
                                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")

with col2:
    if st.button("📊 Generate PowerPoint Deck", use_container_width=True):
        with st.spinner("Building .pptx..."):
            path = build_pptx_report(state)
        st.session_state.activity_log.add("report", f"Generated PowerPoint deck: {path.name}")
        with open(path, "rb") as f:
            st.download_button("⬇️ Download PowerPoint Deck", f, file_name=path.name,
                                mime="application/vnd.openxmlformats-officedocument.presentationml.presentation")

with col3:
    if st.button("📕 Generate PDF Report", use_container_width=True):
        with st.spinner("Building .pdf..."):
            path = build_pdf_report(state)
        st.session_state.activity_log.add("report", f"Generated PDF report: {path.name}")
        with open(path, "rb") as f:
            st.download_button("⬇️ Download PDF Report", f, file_name=path.name, mime="application/pdf")

st.divider()
st.subheader("Full scored table (for reference / appendix)")
st.dataframe(state["scored_table"], use_container_width=True, height=400)
