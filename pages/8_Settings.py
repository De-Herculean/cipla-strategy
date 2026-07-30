from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.config_manager import load_app_settings, save_app_settings
from utils.llm_client import is_configured, get_provider

st.set_page_config(page_title="Settings — Cipla Strategy Copilot", page_icon="🛠️", layout="wide")
init_session_state()
render_sidebar_status()

st.title("🛠️ Settings")

st.subheader("App settings")
settings = load_app_settings()
st.json(settings)

col1, col2 = st.columns(2)
with col1:
    new_model = st.text_input("Gemini model", value=settings.get("gemini_model", "gemini-2.5-flash"))
with col2:
    new_group_col = st.text_input("Opportunity grouping column", value=settings.get("opportunity_grouping_column", "CARDIAC SUB SEGMENTS"))

if st.button("Save settings"):
    settings["gemini_model"] = new_model
    settings["opportunity_grouping_column"] = new_group_col
    save_app_settings(settings)
    st.session_state.app_settings = settings
    st.success("Settings saved.")

st.divider()
st.subheader("Connection status")
c1, c2 = st.columns(2)
c1.markdown(f"**AI Provider ({get_provider().title()}):** {'🟢 Connected' if is_configured() else '🔴 Not configured'}")
c2.markdown(f"**Dataset:** {'🟢 Loaded' if st.session_state.get('dataset_loaded') else '🔴 Not loaded'}")

st.divider()
st.subheader("Full activity log")
all_events = st.session_state.activity_log.all()
if all_events:
    st.dataframe(pd.DataFrame(all_events), use_container_width=True, height=400)
else:
    st.caption("No activity recorded yet.")

st.divider()
st.subheader("Danger zone")
if st.button("🗑️ Clear cached pipeline result (does not delete files)"):
    st.session_state.pipeline_state = None
    st.success("Cleared. Re-run AI Analysis to regenerate.")
