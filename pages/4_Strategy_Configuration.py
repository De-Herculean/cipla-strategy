from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.config_manager import (
    save_strategy_weights, update_app_setting, load_secrets, save_secrets,
)
from utils.gemini_client import validate_api_key, is_configured

st.set_page_config(page_title="Strategy Configuration — Cipla Strategy Copilot", page_icon="⚙️", layout="wide")
init_session_state()
render_sidebar_status()

st.title("⚙️ Strategy Configuration")
st.caption("Choose the strategy weighting before running any AI analysis.")

PRESET_TABLE = pd.DataFrame([
    {"Strategy Mode": "Growth Mode", "Growth": 40, "Right to Win": 25, "Market": 15, "Competition": 10, "Risk": 10},
    {"Strategy Mode": "Balanced (Cipla Default)", "Growth": 30, "Right to Win": 30, "Market": 20, "Competition": 10, "Risk": 10},
    {"Strategy Mode": "Defensive Mode", "Growth": 20, "Right to Win": 35, "Market": 15, "Competition": 10, "Risk": 20},
])
st.subheader("Preset weighting reference")
st.dataframe(PRESET_TABLE, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Select strategy")

strategy_options = ["Growth Mode", "Balanced (Cipla Default)", "Defensive Mode", "Custom Strategy"]
current = st.session_state.strategy_name if st.session_state.strategy_name in strategy_options else "Balanced (Cipla Default)"
strategy_name = st.radio("Strategy", strategy_options, index=strategy_options.index(current), horizontal=True)

weights_all = st.session_state.strategy_weights_all

if strategy_name == "Custom Strategy":
    st.markdown("Adjust the sliders below. **Total must equal 100.**")
    base = weights_all.get("Custom Strategy", weights_all["Balanced (Cipla Default)"])
    c1, c2, c3, c4, c5 = st.columns(5)
    growth = c1.slider("Growth Potential", 0, 100, int(base.get("Growth Potential", 30)))
    rtw = c2.slider("Right to Win", 0, 100, int(base.get("Right to Win", 30)))
    market = c3.slider("Market Attractiveness", 0, 100, int(base.get("Market Attractiveness", 20)))
    competition = c4.slider("Competition", 0, 100, int(base.get("Competition", 10)))
    risk = c5.slider("Risk", 0, 100, int(base.get("Risk", 10)))

    total = growth + rtw + market + competition + risk
    if total == 100:
        st.success(f"Total weight: {total} ✓")
    else:
        st.error(f"Total weight: {total} — must equal exactly 100. Adjust sliders.")

    custom_weights = {
        "Growth Potential": growth, "Right to Win": rtw, "Market Attractiveness": market,
        "Competition": competition, "Risk": risk,
    }
else:
    custom_weights = weights_all[strategy_name]
    st.markdown("**Active weights:**")
    st.dataframe(pd.DataFrame([custom_weights]), use_container_width=True, hide_index=True)

can_save = strategy_name != "Custom Strategy" or sum(custom_weights.values()) == 100

if st.button("Apply Strategy", type="primary", disabled=not can_save):
    weights_all[strategy_name] = custom_weights
    save_strategy_weights(weights_all)
    st.session_state.strategy_weights_all = weights_all
    st.session_state.strategy_name = strategy_name
    update_app_setting("active_strategy", strategy_name)
    st.session_state.activity_log.add("strategy", f"Strategy set to '{strategy_name}'", {"weights": custom_weights})
    st.success(f"Strategy applied: {strategy_name}")

st.divider()
st.subheader("Gemini API Configuration")

def _key_source() -> str:
    try:
        import streamlit as _st
        if "GEMINI_API_KEY" in _st.secrets:
            return "cloud_secrets"
    except Exception:
        pass
    import os
    if os.environ.get("GEMINI_API_KEY"):
        return "env_var"
    if load_secrets().get("gemini_api_key"):
        return "local_file"
    return "none"

source = _key_source()

if source == "cloud_secrets":
    st.success("Gemini API key is set via **Streamlit Cloud Secrets** — connected and read-only from this page. "
                "To change it, edit it in your app's Settings → Secrets on share.streamlit.io.")
else:
    st.caption("Your key is stored locally (config/secrets.local.json) and never hardcoded. "
               "Note: on Streamlit Community Cloud this file doesn't persist across redeploys — "
               "use the Secrets manager there instead (see README).")

    existing_key = load_secrets().get("gemini_api_key", "")
    api_key_input = st.text_input("Gemini API Key", value="", type="password",
                                   placeholder="Enter your Gemini API key" if not existing_key else "•••••••• (key already saved)")

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        if st.button("Validate & Save"):
            key_to_check = api_key_input or existing_key
            if not key_to_check:
                st.error("Please enter a key first.")
            else:
                with st.spinner("Validating with a live Gemini call..."):
                    valid = validate_api_key(key_to_check)
                if valid:
                    save_secrets({"gemini_api_key": key_to_check})
                    st.session_state.activity_log.add("system", "Gemini API key validated and saved")
                    st.success("Connected ✅")
                else:
                    st.error("Invalid API Key")
    with col_v2:
        st.markdown(f"**Current status:** {'🟢 Connected' if is_configured() else '🔴 Invalid / not set'}")
