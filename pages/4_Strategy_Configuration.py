from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.session import init_session_state, render_sidebar_status
from utils.config_manager import (
    save_strategy_weights, update_app_setting, load_secrets, save_secrets, load_app_settings,
)
from utils.gemini_client import validate_api_key
from utils.groq_client import validate_api_key as groq_validate_api_key
from utils.llm_client import is_configured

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
st.subheader("AI Provider & Call Budget")
st.caption(
    "Two independent controls that directly address rate-limit exhaustion: which LLM provider "
    "to use, and how many of the pipeline's ~9 possible LLM calls actually fire per run."
)

col_p1, col_p2 = st.columns(2)

with col_p1:
    st.markdown("**1. AI Agent Mode** — controls how many LLM calls each analysis run makes")
    mode_options = {
        "final_only": "Final Synthesis Only — 1 LLM call/run (recommended for free tiers)",
        "full": "Full Agent Synthesis — up to 9 LLM calls/run (richer per-agent narrative, needs more quota)",
        "off": "Rule-based only — 0 LLM calls (fully deterministic, works with no key at all)",
    }
    current_mode = load_app_settings().get("llm_agent_mode", "final_only")
    selected_mode = st.radio(
        "Mode", options=list(mode_options.keys()), format_func=lambda k: mode_options[k],
        index=list(mode_options.keys()).index(current_mode) if current_mode in mode_options else 0,
        label_visibility="collapsed",
    )
    if selected_mode != current_mode:
        update_app_setting("llm_agent_mode", selected_mode)
        st.session_state.activity_log.add("system", f"AI Agent Mode set to '{selected_mode}'")
    st.caption(
        "'Final Synthesis Only' still gives every specialist agent (Market, Competition, Disease, etc.) "
        "real dataset stats and retrieved Knowledge Base context — it just writes the summary with a "
        "rule-based template instead of an LLM call, and spends your one LLM call on the executive "
        "narrative that reads all of them together."
    )

with col_p2:
    st.markdown("**2. AI Provider** — which LLM backend to use")
    provider_options = {
        "gemini": "Google Gemini (2.5 Flash) — free tier ~10-15 requests/min",
        "groq": "Groq (Llama 3.1 8B) — free tier ~30 requests/min, no billing, faster",
        "none": "None — rule-based only, regardless of Agent Mode above",
    }
    current_provider = load_app_settings().get("llm_provider", "gemini")
    selected_provider = st.radio(
        "Provider", options=list(provider_options.keys()), format_func=lambda k: provider_options[k],
        index=list(provider_options.keys()).index(current_provider) if current_provider in provider_options else 0,
        label_visibility="collapsed",
    )
    if selected_provider != current_provider:
        update_app_setting("llm_provider", selected_provider)
        st.session_state.activity_log.add("system", f"AI Provider set to '{selected_provider}'")
    st.caption(
        "Groq is genuinely free (no credit card, no billing) with roughly 2-3x Gemini's free-tier "
        "request-per-minute headroom, at the cost of a tighter per-minute token budget on long prompts. "
        "Get a key at console.groq.com."
    )

provider = selected_provider

st.divider()

if provider == "none":
    st.info("AI Provider is set to **None** — every agent will run fully rule-based. No key needed.")
elif provider == "gemini":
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
            if st.button("Validate & Save", key="validate_gemini"):
                key_to_check = api_key_input or existing_key
                if not key_to_check:
                    st.error("Please enter a key first.")
                else:
                    with st.spinner("Validating with a live Gemini call..."):
                        valid = validate_api_key(key_to_check)
                    if valid:
                        save_secrets({**load_secrets(), "gemini_api_key": key_to_check})
                        st.session_state.activity_log.add("system", "Gemini API key validated and saved")
                        st.success("Connected ✅")
                    else:
                        st.error("Invalid API Key")
        with col_v2:
            st.markdown(f"**Current status:** {'🟢 Connected' if is_configured() else '🔴 Invalid / not set'}")
else:  # groq
    st.subheader("Groq API Configuration")
    st.caption("Free, no billing, no credit card. Get a key at https://console.groq.com/keys")

    def _groq_key_source() -> str:
        try:
            import streamlit as _st
            if "GROQ_API_KEY" in _st.secrets:
                return "cloud_secrets"
        except Exception:
            pass
        import os
        if os.environ.get("GROQ_API_KEY"):
            return "env_var"
        if load_secrets().get("groq_api_key"):
            return "local_file"
        return "none"

    groq_source = _groq_key_source()

    if groq_source == "cloud_secrets":
        st.success("Groq API key is set via **Streamlit Cloud Secrets** — connected and read-only from this page.")
    else:
        existing_groq_key = load_secrets().get("groq_api_key", "")
        groq_key_input = st.text_input("Groq API Key", value="", type="password",
                                        placeholder="Enter your Groq API key" if not existing_groq_key else "•••••••• (key already saved)")
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            if st.button("Validate & Save", key="validate_groq"):
                key_to_check = groq_key_input or existing_groq_key
                if not key_to_check:
                    st.error("Please enter a key first.")
                else:
                    with st.spinner("Validating with a live Groq call..."):
                        valid = groq_validate_api_key(key_to_check)
                    if valid:
                        save_secrets({**load_secrets(), "groq_api_key": key_to_check})
                        st.session_state.activity_log.add("system", "Groq API key validated and saved")
                        st.success("Connected ✅")
                    else:
                        st.error("Invalid API Key")
        with col_g2:
            st.markdown(f"**Current status:** {'🟢 Connected' if is_configured() else '🔴 Invalid / not set'}")
