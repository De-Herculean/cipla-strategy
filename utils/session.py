from __future__ import annotations

import streamlit as st

from utils.config_manager import load_app_settings, load_strategy_weights
from utils.data_loader import load_dataset, DEFAULT_DATASET_PATH
from utils.logger import ActivityLog, get_logger

logger = get_logger(__name__)


def init_session_state() -> None:
    if "app_settings" not in st.session_state:
        st.session_state.app_settings = load_app_settings()

    if "strategy_weights_all" not in st.session_state:
        st.session_state.strategy_weights_all = load_strategy_weights()

    if "strategy_name" not in st.session_state:
        st.session_state.strategy_name = st.session_state.app_settings.get(
            "active_strategy", "Balanced (Cipla Default)"
        )

    if "raw_dataset" not in st.session_state:
        try:
            st.session_state.raw_dataset = load_dataset(DEFAULT_DATASET_PATH)
            st.session_state.dataset_loaded = True
        except Exception as e:
            st.session_state.raw_dataset = None
            st.session_state.dataset_loaded = False
            logger.error(f"Failed to auto-load default dataset: {e}")

    if "pipeline_state" not in st.session_state:
        st.session_state.pipeline_state = None

    if "activity_log" not in st.session_state:
        st.session_state.activity_log = ActivityLog()

    if "resource_registry" not in st.session_state:
        from utils.config_manager import load_resources
        st.session_state.resource_registry = load_resources()

    if "starter_pack_checked" not in st.session_state:
        st.session_state.starter_pack_checked = True
        from utils.seed_resources import is_seeded, seed_starter_resources
        if not is_seeded():
            try:
                from utils.gemini_client import embed_texts
                from vector_db.store import KnowledgeStore
                store = KnowledgeStore(embed_fn=embed_texts)
                result = seed_starter_resources(store=store)
                st.session_state.resource_registry = result["registry"]
                if result["added"]:
                    st.session_state.activity_log.add(
                        "system",
                        f"Auto-loaded starter resource pack ({len(result['added'])} resources)",
                        {"resources": result["added"]},
                    )
            except Exception as e:
                logger.error(f"Starter resource pack auto-seed failed: {e}")


def render_sidebar_status() -> None:
    from utils.llm_client import is_configured, get_provider

    st.sidebar.markdown("## 🫀 Cipla Strategy Copilot")
    st.sidebar.caption("AI Decision Intelligence — Cardiac Market")
    st.sidebar.divider()
    st.sidebar.markdown(f"**Strategy mode:** {st.session_state.strategy_name}")
    st.sidebar.markdown(f"**AI Provider ({get_provider().title()}):** {'🟢 Connected' if is_configured() else '🔴 Not configured'}")
    st.sidebar.markdown(f"**Dataset:** {'🟢 Loaded' if st.session_state.get('dataset_loaded') else '🔴 Not loaded'}")
    st.sidebar.markdown("**Knowledge base:** 🟢 Initialized")
    st.sidebar.divider()
