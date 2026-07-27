"""
Small helper around the JSON config files in /config so every page reads
and writes settings the same way instead of hand-rolling json.load calls
everywhere.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"

APP_SETTINGS_PATH = CONFIG_DIR / "app_settings.json"
STRATEGY_WEIGHTS_PATH = CONFIG_DIR / "strategy_weights.json"
RESOURCES_PATH = CONFIG_DIR / "resources.json"
SECRETS_PATH = CONFIG_DIR / "secrets.local.json"  # gitignored, never hardcoded


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Any) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------- app settings
def load_app_settings() -> Dict[str, Any]:
    return _read_json(APP_SETTINGS_PATH, {})


def save_app_settings(settings: Dict[str, Any]) -> None:
    _write_json(APP_SETTINGS_PATH, settings)


def update_app_setting(key: str, value: Any) -> None:
    settings = load_app_settings()
    settings[key] = value
    save_app_settings(settings)


# ------------------------------------------------------------- strategy weights
def load_strategy_weights() -> Dict[str, Dict[str, int]]:
    return _read_json(STRATEGY_WEIGHTS_PATH, {})


def save_strategy_weights(weights: Dict[str, Dict[str, int]]) -> None:
    _write_json(STRATEGY_WEIGHTS_PATH, weights)


# ------------------------------------------------------------------- resources
def load_resources() -> Dict[str, Any]:
    return _read_json(RESOURCES_PATH, {"resources": []})


def save_resources(data: Dict[str, Any]) -> None:
    _write_json(RESOURCES_PATH, data)


# --------------------------------------------------------------------- secrets
def load_secrets() -> Dict[str, Any]:
    """Gemini API key etc. Never hardcoded, never committed to source."""
    return _read_json(SECRETS_PATH, {})


def save_secrets(secrets: Dict[str, Any]) -> None:
    _write_json(SECRETS_PATH, secrets)


def get_gemini_api_key() -> str:
    """Precedence: st.secrets (Streamlit Cloud) > env var > local secrets file > empty string.

    On Streamlit Community Cloud the filesystem is ephemeral and wiped on every
    redeploy/reboot, so config/secrets.local.json isn't a reliable place to
    store a key there -- use the app's Secrets manager instead (Settings ->
    Secrets in the Streamlit Cloud dashboard), which surfaces as st.secrets.
    Locally, entering a key in the Strategy Configuration page still works
    fine since the file persists on your machine.
    """
    try:
        import streamlit as st

        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass  # not running inside Streamlit, or no secrets.toml configured

    env_key = os.environ.get("GEMINI_API_KEY", "")
    if env_key:
        return env_key
    return load_secrets().get("gemini_api_key", "")
