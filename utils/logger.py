"""
Centralized logging + activity-log utility for Cipla Strategy Copilot.

Two things live here:
1. A standard Python `logging` setup (writes to reports/app.log) for
   engineering-level debug/error logs.
2. An `ActivityLog` class that appends structured, user-facing events
   (uploads, refreshes, analyses, report generation) to a JSON file so the
   Dashboard / Resource Manager can show "Recent Activity" feeds with
   full traceability.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT_DIR / "reports"
LOG_DIR.mkdir(parents=True, exist_ok=True)
ACTIVITY_LOG_PATH = ROOT_DIR / "config" / "activity_log.json"


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger that writes to reports/app.log and stdout."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # avoid duplicate handlers on Streamlit reruns

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    return logger


class ActivityLog:
    """Append-only JSON activity feed used for source traceability & audit."""

    def __init__(self, path: Path = ACTIVITY_LOG_PATH):
        self.path = path
        if not self.path.exists():
            self._write([])

    def _read(self) -> List[Dict[str, Any]]:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _write(self, entries: List[Dict[str, Any]]) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, default=str)

    def add(self, event_type: str, message: str, meta: Optional[Dict[str, Any]] = None) -> None:
        """event_type: one of upload | refresh | analysis | report | strategy | system"""
        entries = self._read()
        entries.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "event_type": event_type,
                "message": message,
                "meta": meta or {},
            }
        )
        # keep the log bounded
        self._write(entries[-500:])

    def recent(self, n: int = 20) -> List[Dict[str, Any]]:
        return list(reversed(self._read()))[:n]

    def all(self) -> List[Dict[str, Any]]:
        return list(reversed(self._read()))
