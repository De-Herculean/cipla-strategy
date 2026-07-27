"""
Starter Resource Pack.

Ships six pre-researched, properly-sourced Markdown briefs (one per
external-intelligence category the case brief calls out: Disease, Pricing,
Policy, Macro, Innovation, plus a Market-context supplement) so the
Disease/Innovation/Pricing/Policy/Macro agents aren't running on zero
evidence the moment you open the app.

These are deliberately framed as a *starter* pack, not a permanent
substitute for live sources -- each doc says so at the bottom, and every
fact is attributed to its original publisher/report so it stays audit-able.
Auto-seeds once (tracked via app_settings["starter_pack_loaded"]); can also
be re-triggered manually from Resource Manager, which is idempotent (skips
any resource name that's already registered).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

from utils.category_classifier import folder_for_category
from utils.file_utils import store_new_version, chunk_text
from utils.config_manager import load_resources, save_resources, load_app_settings, update_app_setting
from utils.logger import get_logger

logger = get_logger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
SEED_DIR = ROOT_DIR / "knowledge_seed"

# name, category, source_type, seed filename, short notes
SEED_MANIFEST: List[Dict[str, str]] = [
    {
        "name": "CVD Burden in India — Epidemiology Snapshot 2024-2026",
        "category": "Disease Intelligence",
        "source_type": "Research Paper",
        "file": "disease_cvd_burden_india.md",
        "notes": "Disease burden compilation: hypertension, IHD, dyslipidemia prevalence trends across published Indian epidemiology studies.",
    },
    {
        "name": "NPPA / DPCO Pricing Environment — Cardiac Formulations",
        "category": "Pricing Intelligence",
        "source_type": "Government Website",
        "file": "pricing_nppa_dpco.md",
        "notes": "NPPA ceiling-price mechanics and historical cardiac/anti-diabetic price-control actions.",
    },
    {
        "name": "Policy Tailwinds — Ayushman Bharat & Pharma PLI Schemes",
        "category": "Policy Intelligence",
        "source_type": "Government Website",
        "file": "policy_ayushman_pli.md",
        "notes": "PM-JAY national rollout status and PLI scheme progress for bulk drugs/APIs relevant to cardiac cost base.",
    },
    {
        "name": "Macro Demand Drivers — Ageing, Urbanisation, Pollution, GDP",
        "category": "Macro Intelligence",
        "source_type": "Research Paper",
        "file": "macro_demographics_pollution.md",
        "notes": "India demographic, GDP-growth, and PM2.5 pollution trend data relevant to long-run cardiac demand.",
    },
    {
        "name": "Innovation & Regulatory Pipeline — Cardiac FDCs (CDSCO)",
        "category": "Innovation Intelligence",
        "source_type": "Government Website",
        "file": "innovation_cdsco_fdc.md",
        "notes": "CDSCO fixed-dose-combination approval landscape and regulatory process relevant to cardiac NPI feasibility.",
    },
    {
        "name": "Cipla Competitive Position — FY26 Highlights",
        "category": "Competition Intelligence",
        "source_type": "Annual Report",
        "file": "competition_cipla_fy26.md",
        "notes": "Cipla FY26 results, Dytor cardiac brand performance, manufacturing/regulatory standing.",
    },
    {
        "name": "Indian Pharmaceutical Market — Growth Context",
        "category": "Market Intelligence",
        "source_type": "Research Paper",
        "file": "market_ipm_context.md",
        "notes": "IPM-wide growth benchmark and branded-launch cadence context to judge opportunity-space CAGR against.",
    },
]


def is_seeded() -> bool:
    return bool(load_app_settings().get("starter_pack_loaded", False))


def seed_starter_resources(embed_fn=None, store=None) -> Dict[str, Any]:
    """Loads every seed doc not already present (matched by name) into the
    knowledge base: copies into knowledge/<folder>/<slug>/v1/, registers in
    resources.json, and chunks+embeds into the vector store.

    Returns a summary dict for the calling page to display.
    """
    registry = load_resources()
    existing_names = {r["name"] for r in registry["resources"]}

    added = []
    skipped = []

    for entry in SEED_MANIFEST:
        if entry["name"] in existing_names:
            skipped.append(entry["name"])
            continue

        seed_path = SEED_DIR / entry["file"]
        if not seed_path.exists():
            logger.warning(f"Seed file missing on disk: {seed_path}")
            continue

        content_bytes = seed_path.read_bytes()
        folder = folder_for_category(entry["category"])
        resource_id = str(uuid.uuid4())[:8]

        stored_path = store_new_version(
            folder, entry["name"],
            source_path=None,
            uploaded_bytes=content_bytes,
            uploaded_filename=entry["file"],
        )

        resource_record = {
            "id": resource_id,
            "name": entry["name"],
            "category": entry["category"],
            "source_type": entry["source_type"],
            "url": "",
            "local_file": str(stored_path),
            "refresh_frequency": "Manual",
            "status": "Active",
            "last_updated": datetime.now().isoformat(timespec="seconds"),
            "version": 1,
            "notes": entry["notes"] + " (starter resource pack)",
            "enabled": True,
        }
        registry["resources"].append(resource_record)

        if store is not None:
            text = content_bytes.decode("utf-8", errors="ignore")
            chunks = chunk_text(text)
            if chunks:
                ids = [f"{resource_id}_{i}" for i in range(len(chunks))]
                metas = [{
                    "resource_id": resource_id, "resource_name": entry["name"],
                    "category": entry["category"], "source_type": entry["source_type"],
                    "version": 1, "upload_date": resource_record["last_updated"],
                } for _ in chunks]
                try:
                    store.add_documents(ids, chunks, metas)
                except Exception as e:
                    logger.error(f"Failed to embed seed resource '{entry['name']}': {e}")

        added.append(entry["name"])

    save_resources(registry)
    update_app_setting("starter_pack_loaded", True)

    return {"added": added, "skipped": skipped, "registry": registry}
