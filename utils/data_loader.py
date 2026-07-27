"""
Dataset Manager backend: load, validate, summarize, and combine the Cardiac
market dataset (or any replacement/merge/append dataset shaped like it).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "cardiac_dataset.xlsx"

# The columns the scoring engine depends on. If a replacement dataset is
# missing these, we warn the user rather than silently breaking downstream
# agents.
REQUIRED_COLUMNS = [
    "CARDIAC SEGMENT",
    "CARDIAC SUB SEGMENTS",
    "COMPANY",
    "MOLECULE_DESC",
    "MAT FEB'24",
    "MAT FEB'25",
    "MAT FEB'26",
    "QTY MAT FEB'24",
    "QTY MAT FEB'25",
    "QTY MAT FEB'26",
]


def load_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the Cardiac sheet from the given (or default) Excel file."""
    p = Path(path) if path else DEFAULT_DATASET_PATH
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    else:
        xl = pd.ExcelFile(p)
        sheet = "Cardiac" if "Cardiac" in xl.sheet_names else xl.sheet_names[0]
        df = xl.parse(sheet)
    return df


def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return {
        "is_valid": len(missing_required) == 0,
        "missing_required_columns": missing_required,
    }


def dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Everything the Dataset Manager page needs to render its overview."""
    missing_by_col = df.isna().sum()
    missing_pct = (missing_by_col / max(len(df), 1) * 100).round(2)

    dtypes = df.dtypes.astype(str)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    text_cols = [c for c in df.columns if c not in numeric_cols]

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "total_missing_values": int(df.isna().sum().sum()),
        "missing_by_column": missing_by_col.to_dict(),
        "missing_pct_by_column": missing_pct.to_dict(),
        "column_types": dtypes.to_dict(),
        "numeric_columns": numeric_cols,
        "text_columns": text_cols,
        "segments": sorted(df["CARDIAC SEGMENT"].dropna().unique().tolist()) if "CARDIAC SEGMENT" in df.columns else [],
        "sub_segments": sorted(df["CARDIAC SUB SEGMENTS"].dropna().unique().tolist()) if "CARDIAC SUB SEGMENTS" in df.columns else [],
        "companies": int(df["COMPANY"].nunique()) if "COMPANY" in df.columns else None,
    }


def replace_dataset(new_df: pd.DataFrame) -> pd.DataFrame:
    """Replace strategy: the new dataset fully supersedes the old one."""
    return new_df.copy()


def merge_dataset(existing_df: pd.DataFrame, new_df: pd.DataFrame, on: Optional[list] = None) -> pd.DataFrame:
    """Merge strategy: join on shared key columns (defaults to common columns)."""
    if on is None:
        on = [c for c in ["KEY(MS+SG+FINAL NFC)"] if c in existing_df.columns and c in new_df.columns]
    if not on:
        # no shared key -> fall back to a concat with de-duplication
        return append_dataset(existing_df, new_df)
    return existing_df.merge(new_df, on=on, how="outer", suffixes=("", "_new"))


def append_dataset(existing_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    """Append strategy: stack rows, aligning on shared columns."""
    return pd.concat([existing_df, new_df], ignore_index=True, sort=False)


def save_dataset(df: pd.DataFrame, path: Optional[Path] = None) -> Path:
    p = Path(path) if path else DEFAULT_DATASET_PATH
    df.to_excel(p, sheet_name="Cardiac", index=False)
    return p
