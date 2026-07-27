"""
Opportunity Scoring Engine.

Turns the raw Cardiac dataset into a ranked table of "opportunity spaces"
(CARDIAC SUB SEGMENTS) scored across five normalized 0-100 metrics that map
directly onto the Strategy Configuration weights:

    Growth Potential | Right to Win | Market Attractiveness | Competition | Risk

Design notes (read this before changing the math):
- Every metric is normalized so that a HIGHER number is always MORE
  favorable to Cipla, even though the underlying raw statistic (e.g.
  competitive intensity, volatility) may point the other way. That keeps
  the weighted-sum formula simple and consistent for every strategy mode.
- Market Attractiveness  = min-max normalized MAT FEB'26 market size.
- Growth Potential       = min-max normalized 2-year MAT CAGR (FEB'24->FEB'26).
- Competition (favorability) = 100 - normalized HHI concentration. A
  fragmented sub-segment (low HHI) scores high; a segment dominated by
  1-2 players scores low, since white space is harder to win there.
- Risk (favorability)    = 100 - normalized volatility of the last 3 monthly
  sales prints, as a proxy for demand/pricing stability.
- Right to Win           = blend of Cipla's current value share inside the
  sub-segment (existing footprint) and Cipla's presence in the parent
  CARDIAC SEGMENT (portfolio adjacency / manufacturing & sales-force reuse).

This is a transparent, fully-auditable rule-based model -- deliberately not
a black box -- so a case-competition judge (or a category head) can trace
every number back to the dataset. The Gemini Strategy Agent layer on top
of this turns the numbers into narrative, not the other way around.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

CIPLA_KEY = "CIPLA*"
GROUP_COL = "CARDIAC SUB SEGMENTS"
SEGMENT_COL = "CARDIAC SEGMENT"


def _minmax(series: pd.Series) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(50.0, index=series.index)
    return ((series - lo) / (hi - lo) * 100).round(2)


def _herfindahl(shares: pd.Series) -> float:
    """HHI on 0-1 shares, scaled to 0-10000 (standard convention)."""
    s = shares.fillna(0.0)
    return float((s ** 2).sum() * 10000)


def build_opportunity_table(df: pd.DataFrame, cipla_key: str = CIPLA_KEY,
                             group_col: str = GROUP_COL) -> pd.DataFrame:
    """Aggregate the raw dataset into one row per opportunity space (sub-segment)
    with every raw + normalized metric needed for scoring.
    """
    df = df.copy()
    df = df[df[group_col].notna() & (df[group_col] != "-")]

    rows = []
    cipla_segments = set(
        df.loc[df["COMPANY"] == cipla_key, SEGMENT_COL].dropna().unique().tolist()
    )

    for name, g in df.groupby(group_col):
        mat_24 = g["MAT FEB'24"].sum()
        mat_25 = g["MAT FEB'25"].sum()
        mat_26 = g["MAT FEB'26"].sum()
        qty_26 = g["QTY MAT FEB'26"].sum()

        cagr = ((mat_26 / mat_24) ** 0.5 - 1) * 100 if mat_24 > 0 else 0.0

        company_shares = g.groupby("COMPANY")["MAT FEB'26"].sum()
        total = company_shares.sum()
        shares = (company_shares / total) if total > 0 else company_shares
        hhi = _herfindahl(shares)

        cipla_sales = g.loc[g["COMPANY"] == cipla_key, "MAT FEB'26"].sum()
        cipla_share_pct = (cipla_sales / mat_26 * 100) if mat_26 > 0 else 0.0

        parent_segment = g[SEGMENT_COL].mode().iat[0] if not g[SEGMENT_COL].mode().empty else None
        cipla_adjacent = 1.0 if parent_segment in cipla_segments else 0.0

        # volatility proxy: coefficient of variation across last 3 monthly sales
        monthly = g[["Sales 'DEC'25", "Sales 'JAN'26", "Sales 'FEB'26"]].sum()
        vol = (monthly.std() / monthly.mean() * 100) if monthly.mean() else 0.0

        n_brands = g["BRANDS"].nunique() if "BRANDS" in g.columns else None
        n_companies = g["COMPANY"].nunique()
        top_company = shares.idxmax() if not shares.empty else None
        top_company_share = round(shares.max() * 100, 2) if not shares.empty else 0.0

        rows.append({
            "Opportunity Space": name,
            "Parent Segment": parent_segment,
            "Market Size (MAT FEB'26, Rs.)": mat_26,
            "Market Size FY24": mat_24,
            "2yr CAGR (%)": round(cagr, 2),
            "Volume (QTY MAT FEB'26)": qty_26,
            "HHI": round(hhi, 1),
            "Volatility (%)": round(vol, 2),
            "Cipla Value Share (%)": round(cipla_share_pct, 2),
            "Cipla Present in Parent Segment": bool(cipla_adjacent),
            "No. of Companies": n_companies,
            "No. of Brands": n_brands,
            "Leading Competitor": top_company,
            "Leading Competitor Share (%)": top_company_share,
        })

    table = pd.DataFrame(rows)

    # --- normalize each raw metric into a 0-100 favorability score ---------
    table["Market Attractiveness"] = _minmax(table["Market Size (MAT FEB'26, Rs.)"])
    table["Growth Potential"] = _minmax(table["2yr CAGR (%)"])
    table["Competition"] = 100 - _minmax(table["HHI"])  # fragmented = higher score
    table["Risk"] = 100 - _minmax(table["Volatility (%)"])  # stable = higher score

    # Right to Win: 70% weight on current footprint, 30% on portfolio adjacency
    footprint_score = _minmax(table["Cipla Value Share (%)"])
    adjacency_score = table["Cipla Present in Parent Segment"].astype(float) * 100
    table["Right to Win"] = (footprint_score * 0.7 + adjacency_score * 0.3).round(2)

    return table.sort_values("Market Size (MAT FEB'26, Rs.)", ascending=False).reset_index(drop=True)


def apply_strategy_weights(table: pd.DataFrame, weights: Dict[str, float],
                            assumption_multipliers: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    """Compute the final weighted Opportunity Score for each row.

    `weights` keys must be: Growth Potential, Right to Win,
    Market Attractiveness, Competition, Risk (values summing to 100).

    `assumption_multipliers` (used by the Scenario Simulator) lets the user
    nudge individual metric columns up/down (e.g. simulate higher disease
    growth) before the weighted sum is recomputed, without mutating the
    underlying table.
    """
    t = table.copy()
    metric_cols = ["Growth Potential", "Right to Win", "Market Attractiveness", "Competition", "Risk"]

    if assumption_multipliers:
        for col, mult in assumption_multipliers.items():
            if col in t.columns:
                t[col] = (t[col] * mult).clip(0, 100)

    total_weight = sum(weights.get(c, 0) for c in metric_cols) or 100
    t["Opportunity Score"] = 0.0
    for col in metric_cols:
        w = weights.get(col, 0) / total_weight
        t["Opportunity Score"] += t[col] * w
    t["Opportunity Score"] = t["Opportunity Score"].round(1)

    t["Confidence Score"] = (100 - t[["Growth Potential", "Right to Win", "Market Attractiveness",
                                       "Competition", "Risk"]].std(axis=1)).clip(30, 95).round(0)

    return t.sort_values("Opportunity Score", ascending=False).reset_index(drop=True)


def top_opportunities(scored_table: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    return scored_table.head(n).reset_index(drop=True)
