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


def _company_cagr(mat24: float, mat26: float) -> float:
    """2-year CAGR for a single company's sales within a space. Returns a
    capped/flagged value for new entrants (0 sales in the base year) rather
    than an undefined or infinite growth rate.
    """
    if mat24 > 0:
        return ((mat26 / mat24) ** 0.5 - 1) * 100
    return 100.0 if mat26 > 0 else 0.0  # 100 = "new entrant" flag, capped not infinite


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

        cipla_mask = g["COMPANY"] == cipla_key
        cipla_sales_24 = g.loc[cipla_mask, "MAT FEB'24"].sum()
        cipla_sales = g.loc[cipla_mask, "MAT FEB'26"].sum()
        cipla_share_pct = (cipla_sales / mat_26 * 100) if mat_26 > 0 else 0.0

        # Company Growth: Cipla's OWN 2yr CAGR in this space, distinct from
        # the overall market CAGR above -- this tells you whether Cipla is
        # gaining or losing momentum relative to the category, not just
        # what the category itself is doing.
        cipla_company_growth = _company_cagr(cipla_sales_24, cipla_sales)
        growth_gap = cipla_company_growth - cagr  # + = Cipla outgrowing the market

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
            "Cipla Company Growth (2yr CAGR %)": round(cipla_company_growth, 2),
            "Cipla vs Market Growth Gap (pp)": round(growth_gap, 2),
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


def build_competitor_breakdown(df: pd.DataFrame, opportunity_space: str,
                                group_col: str = GROUP_COL, top_n: int = 5) -> pd.DataFrame:
    """Per-company competitive breakdown WITHIN one opportunity space:
    Market Share, Company Growth (that company's own 2yr CAGR in this space),
    Brand Strength, and a combined Competitor Threat score.

    Brand Strength = blend of how many distinct brands a company fields in
    this space and its share (breadth of flanking + actual presence).
    Competitor Threat = blend of share (60%) and growth momentum (40%) --
    a competitor with both high share AND high growth is the biggest threat;
    high share + shrinking growth is a defensible-but-fading incumbent.
    """
    g = df[df[group_col] == opportunity_space]
    if g.empty:
        return pd.DataFrame()

    rows = []
    for company, cg in g.groupby("COMPANY"):
        mat24 = cg["MAT FEB'24"].sum()
        mat26 = cg["MAT FEB'26"].sum()
        n_brands = cg["BRANDS"].nunique() if "BRANDS" in cg.columns else 0
        rows.append({
            "Company": company,
            "MAT FEB'26": mat26,
            "Company Growth (2yr CAGR %)": round(_company_cagr(mat24, mat26), 2),
            "No. of Brands": n_brands,
        })

    breakdown = pd.DataFrame(rows)
    total = breakdown["MAT FEB'26"].sum()
    breakdown["Market Share (%)"] = (breakdown["MAT FEB'26"] / total * 100).round(2) if total > 0 else 0.0

    breakdown["Brand Strength"] = (
        _minmax(breakdown["No. of Brands"]) * 0.5 + _minmax(breakdown["Market Share (%)"]) * 0.5
    ).round(1)

    growth_clipped = breakdown["Company Growth (2yr CAGR %)"].clip(-50, 100)
    breakdown["Competitor Threat"] = (
        _minmax(breakdown["Market Share (%)"]) * 0.6 + _minmax(growth_clipped) * 0.4
    ).round(1)

    breakdown = breakdown.sort_values("Market Share (%)", ascending=False).head(top_n).reset_index(drop=True)
    return breakdown[["Company", "Market Share (%)", "Company Growth (2yr CAGR %)", "No. of Brands", "Brand Strength", "Competitor Threat"]]


def generate_rationale(row: pd.Series, rank: int) -> str:
    """Rule-based, always-available (no LLM needed) plain-language explanation
    of why a specific opportunity space landed where it did in the ranking --
    references the actual underlying numbers rather than generic phrasing.
    """
    size_col = "Market Size (MAT FEB'26, Rs.)"
    parts = [
        f"**#{rank} — {row['Opportunity Space']}** (Opportunity Score {row['Opportunity Score']:.0f}/100, "
        f"Confidence {row['Confidence Score']:.0f}/100)."
    ]

    parts.append(
        f"Market size is Rs.{row[size_col]:,.0f} (MAT FEB'26), growing at a {row['2yr CAGR (%)']:.1f}% "
        f"2-year CAGR — that's {'above' if row['2yr CAGR (%)'] > 8 else 'roughly in line with or below'} "
        f"the ~7-9% Indian Pharma Market benchmark."
    )

    parts.append(
        f"Cipla currently holds a {row['Cipla Value Share (%)']:.1f}% value share here"
        + (
            f", and Cipla's own sales in this space are growing at {row['Cipla Company Growth (2yr CAGR %)']:.1f}% "
            f"— {'outpacing' if row['Cipla vs Market Growth Gap (pp)'] > 0 else 'trailing'} the overall market by "
            f"{abs(row['Cipla vs Market Growth Gap (pp)']):.1f} percentage points, "
            f"suggesting Cipla is {'gaining' if row['Cipla vs Market Growth Gap (pp)'] > 0 else 'losing'} relative share."
            if row["Cipla Value Share (%)"] > 0 else ", i.e. effectively unpenetrated today."
        )
    )

    parts.append(
        f"Competitive intensity is {'low (fragmented)' if row['Competition'] > 65 else 'moderate' if row['Competition'] > 35 else 'high (concentrated)'} "
        f"(HHI {row['HHI']:.0f}, led by {row['Leading Competitor']} at {row['Leading Competitor Share (%)']:.1f}% share), "
        f"and demand stability is {'high' if row['Risk'] > 65 else 'moderate' if row['Risk'] > 35 else 'lower'} "
        f"(Risk score {row['Risk']:.0f}/100)."
    )

    trade_offs = []
    if row["Market Attractiveness"] > 70 and row["Growth Potential"] < 40:
        trade_offs.append("large-but-maturing (size vs. growth)")
    if row["Growth Potential"] > 70 and row["Competition"] < 40:
        trade_offs.append("fast-growing-but-crowded (growth vs. competition)")
    if row["Market Attractiveness"] > 70 and row["Right to Win"] < 40:
        trade_offs.append("attractive-but-underpenetrated (attractiveness vs. right-to-win)")
    if trade_offs:
        parts.append(f"Key trade-off(s): {', '.join(trade_offs)}.")

    return " ".join(parts)
