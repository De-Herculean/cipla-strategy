"""
Trend Signal Detector for the Scenario Simulator.

Instead of asking the user to guess assumption sliders from scratch, this
looks at *actual recent trend signals already present in the dataset* and
proposes a starting scenario, with a plain-language reason for every value.

Being honest about data limits matters here: only a subset of the 7
assumption sliders have a real signal to derive from the internal MAT
dataset. The rest (Patent Expiry, Government Incentives, Doctor Adoption)
have no internal data proxy at all -- for those, this returns a neutral
1.0 and says so explicitly, rather than fabricating a confident-looking
number with nothing behind it.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

GROUP_COL = "CARDIAC SUB SEGMENTS"


def _clip_multiplier(x: float) -> float:
    return max(0.5, min(1.5, x))


def compute_trend_suggested_scenario(df: pd.DataFrame, opportunity_table: pd.DataFrame) -> Dict[str, Any]:
    """Returns {"multipliers": {...}, "rationale": {...}} where rationale
    gives a one-line, number-grounded reason for every assumption -- or an
    explicit "no data signal" note where none exists.
    """
    multipliers: Dict[str, float] = {}
    rationale: Dict[str, str] = {}

    # --- Market Growth / Disease Growth: is YoY growth accelerating or decelerating?
    # Uses the two most recent full-year MAT growth rates (FEB'24->FEB'25 vs FEB'25->FEB'26)
    # rather than a noisy short monthly window -- comparing 2-month sales snapshots and
    # naively annualizing them amplifies routine month-to-month volume noise into
    # misleadingly large swings, so year-over-year MAT comparisons are the sounder signal.
    g = df[df[GROUP_COL].notna() & (df[GROUP_COL] != "-")]
    mat_24 = g["MAT FEB'24"].sum()
    mat_25 = g["MAT FEB'25"].sum()
    mat_26 = g["MAT FEB'26"].sum()

    growth_24_25 = ((mat_25 / mat_24) - 1) * 100 if mat_24 > 0 else 0.0
    growth_25_26 = ((mat_26 / mat_25) - 1) * 100 if mat_25 > 0 else 0.0

    if growth_24_25 != 0:
        # ratio of most-recent-year growth to prior-year growth, dampened and clipped
        accel_ratio = _clip_multiplier(1 + (growth_25_26 - growth_24_25) / max(abs(growth_24_25), 1) * 0.5)
    else:
        accel_ratio = 1.0

    multipliers["Market Growth"] = round(accel_ratio, 2)
    multipliers["Disease Growth"] = round(accel_ratio, 2)
    direction = "accelerating" if accel_ratio > 1.02 else "decelerating" if accel_ratio < 0.98 else "steady"
    rationale["Market Growth"] = (
        f"Year-over-year MAT growth went from {growth_24_25:.1f}% (FEB'24→FEB'25) to {growth_25_26:.1f}% "
        f"(FEB'25→FEB'26) — growth is {direction} → suggested ×{accel_ratio:.2f}."
    )
    rationale["Disease Growth"] = "Mapped to the same year-over-year growth-acceleration signal as Market Growth (no separate epidemiological trend series in the dataset)."

    # --- Pricing Pressure: recent PR (price-to-retailer) trend, Dec'25 -> Feb'26
    pr_dec = g["PR_DEC'25"].mean()
    pr_feb = g["PR_FEB'26"].mean()
    if pr_dec and pr_dec > 0:
        pr_change_pct = (pr_feb - pr_dec) / pr_dec * 100
    else:
        pr_change_pct = 0.0
    # falling prices = MORE pricing pressure (higher multiplier); rising prices = less
    pricing_pressure_mult = _clip_multiplier(1 - pr_change_pct * 0.05)
    multipliers["Pricing Pressure"] = round(pricing_pressure_mult, 2)
    rationale["Pricing Pressure"] = (
        f"Average price-to-retailer moved {pr_change_pct:+.2f}% from Dec'25 to Feb'26 across all spaces "
        f"→ {'rising pricing pressure' if pr_change_pct < 0 else 'easing pricing pressure'} suggested (×{pricing_pressure_mult:.2f})."
    )

    # --- Competition: weak proxy via recent volatility (higher volatility ~ more competitive churn)
    avg_vol = opportunity_table["Volatility (%)"].mean()
    vol_mult = _clip_multiplier(1 - (avg_vol - 5) * 0.02)  # 5% treated as a "typical" baseline volatility
    multipliers["Competition"] = round(vol_mult, 2)
    rationale["Competition"] = (
        f"Weak proxy only: average recent sales volatility across spaces is {avg_vol:.1f}%, used as a rough "
        f"churn/rivalry indicator (×{vol_mult:.2f}). Treat with low confidence — the dataset has no direct "
        f"competitive-intensity trend series; cross-check against the Competition Intelligence agent's findings."
    )

    # --- No internal data proxy at all: stay neutral, say so explicitly
    for assumption in ["Patent Expiry", "Government Incentives", "Doctor Adoption"]:
        multipliers[assumption] = 1.0
        rationale[assumption] = (
            "No internal dataset signal for this assumption — defaulting to neutral (×1.00). "
            "Set this manually based on the Innovation/Policy Intelligence agent findings or your own research."
        )

    return {"multipliers": multipliers, "rationale": rationale}
