from __future__ import annotations

from typing import Any

import pandas as pd


def detect_pa_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add vectorized price-action boolean signals to OHLCV dataframe.

    Added columns:
      - is_bull_pinbar
      - is_bear_pinbar
      - is_bull_engulfing
      - is_bear_engulfing
    """
    required = {"open", "high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")

    out = df.copy()
    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)

    candle_range = (h - l)
    valid = candle_range > 0

    body_top = pd.concat([o, c], axis=1).max(axis=1)
    body_bot = pd.concat([o, c], axis=1).min(axis=1)
    lower_shadow = body_bot - l
    upper_shadow = h - body_top

    # Pin bar: dominant shadow >= 65%, body placed in opposite third.
    bull_top_third_floor = h - 0.30 * candle_range
    bear_bottom_third_ceiling = l + 0.30 * candle_range

    out["is_bull_pinbar"] = (
        valid
        & ((lower_shadow / candle_range) >= 0.65)
        & (body_bot >= bull_top_third_floor)
        & (body_top >= bull_top_third_floor)
    ).fillna(False)
    out["is_bear_pinbar"] = (
        valid
        & ((upper_shadow / candle_range) >= 0.65)
        & (body_top <= bear_bottom_third_ceiling)
        & (body_bot <= bear_bottom_third_ceiling)
    ).fillna(False)

    # Engulfing: current body fully covers previous opposite-colored body.
    prev_o = o.shift(1)
    prev_c = c.shift(1)
    prev_body_top = pd.concat([prev_o, prev_c], axis=1).max(axis=1)
    prev_body_bot = pd.concat([prev_o, prev_c], axis=1).min(axis=1)
    curr_body_top = body_top
    curr_body_bot = body_bot

    prev_red = prev_c < prev_o
    prev_green = prev_c > prev_o
    curr_green = c > o
    curr_red = c < o
    engulf = (curr_body_top >= prev_body_top) & (curr_body_bot <= prev_body_bot)

    out["is_bull_engulfing"] = (prev_red & curr_green & engulf).fillna(False)
    out["is_bear_engulfing"] = (prev_green & curr_red & engulf).fillna(False)
    return out


def calculate_margin_and_qty(
    capital: float,
    risk_pct: float,
    entry_price: float,
    sl_dist: float,
    max_leverage: float = 10.0,
    max_margin_pct: float = 0.5,
) -> dict[str, Any]:
    """
    Position and margin guard:
      - qty from risk and stop distance
      - margin check against leverage and per-trade margin cap
      - rejected=True when position cannot fit limits
    """
    cap = float(capital)
    risk = float(risk_pct)
    px = float(entry_price)
    dist = float(sl_dist)
    lev = max(float(max_leverage), 1e-12)
    margin_limit = max(0.0, cap * float(max_margin_pct))

    if cap <= 0 or risk <= 0 or px <= 0 or dist <= 0:
        return {"qty": 0.0, "margin": 0.0, "rejected": True}

    risk_amt = cap * risk
    qty = risk_amt / dist
    notional_value = qty * px
    required_margin = notional_value / lev

    if required_margin > margin_limit:
        # Hard cap by allowed margin usage.
        if margin_limit <= 0:
            return {"qty": 0.0, "margin": 0.0, "rejected": True}
        capped_notional = margin_limit * lev
        qty = capped_notional / px
        notional_value = qty * px
        required_margin = notional_value / lev

    rejected = qty <= 0
    return {
        "qty": float(qty),
        "margin": float(required_margin),
        "rejected": bool(rejected),
    }

