"""Taker fee estimates for linear USDT perps (Bybit-style round-trip)."""

from __future__ import annotations

# Bybit linear taker (indicative tier; adjust if your VIP tier differs).
TAKER_FEE_RATE_BYBIT_LINEAR = 0.00055


def round_trip_taker_fee_usdt(
    position_size: float,
    entry_price: float,
    exit_price: float,
    *,
    rate: float = TAKER_FEE_RATE_BYBIT_LINEAR,
) -> float:
    """Opening + closing notional × taker rate (USDT)."""
    sz = abs(float(position_size))
    if sz <= 0:
        return 0.0
    ep = abs(float(entry_price))
    xp = abs(float(exit_price))
    return sz * ep * float(rate) + sz * xp * float(rate)


def net_pnl_after_taker_fees(
    raw_pnl: float,
    position_size: float,
    entry_price: float,
    exit_price: float,
    *,
    rate: float = TAKER_FEE_RATE_BYBIT_LINEAR,
) -> tuple[float, float]:
    """Returns (net_pnl, fee_paid)."""
    fee = round_trip_taker_fee_usdt(
        position_size, entry_price, exit_price, rate=rate
    )
    return float(raw_pnl) - fee, fee
