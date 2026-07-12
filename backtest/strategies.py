from __future__ import annotations

from typing import Any

import pandas as pd
import pandas_ta as ta

from core.utils import calculate_margin_and_qty


class MarketRegimeOrchestrator:
    def __init__(
        self,
        ema_period: int = 50,
        z_window: int = 500,
        atr_short_len: int = 10,
        atr_long_len: int = 50,
        adx_len: int = 14,
        smoothing_factor: float = 0.5,
    ) -> None:
        self.ema_period = ema_period
        self.z_window = z_window
        self.atr_short = atr_short_len
        self.atr_long = atr_long_len
        self.adx_len = adx_len

        self.threshold_z_slope_bull = 1.0
        self.threshold_z_slope_bear = -1.0
        self.threshold_atr_volatile = 1.2
        self.threshold_atr_quiet = 0.8
        self.threshold_adx_trend = 25.0
        self.threshold_adx_quiet = 20.0

        self.smoothing_factor = smoothing_factor
        self.current_weights = {"TB": 0.33, "MR": 0.33, "PAS": 0.34}

    def calculate_state_vector(self, df: pd.DataFrame) -> dict[str, float]:
        # 1. EMA Z-SCORE
        ema = df["close"].ewm(span=self.ema_period, adjust=False).mean()
        slope_window = 5
        slope = (ema - ema.shift(slope_window)) / slope_window
        rolling_mean_slope = slope.rolling(window=self.z_window).mean()
        rolling_std_slope = slope.rolling(window=self.z_window).std()
        z_slope = (slope - rolling_mean_slope) / rolling_std_slope

        # 2. ATR Ratio
        atr = ta.atr(df["high"], df["low"], df["close"], length=14)
        atr_short_ma = atr.rolling(window=self.atr_short).mean()
        atr_long_ma = atr.rolling(window=self.atr_long).mean()
        atr_ratio = atr_short_ma / atr_long_ma

        # 3. ADX & Delta
        adx_df = ta.adx(df["high"], df["low"], df["close"], length=self.adx_len)
        adx_col = f"ADX_{self.adx_len}"
        if adx_col not in adx_df.columns:
            adx_candidates = [c for c in adx_df.columns if c.startswith("ADX_")]
            if not adx_candidates:
                raise ValueError("ADX column not found in pandas_ta output.")
            adx_col = adx_candidates[0]
        adx = adx_df[adx_col]
        adx_delta = adx - adx.shift(1)

        latest_idx = df.index[-1]
        return {
            "z_slope": float(z_slope.loc[latest_idx]),
            "atr_ratio": float(atr_ratio.loc[latest_idx]),
            "adx": float(adx.loc[latest_idx]),
            "adx_delta": float(adx_delta.loc[latest_idx]),
            "current_atr": float(atr.loc[latest_idx]),
        }

    def identify_market_regime(self, state: dict[str, float]) -> str:
        z, atr_r, adx, adx_d = (
            state["z_slope"],
            state["atr_ratio"],
            state["adx"],
            state["adx_delta"],
        )
        if (adx < self.threshold_adx_trend) and (adx_d > 0) and (atr_r >= 1.0):
            return "Range_Expansion"
        elif (adx < self.threshold_adx_quiet) and (atr_r < self.threshold_atr_quiet):
            return "Range_Contraction"
        elif (adx >= self.threshold_adx_trend) and (atr_r >= self.threshold_atr_volatile) and (
            z >= self.threshold_z_slope_bull
        ):
            return "Bull_Volatile"
        elif (adx >= self.threshold_adx_trend) and (atr_r >= self.threshold_atr_volatile) and (
            z <= self.threshold_z_slope_bear
        ):
            return "Bear_Volatile"
        else:
            return "Range_Contraction" if atr_r < 1.0 else "Range_Expansion"

    def calculate_dynamic_allocation(self, regime: str) -> dict[str, float]:
        target = {"TB": 0.0, "MR": 0.0, "PAS": 0.0}
        if regime == "Bull_Volatile":
            target = {"TB": 0.60, "MR": 0.00, "PAS": 0.40}
        elif regime == "Bear_Volatile":
            target = {"TB": 0.50, "MR": 0.00, "PAS": 0.50}
        elif regime == "Range_Expansion":
            target = {"TB": 0.80, "MR": 0.00, "PAS": 0.20}
        elif regime == "Range_Contraction":
            target = {"TB": 0.30, "MR": 0.00, "PAS": 0.70}

        gamma = self.smoothing_factor
        for strategy in target:
            self.current_weights[strategy] = (
                gamma * target[strategy]
            ) + ((1 - gamma) * self.current_weights[strategy])

        total = sum(self.current_weights.values())
        return {k: v / total for k, v in self.current_weights.items()}

    @staticmethod
    def _row_value(row: Any, key: str, default: float = 0.0) -> float:
        v = getattr(row, key, default)
        if v is None or pd.isna(v):
            return float(default)
        return float(v)

    @staticmethod
    def _row_bool(row: Any, key: str) -> bool:
        v = getattr(row, key, False)
        if v is None or pd.isna(v):
            return False
        return bool(v)

    def generate_signals(
        self,
        row: Any,
        current_capital: float,
        current_regime: str,
        allocations: dict[str, float],
        current_atr: float,
        adx: float,
        hyperparams: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        orders: list[dict[str, Any]] = []
        hp = hyperparams or {}
        adx_threshold = float(hp.get("adx_threshold", 25.0))
        vol_mult = float(hp.get("vol_mult", 1.5))
        sl_mult_pas = float(hp.get("sl_mult_pas", 1.5))
        tp_mult_pas = float(hp.get("tp_mult_pas", 3.0))
        sl_mult_tb = float(hp.get("sl_mult_tb", 3.5))

        close_px = self._row_value(row, "close", 0.0)
        if close_px <= 0:
            return orders

        atr_v = float(current_atr) if current_atr is not None and not pd.isna(current_atr) else 0.0
        if atr_v <= 0:
            return orders

        hh_500 = self._row_value(row, "hh_500", float("nan"))
        ll_500 = self._row_value(row, "ll_500", float("nan"))
        ema_200 = self._row_value(row, "ema_200", float("nan"))
        ema_50 = self._row_value(row, "ema_50", float("nan"))
        rsi_14 = self._row_value(row, "rsi_14", float("nan"))
        bb_lower = self._row_value(row, "bb_lower", float("nan"))
        bb_mid = self._row_value(row, "bb_mid", float("nan"))
        vol_sma_20 = self._row_value(row, "vol_sma_20", float("nan"))
        volume = self._row_value(row, "volume", float("nan"))
        adx_v = float(adx) if adx is not None and not pd.isna(adx) else float("nan")

        # Strategy 1: Trend Breakout (TB)
        w_tb = float(allocations.get("TB", 0.0))
        if (
            w_tb >= 0.05
            and not pd.isna(hh_500)
            and not pd.isna(ll_500)
            and not pd.isna(ema_200)
            and not pd.isna(volume)
            and not pd.isna(vol_sma_20)
            and not pd.isna(adx_v)
            and close_px > hh_500
            and close_px > ema_200
            and volume > (vol_sma_20 * vol_mult)
            and adx_v > adx_threshold
        ):
            strategy_capital = float(current_capital) * w_tb
            sl_dist = atr_v * sl_mult_tb
            margin_data = calculate_margin_and_qty(
                capital=strategy_capital,
                risk_pct=0.02,
                entry_price=close_px,
                sl_dist=sl_dist,
            )
            if not bool(margin_data.get("rejected", True)):
                orders.append(
                    {
                        "strategy": "TB",
                        "type": "LONG",
                        "entry": close_px,
                        "sl": close_px - sl_dist,
                        "tp": float("inf"),
                        "qty": float(margin_data["qty"]),
                        "regime": current_regime,
                    }
                )
        if (
            w_tb >= 0.05
            and not pd.isna(hh_500)
            and not pd.isna(ll_500)
            and not pd.isna(ema_200)
            and not pd.isna(volume)
            and not pd.isna(vol_sma_20)
            and not pd.isna(adx_v)
            and close_px < ll_500
            and close_px < ema_200
            and volume > (vol_sma_20 * vol_mult)
            and adx_v > adx_threshold
        ):
            strategy_capital = float(current_capital) * w_tb
            sl_dist = atr_v * sl_mult_tb
            margin_data = calculate_margin_and_qty(
                capital=strategy_capital,
                risk_pct=0.02,
                entry_price=close_px,
                sl_dist=sl_dist,
            )
            if not bool(margin_data.get("rejected", True)):
                orders.append(
                    {
                        "strategy": "TB",
                        "type": "SHORT",
                        "entry": close_px,
                        "sl": close_px + sl_dist,
                        "tp": float("-inf"),
                        "qty": float(margin_data["qty"]),
                        "regime": current_regime,
                    }
                )

        # Strategy 2: Mean Reversion (MR)
        w_mr = float(allocations.get("MR", 0.0))
        if (
            w_mr >= 0.05
            and not pd.isna(bb_lower)
            and not pd.isna(rsi_14)
            and close_px < bb_lower
            and rsi_14 < 30.0
        ):
            strategy_capital = float(current_capital) * w_mr
            sl_dist = atr_v * 2.0
            tp_dist = (bb_mid - close_px) if not pd.isna(bb_mid) else -1.0
            if tp_dist < 0:
                tp_dist = atr_v * 2.0
            margin_data = calculate_margin_and_qty(
                capital=strategy_capital,
                risk_pct=0.02,
                entry_price=close_px,
                sl_dist=sl_dist,
            )
            if not bool(margin_data.get("rejected", True)):
                orders.append(
                    {
                        "strategy": "MR",
                        "type": "LONG",
                        "entry": close_px,
                        "sl": close_px - sl_dist,
                        "tp": close_px + tp_dist,
                        "qty": float(margin_data["qty"]),
                        "regime": current_regime,
                    }
                )

        # Strategy 3: Price Action Scalp (PAS)
        w_pas = float(allocations.get("PAS", 0.0))
        pa_bull = self._row_bool(row, "is_bull_pinbar") or self._row_bool(row, "is_bull_engulfing")
        if (
            w_pas >= 0.05
            and pa_bull
            and not pd.isna(ema_50)
            and not pd.isna(volume)
            and not pd.isna(vol_sma_20)
            and close_px > ema_50
            and volume > (vol_sma_20 * vol_mult)
        ):
            strategy_capital = float(current_capital) * w_pas
            sl_dist = atr_v * sl_mult_pas
            tp_dist = atr_v * tp_mult_pas
            margin_data = calculate_margin_and_qty(
                capital=strategy_capital,
                risk_pct=0.02,
                entry_price=close_px,
                sl_dist=sl_dist,
            )
            if not bool(margin_data.get("rejected", True)):
                orders.append(
                    {
                        "strategy": "PAS",
                        "type": "LONG",
                        "entry": close_px,
                        "sl": close_px - sl_dist,
                        "tp": close_px + tp_dist,
                        "qty": float(margin_data["qty"]),
                        "regime": current_regime,
                    }
                )
        pa_bear = self._row_bool(row, "is_bear_pinbar") or self._row_bool(row, "is_bear_engulfing")
        if (
            w_pas >= 0.05
            and pa_bear
            and not pd.isna(ema_50)
            and not pd.isna(volume)
            and not pd.isna(vol_sma_20)
            and close_px < ema_50
            and volume > (vol_sma_20 * vol_mult)
        ):
            strategy_capital = float(current_capital) * w_pas
            sl_dist = atr_v * sl_mult_pas
            tp_dist = atr_v * tp_mult_pas
            margin_data = calculate_margin_and_qty(
                capital=strategy_capital,
                risk_pct=0.02,
                entry_price=close_px,
                sl_dist=sl_dist,
            )
            if not bool(margin_data.get("rejected", True)):
                orders.append(
                    {
                        "strategy": "PAS",
                        "type": "SHORT",
                        "entry": close_px,
                        "sl": close_px + sl_dist,
                        "tp": close_px - tp_dist,
                        "qty": float(margin_data["qty"]),
                        "regime": current_regime,
                    }
                )

        return orders


_ORC_Z = "_orc_z_slope"
_ORC_ATR_R = "_orc_atr_ratio"
_ORC_ADX = "_orc_adx"
_ORC_ADX_D = "_orc_adx_delta"
_ORC_ATR = "_orc_current_atr"


def attach_orchestrator_state_columns(df: pd.DataFrame, orch: MarketRegimeOrchestrator | None = None) -> pd.DataFrame:
    """Vectorized regime state columns; must match MarketRegimeOrchestrator.calculate_state_vector."""
    o = orch or MarketRegimeOrchestrator()
    ema = df["close"].ewm(span=o.ema_period, adjust=False).mean()
    slope_window = 5
    slope = (ema - ema.shift(slope_window)) / slope_window
    rolling_mean_slope = slope.rolling(window=o.z_window).mean()
    rolling_std_slope = slope.rolling(window=o.z_window).std()
    z_slope = (slope - rolling_mean_slope) / rolling_std_slope

    atr = ta.atr(df["high"], df["low"], df["close"], length=14)
    atr_short_ma = atr.rolling(window=o.atr_short).mean()
    atr_long_ma = atr.rolling(window=o.atr_long).mean()
    atr_ratio = atr_short_ma / atr_long_ma

    adx_df = ta.adx(df["high"], df["low"], df["close"], length=o.adx_len)
    adx_col = f"ADX_{o.adx_len}"
    if adx_col not in adx_df.columns:
        adx_candidates = [c for c in adx_df.columns if c.startswith("ADX_")]
        if not adx_candidates:
            raise ValueError("ADX column not found in pandas_ta output.")
        adx_col = adx_candidates[0]
    adx_s = adx_df[adx_col]
    adx_delta = adx_s - adx_s.shift(1)

    df[_ORC_Z] = z_slope
    df[_ORC_ATR_R] = atr_ratio
    df[_ORC_ADX] = adx_s
    df[_ORC_ADX_D] = adx_delta
    df[_ORC_ATR] = atr
    return df


def orchestrator_state_from_df_row(df: pd.DataFrame, row_index: int) -> dict[str, float] | None:
    """row_index: 0-based row in df (engine uses i = row_index + 1)."""
    if _ORC_Z not in df.columns:
        return None
    row = df.iloc[row_index]
    cols = (_ORC_Z, _ORC_ATR_R, _ORC_ADX, _ORC_ADX_D, _ORC_ATR)
    keys = ("z_slope", "atr_ratio", "adx", "adx_delta", "current_atr")
    out: dict[str, float] = {}
    try:
        for k, c in zip(keys, cols, strict=True):
            v = row[c]
            if pd.isna(v):
                return None
            out[k] = float(v)
    except (TypeError, ValueError, KeyError):
        return None
    return out

