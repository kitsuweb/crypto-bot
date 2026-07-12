from __future__ import annotations

import logging

import pandas as pd
import pandas_ta  # noqa: F401

from strategies.base import BaseStrategy, MarketData, StrategySignal, StrategySignalModel
from strategies.levels_analyzer import LevelsAnalyzer

logger = logging.getLogger(__name__)

MACD_LINE = "MACD_12_26_9"
MACD_SIGNAL = "MACDs_12_26_9"
MACD_HIST = "MACDh_12_26_9"
ADX_COL = "ADX_14"
HARD_TREND_ADX_FLOOR = 20.0


class SuperSignalStrategy(BaseStrategy):
    """15m MACD + ADX trend filter; 1h/4h EMA alignment as macro direction filter."""

    def __init__(
        self,
        name: str = "SuperSignal",
        weight: float = 1.8,
        adx_period: int = 14,
        adx_floor: float = 20.0,
        levels_window: int = 20,
        level_threshold_pct: float = 0.5,
        mfi_period: int = 14,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.adx_period = adx_period
        self.adx_floor = adx_floor
        self.levels_window = levels_window
        self.level_threshold_pct = level_threshold_pct
        self.mfi_period = mfi_period
        self._levels = LevelsAnalyzer()

    def _ema_aligned_bull(self, df: pd.DataFrame) -> bool:
        if len(df) < 25:
            return False
        ema9 = df.ta.ema(length=9)
        ema21 = df.ta.ema(length=21)
        if ema9 is None or ema21 is None:
            return False
        if pd.isna(ema9.iloc[-1]) or pd.isna(ema21.iloc[-1]):
            return False
        return float(ema9.iloc[-1]) > float(ema21.iloc[-1])

    def _ema_aligned_bear(self, df: pd.DataFrame) -> bool:
        if len(df) < 25:
            return False
        ema9 = df.ta.ema(length=9)
        ema21 = df.ta.ema(length=21)
        if ema9 is None or ema21 is None:
            return False
        if pd.isna(ema9.iloc[-1]) or pd.isna(ema21.iloc[-1]):
            return False
        return float(ema9.iloc[-1]) < float(ema21.iloc[-1])

    async def analyze(self, data: MarketData) -> StrategySignal:
        if isinstance(data, pd.DataFrame):
            logger.debug("%s: multi-timeframe dict required; holding.", self.name)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        df_15m = data.get("15m")
        df_1h = data.get("1h")
        df_4h = data.get("4h")
        if df_15m is None or df_1h is None or df_4h is None:
            logger.warning("%s: missing 15m/1h/4h data.", self.name)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        d15 = df_15m.dropna().copy()
        # Ichimoku / MACD need enough closed 15m bars (~52+ for spans).
        if len(d15) < 60:
            logger.warning(
                "%s: insufficient 15m history (got=%s).", self.name, len(d15)
            )
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        try:
            adx_df = d15.ta.adx(
                high=d15["high"],
                low=d15["low"],
                close=d15["close"],
                length=self.adx_period,
            )
            if adx_df is None or ADX_COL not in adx_df.columns:
                logger.warning("%s: ADX calculation failed.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            adx_last = adx_df[ADX_COL].iloc[-1]
            if pd.isna(adx_last):
                logger.warning("%s: ADX is NaN.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()
            adx_val = float(adx_last)
            trend_floor = max(float(self.adx_floor), HARD_TREND_ADX_FLOOR)
            if adx_val < trend_floor:
                logger.info(
                    "%s WAIT: ADX=%.2f < %.1f (hard anti-chop macro filter on 15m).",
                    self.name,
                    adx_val,
                    trend_floor,
                )
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()
            confidence = 0.88
            if adx_val > 70.0:
                confidence = 0.62
                logger.info(
                    "%s: ADX=%.2f > 70, reducing trend confidence due to overheating risk.",
                    self.name,
                    adx_val,
                )

            ichi_out = d15.ta.ichimoku(append=False)
            ichi_df = ichi_out[0] if isinstance(ichi_out, tuple) else ichi_out
            if (
                ichi_df is None
                or "ISA_9" not in ichi_df.columns
                or "ISB_26" not in ichi_df.columns
            ):
                logger.warning("%s: Ichimoku calculation failed.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            isa_s = ichi_df["ISA_9"]
            isb_s = ichi_df["ISB_26"]
            isa_v = isb_v = None
            for off in range(1, min(len(ichi_df), 120) + 1):
                a = isa_s.iloc[-off]
                b = isb_s.iloc[-off]
                if not pd.isna(a) and not pd.isna(b):
                    isa_v, isb_v = float(a), float(b)
                    break
            if isa_v is None:
                logger.info("%s HOLD: Ichimoku leading spans not ready.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            price_ichi = float(d15["close"].iloc[-1])
            span_hi = max(isa_v, isb_v)
            span_lo = min(isa_v, isb_v)
            if span_lo <= price_ichi <= span_hi:
                logger.info(
                    "%s HOLD: price inside Ichimoku cloud (span %.6g .. %.6g).",
                    self.name,
                    span_lo,
                    span_hi,
                )
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()
            above_cloud = price_ichi > span_hi
            below_cloud = price_ichi < span_lo

            macd_df = d15.ta.macd(
                close=d15["close"], fast=12, slow=26, signal=9, append=False
            )
            if macd_df is None or not all(
                c in macd_df.columns for c in (MACD_LINE, MACD_SIGNAL, MACD_HIST)
            ):
                logger.warning("%s: MACD calculation failed.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            for pos in (-2, -1):
                if pd.isna(macd_df[MACD_LINE].iloc[pos]) or pd.isna(
                    macd_df[MACD_SIGNAL].iloc[pos]
                ):
                    logger.info("%s HOLD: MACD not ready (NaN at bar).", self.name)
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            m_prev = float(macd_df[MACD_LINE].iloc[-2])
            m_now = float(macd_df[MACD_LINE].iloc[-1])
            s_prev = float(macd_df[MACD_SIGNAL].iloc[-2])
            s_now = float(macd_df[MACD_SIGNAL].iloc[-1])
            h_now = float(macd_df[MACD_HIST].iloc[-1])
            if pd.isna(h_now):
                h_now = 0.0

            bull_cross = m_prev <= s_prev and m_now > s_now and h_now > 0
            bear_cross = m_prev >= s_prev and m_now < s_now and h_now < 0

            if not bull_cross and not bear_cross:
                logger.info(
                    "%s HOLD: no MACD signal cross + histogram confirm.", self.name
                )
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            if bull_cross and below_cloud:
                logger.info(
                    "%s LONG rejected: Ichimoku — only SHORT allowed below cloud.",
                    self.name,
                )
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()
            if bear_cross and above_cloud:
                logger.info(
                    "%s SHORT rejected: Ichimoku — only LONG allowed above cloud.",
                    self.name,
                )
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            mfi_series = d15.ta.mfi(
                high=d15["high"],
                low=d15["low"],
                close=d15["close"],
                volume=d15["volume"],
                length=self.mfi_period,
            )
            if mfi_series is None or pd.isna(mfi_series.iloc[-1]):
                logger.info("%s HOLD: MFI(%s) not available.", self.name, self.mfi_period)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()
            mfi_val = float(mfi_series.iloc[-1])

            current_15m = float(d15["close"].iloc[-1])

            if bull_cross:
                if mfi_val <= 50:
                    logger.info(
                        "%s LONG rejected: MFI=%.2f (need >50 inflow).",
                        self.name,
                        mfi_val,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                if not (
                    self._ema_aligned_bull(df_1h) and self._ema_aligned_bull(df_4h)
                ):
                    logger.info(
                        "%s LONG rejected: 1h/4h EMA(9) must be above EMA(21).",
                        self.name,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                lv = self._levels.find_levels(df_1h, window=self.levels_window)
                near = self._levels.is_near_level(
                    current_15m, lv, self.level_threshold_pct
                )
                if near["block_long"]:
                    logger.info(
                        "%s LONG rejected: 15m price %.6g near 1h resistance "
                        "(within %.2f%% of a level above).",
                        self.name,
                        current_15m,
                        self.level_threshold_pct,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                logger.info(
                    "%s LONG | ADX=%.2f MFI=%.2f MACD cross up | 1h+4h EMA bull | 1h levels OK",
                    self.name,
                    adx_val,
                    mfi_val,
                )
                return StrategySignalModel(signal=1, confidence=confidence).to_dict()

            if bear_cross:
                if mfi_val >= 50:
                    logger.info(
                        "%s SHORT rejected: MFI=%.2f (need <50 outflow).",
                        self.name,
                        mfi_val,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                if not (
                    self._ema_aligned_bear(df_1h) and self._ema_aligned_bear(df_4h)
                ):
                    logger.info(
                        "%s SHORT rejected: 1h/4h EMA(9) must be below EMA(21).",
                        self.name,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                lv = self._levels.find_levels(df_1h, window=self.levels_window)
                near = self._levels.is_near_level(
                    current_15m, lv, self.level_threshold_pct
                )
                if near["block_short"]:
                    logger.info(
                        "%s SHORT rejected: 15m price %.6g near 1h support "
                        "(within %.2f%% of a level below).",
                        self.name,
                        current_15m,
                        self.level_threshold_pct,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                logger.info(
                    "%s SHORT | ADX=%.2f MFI=%.2f MACD cross down | 1h+4h EMA bear | 1h levels OK",
                    self.name,
                    adx_val,
                    mfi_val,
                )
                return StrategySignalModel(signal=-1, confidence=confidence).to_dict()

            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        except Exception:
            logger.exception("%s: analyze failed.", self.name)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
