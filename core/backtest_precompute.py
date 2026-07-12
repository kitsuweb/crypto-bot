"""
Предрасчёт индикаторов и быстрый ансамбль для бэктеста (без async/ta в цикле).
Уровни SuperSignal (LevelsAnalyzer) в быстром режиме пропускаются — небольшое
расхождение с live-стратегией ради скорости.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas_ta  # noqa: F401

logger = logging.getLogger(__name__)

# Порядок и веса как в main / run_annual_backtest
STRATEGY_WEIGHTS: dict[str, float] = {
    "MeanReversion": 1.2,
    "MeanReversionLinReg": 1.1,
    "TrendFollower": 1.0,
    "Breakout": 1.5,
    "VolatilityBreakout": 1.3,
    "SuperSignal": 1.8,
    "VWAPTrend": 1.0,
}
ENTRY_THRESHOLD = 0.8

MACD_LINE = "MACD_12_26_9"
MACD_SIGNAL = "MACDs_12_26_9"
MACD_HIST = "MACDh_12_26_9"
ADX_COL = "ADX_14"
KC_UPPER = "KCUe_20_2.0"
KC_LOWER = "KCLe_20_2.0"


@dataclass
class SymbolPrecompute:
    """Все ряды выровнены по индексу 15m (длина N). Карты в позиции 5m/1h/4h."""

    n: int
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    volume: np.ndarray
    rsi: np.ndarray
    ema9: np.ndarray
    ema21: np.ndarray
    vol_ma20: np.ndarray
    roll_high20: np.ndarray
    roll_low20: np.ndarray
    adx15: np.ndarray
    kc_upper: np.ndarray
    kc_lower: np.ndarray
    linreg_mid100: np.ndarray
    linreg_std100: np.ndarray
    vwap: np.ndarray
    i5: np.ndarray
    i1: np.ndarray
    i4: np.ndarray
    # 5m arrays (length M), indexed by j
    m5_close: np.ndarray
    adx5: np.ndarray
    mfi5: np.ndarray
    macd_m: np.ndarray
    macd_s: np.ndarray
    macd_h: np.ndarray
    span_hi5: np.ndarray
    span_lo5: np.ndarray
    in_cloud5: np.ndarray
    above_cloud5: np.ndarray
    below_cloud5: np.ndarray
    ema9_1h: np.ndarray
    ema21_1h: np.ndarray
    ema9_4h: np.ndarray
    ema21_4h: np.ndarray


def _nan_to_num(a: np.ndarray, nan: float = 0.0) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    np.nan_to_num(out, copy=False, nan=nan)
    return out


def _map_to_sub(
    base_idx: np.ndarray, sub_idx: np.ndarray
) -> np.ndarray:
    """Для каждого base_ts — индекс последнего sub-бара <= ts (-1 если нет)."""
    pos = np.searchsorted(sub_idx, base_idx, side="right") - 1
    return pos.astype(np.int64)


def _ichimoku_spans(
    isa: np.ndarray, isb: np.ndarray, max_lookback: int = 120
) -> tuple[np.ndarray, np.ndarray]:
    m = len(isa)
    span_hi = np.full(m, np.nan)
    span_lo = np.full(m, np.nan)
    for j in range(m):
        isa_v = np.nan
        isb_v = np.nan
        j0 = max(0, j - max_lookback + 1)
        for jj in range(j, j0 - 1, -1):
            if not np.isnan(isa[jj]) and not np.isnan(isb[jj]):
                isa_v, isb_v = isa[jj], isb[jj]
                break
        if not np.isnan(isa_v):
            span_hi[j] = max(isa_v, isb_v)
            span_lo[j] = min(isa_v, isb_v)
    return span_hi, span_lo


def _linreg_channel(close: np.ndarray, length: int = 100) -> tuple[np.ndarray, np.ndarray]:
    n = int(length)
    m = len(close)
    mid = np.full(m, np.nan, dtype=np.float64)
    std = np.full(m, np.nan, dtype=np.float64)
    if n <= 1 or m < n:
        return mid, std

    x = np.arange(n, dtype=np.float64)
    x_mean = float(x.mean())
    var_x = float(((x - x_mean) ** 2).sum())
    if var_x <= 0:
        return mid, std

    for i in range(n - 1, m):
        y = close[i - n + 1 : i + 1]
        if np.isnan(y).any():
            continue
        y_mean = float(y.mean())
        cov_xy = float(((x - x_mean) * (y - y_mean)).sum())
        slope = cov_xy / var_x
        intercept = y_mean - slope * x_mean
        line = intercept + slope * x
        resid = y - line
        mid[i] = float(line[-1])
        std[i] = float(np.std(resid, ddof=0))
    return mid, std


def build_symbol_precompute(
    base: pd.DataFrame,
    f5: pd.DataFrame,
    f1h: pd.DataFrame,
    f4h: pd.DataFrame,
) -> SymbolPrecompute:
    base = base.sort_index()
    f5 = f5.sort_index()
    f1h = f1h.sort_index()
    f4h = f4h.sort_index()

    N = len(base)
    b_ns = base.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    work15 = base.copy()
    work15.ta.rsi(length=14, append=True)
    rsi_col = [c for c in work15.columns if c.startswith("RSI")][0]
    work15.ta.ema(length=9, append=True)
    work15.ta.ema(length=21, append=True)
    e9_col = [c for c in work15.columns if c.startswith("EMA_9")][0]
    e21_col = [c for c in work15.columns if c.startswith("EMA_21")][0]
    work15.ta.kc(length=20, scalar=2.0, append=True)
    ucol = KC_UPPER if KC_UPPER in work15.columns else "KCUe_20_2.0"
    lcol = KC_LOWER if KC_LOWER in work15.columns else "KCLe_20_2.0"
    adx15_df = work15.ta.adx(
        high=work15["high"],
        low=work15["low"],
        close=work15["close"],
        length=14,
    )
    adx15 = (
        adx15_df[ADX_COL].values.astype(np.float64)
        if adx15_df is not None and ADX_COL in adx15_df.columns
        else np.full(N, np.nan)
    )

    vol_ma20 = work15["volume"].rolling(20).mean().values.astype(np.float64)
    roll_high20 = work15["high"].rolling(20).max().values.astype(np.float64)
    roll_low20 = work15["low"].rolling(20).min().values.astype(np.float64)
    close15 = work15["close"].values.astype(np.float64)
    linreg_mid100, linreg_std100 = _linreg_channel(close15, length=100)
    typical15 = (
        work15["high"].values.astype(np.float64)
        + work15["low"].values.astype(np.float64)
        + close15
    ) / 3.0
    volume15 = work15["volume"].values.astype(np.float64)
    cvol15 = np.cumsum(volume15)
    cpv15 = np.cumsum(typical15 * volume15)
    vwap15 = np.where(cvol15 > 0, cpv15 / cvol15, np.nan)

    i5 = _map_to_sub(b_ns, f5.index.to_numpy(dtype="datetime64[ns]").astype(np.int64))
    i1 = _map_to_sub(b_ns, f1h.index.to_numpy(dtype="datetime64[ns]").astype(np.int64))
    i4 = _map_to_sub(b_ns, f4h.index.to_numpy(dtype="datetime64[ns]").astype(np.int64))

    M = len(f5)
    w5 = f5.copy()
    adx5_df = w5.ta.adx(
        high=w5["high"], low=w5["low"], close=w5["close"], length=14
    )
    adx5 = (
        adx5_df[ADX_COL].values.astype(np.float64)
        if adx5_df is not None and ADX_COL in adx5_df.columns
        else np.full(M, np.nan)
    )
    mfi5_s = w5.ta.mfi(
        high=w5["high"],
        low=w5["low"],
        close=w5["close"],
        volume=w5["volume"],
        length=14,
    )
    mfi5 = (
        mfi5_s.values.astype(np.float64)
        if mfi5_s is not None
        else np.full(M, np.nan)
    )
    macd_df = w5.ta.macd(close=w5["close"], fast=12, slow=26, signal=9, append=False)
    if macd_df is None or MACD_LINE not in macd_df.columns:
        macd_m = np.full(M, np.nan)
        macd_s = np.full(M, np.nan)
        macd_h = np.full(M, np.nan)
    else:
        macd_m = macd_df[MACD_LINE].values.astype(np.float64)
        macd_s = macd_df[MACD_SIGNAL].values.astype(np.float64)
        macd_h = macd_df[MACD_HIST].values.astype(np.float64)

    ichi_out = w5.ta.ichimoku(append=False)
    ichi_df = ichi_out[0] if isinstance(ichi_out, tuple) else ichi_out
    if ichi_df is None or "ISA_9" not in ichi_df.columns:
        isa = np.full(M, np.nan)
        isb = np.full(M, np.nan)
    else:
        isa = ichi_df["ISA_9"].values.astype(np.float64)
        isb = ichi_df["ISB_26"].values.astype(np.float64)
    close5 = w5["close"].values.astype(np.float64)
    span_hi5, span_lo5 = _ichimoku_spans(isa, isb)
    valid = ~np.isnan(span_hi5) & ~np.isnan(span_lo5)
    in_cloud5 = (close5 >= span_lo5) & (close5 <= span_hi5) & valid
    above_cloud5 = (close5 > span_hi5) & valid
    below_cloud5 = (close5 < span_lo5) & valid

    h1 = f1h.copy()
    h1.ta.ema(length=9, append=True)
    h1.ta.ema(length=21, append=True)
    e9_1 = [c for c in h1.columns if c.startswith("EMA_9")][0]
    e21_1 = [c for c in h1.columns if c.startswith("EMA_21")][0]
    ema9_1h = h1[e9_1].values.astype(np.float64)
    ema21_1h = h1[e21_1].values.astype(np.float64)

    h4 = f4h.copy()
    h4.ta.ema(length=9, append=True)
    h4.ta.ema(length=21, append=True)
    e9_4 = [c for c in h4.columns if c.startswith("EMA_9")][0]
    e21_4 = [c for c in h4.columns if c.startswith("EMA_21")][0]
    ema9_4h = h4[e9_4].values.astype(np.float64)
    ema21_4h = h4[e21_4].values.astype(np.float64)

    return SymbolPrecompute(
        n=N,
        close=work15["close"].values.astype(np.float64),
        high=work15["high"].values.astype(np.float64),
        low=work15["low"].values.astype(np.float64),
        volume=work15["volume"].values.astype(np.float64),
        rsi=work15[rsi_col].values.astype(np.float64),
        ema9=work15[e9_col].values.astype(np.float64),
        ema21=work15[e21_col].values.astype(np.float64),
        vol_ma20=vol_ma20,
        roll_high20=roll_high20,
        roll_low20=roll_low20,
        adx15=adx15,
        kc_upper=work15[ucol].values.astype(np.float64),
        kc_lower=work15[lcol].values.astype(np.float64),
        linreg_mid100=linreg_mid100,
        linreg_std100=linreg_std100,
        vwap=vwap15,
        i5=i5,
        i1=i1,
        i4=i4,
        m5_close=close5,
        adx5=adx5,
        mfi5=mfi5,
        macd_m=macd_m,
        macd_s=macd_s,
        macd_h=macd_h,
        span_hi5=span_hi5,
        span_lo5=span_lo5,
        in_cloud5=in_cloud5,
        above_cloud5=above_cloud5,
        below_cloud5=below_cloud5,
        ema9_1h=ema9_1h,
        ema21_1h=ema21_1h,
        ema9_4h=ema9_4h,
        ema21_4h=ema21_4h,
    )


def combined_signal_at_k(pc: SymbolPrecompute, k15: int) -> tuple[float, int]:
    """
    k15 — индекс последней включённой 15m-свечи (0..N-1).
    Возвращает (total_score, final_signal).
    """
    if k15 < 0 or k15 >= pc.n:
        return 0.0, 0

    total = 0.0

    # --- MeanReversion (15m) ---
    w = STRATEGY_WEIGHTS["MeanReversion"]
    sig, conf = 0, 0.0
    if k15 >= 30:
        rsi = pc.rsi[k15]
        if not np.isnan(rsi):
            v = pc.volume[k15]
            vm = pc.vol_ma20[k15]
            vol_ok = not np.isnan(vm) and vm > 0 and v > vm * 1.2
            if rsi < 30 and vol_ok:
                sig, conf = 1, 0.85
            elif rsi > 70 and vol_ok:
                sig, conf = -1, 0.85
    total += sig * conf * w

    # --- TrendFollower (15m) ---
    w = STRATEGY_WEIGHTS["TrendFollower"]
    sig, conf = 0, 0.0
    if k15 >= 22:
        cf, cs = pc.ema9[k15], pc.ema21[k15]
        pf, ps = pc.ema9[k15 - 1], pc.ema21[k15 - 1]
        if not any(np.isnan([cf, cs, pf, ps])):
            v = pc.volume[k15]
            vm = pc.vol_ma20[k15]
            vol_ok = not np.isnan(vm) and vm > 0 and v > vm * 1.2
            if pf <= ps and cf > cs and vol_ok:
                sig, conf = 1, 0.96
            elif pf >= ps and cf < cs and vol_ok:
                sig, conf = -1, 0.96
    total += sig * conf * w

    # --- MeanReversionLinReg (15m linreg channel + RSI) ---
    w = STRATEGY_WEIGHTS["MeanReversionLinReg"]
    sig, conf = 0, 0.0
    if k15 >= 100:
        mid = pc.linreg_mid100[k15]
        std = pc.linreg_std100[k15]
        rsi = pc.rsi[k15]
        cl = pc.close[k15]
        if not any(np.isnan([mid, std, rsi, cl])) and std > 0:
            upper = mid + 2.0 * std
            lower = mid - 2.0 * std
            if cl <= lower and rsi < 30:
                sig, conf = 1, 0.9
            elif cl >= upper and rsi > 70:
                sig, conf = -1, 0.9
    total += sig * conf * w

    # --- Breakout (15m) ---
    w = STRATEGY_WEIGHTS["Breakout"]
    sig, conf = 0, 0.0
    if k15 >= 19:
        hi, lo, cl = pc.roll_high20[k15], pc.roll_low20[k15], pc.close[k15]
        v = pc.volume[k15]
        vm = pc.vol_ma20[k15]
        vol_ok = not np.isnan(vm) and vm > 0 and v > vm * 1.05
        if not np.isnan(hi) and not np.isnan(lo) and vol_ok:
            if cl >= hi:
                sig, conf = 1, 0.85
            elif cl <= lo:
                sig, conf = -1, 0.85
    total += sig * conf * w

    # --- VWAPTrend (подтверждающий фильтр) ---
    w = STRATEGY_WEIGHTS["VWAPTrend"]
    sig, conf = 0, 0.0
    if k15 >= 20:
        vw = pc.vwap[k15]
        cl = pc.close[k15]
        v = pc.volume[k15]
        vm = pc.vol_ma20[k15]
        vol_ok = not np.isnan(vm) and vm > 0 and v > vm
        if not np.isnan(vw) and not np.isnan(cl) and vol_ok:
            if cl > vw:
                sig, conf = 1, 0.2
            elif cl < vw:
                sig, conf = -1, 0.2
    total += sig * conf * w

    # --- VolatilityBreakout (15m KC + ADX) ---
    w = STRATEGY_WEIGHTS["VolatilityBreakout"]
    sig, conf = 0, 0.0
    if k15 >= 50:
        adx = pc.adx15[k15]
        up, lo, cl = pc.kc_upper[k15], pc.kc_lower[k15], pc.close[k15]
        if not any(np.isnan([adx, up, lo, cl])) and adx > 25:
            if cl > up:
                sig, conf = 1, 0.82
            elif cl < lo:
                sig, conf = -1, 0.82
    total += sig * conf * w

    # --- SuperSignal (5m + 1h/4h EMA); уровни 1h пропущены (скорость) ---
    w = STRATEGY_WEIGHTS["SuperSignal"]
    sig, conf = 0, 0.0
    j5 = int(pc.i5[k15])
    j1 = int(pc.i1[k15])
    j4 = int(pc.i4[k15])
    if j5 >= 50 and j1 >= 0 and j4 >= 0:
        adx = pc.adx5[j5]
        if not np.isnan(adx) and adx >= 20:
            cbase = 0.88 if adx <= 70 else 0.62
            m0, m1 = pc.macd_m[j5], pc.macd_m[j5 - 1]
            s0, s1 = pc.macd_s[j5], pc.macd_s[j5 - 1]
            h0 = pc.macd_h[j5]
            if np.isnan(h0):
                h0 = 0.0
            if not any(np.isnan([m0, m1, s0, s1])):
                bull = m1 <= s1 and m0 > s0 and h0 > 0
                bear = m1 >= s1 and m0 < s0 and h0 < 0
                n1h, n4h = len(pc.ema9_1h), len(pc.ema9_4h)
                e1b = j1 < n1h and pc.ema9_1h[j1] > pc.ema21_1h[j1]
                e4b = j4 < n4h and pc.ema9_4h[j4] > pc.ema21_4h[j4]
                e1s = j1 < n1h and pc.ema9_1h[j1] < pc.ema21_1h[j1]
                e4s = j4 < n4h and pc.ema9_4h[j4] < pc.ema21_4h[j4]
                mfi = pc.mfi5[j5]
                if pc.in_cloud5[j5] or np.isnan(mfi):
                    pass
                elif bull:
                    if not pc.below_cloud5[j5] and mfi > 50 and e1b and e4b:
                        sig, conf = 1, cbase
                elif bear:
                    if not pc.above_cloud5[j5] and mfi < 50 and e1s and e4s:
                        sig, conf = -1, cbase
    total += sig * conf * w

    if total >= ENTRY_THRESHOLD:
        fs = 1
    elif total <= -ENTRY_THRESHOLD:
        fs = -1
    else:
        fs = 0
    return float(total), fs
