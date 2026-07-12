from __future__ import annotations

import pandas as pd


class LevelsAnalyzer:
    """Price-level filter: pivots from highs/lows, proximity rules for long/short."""

    def find_levels(self, df: pd.DataFrame, window: int = 20) -> list[float]:
        if df is None or len(df) < window:
            return []

        work = df.dropna()
        if len(work) < window:
            return []

        half = max(1, window // 2)
        levels: list[float] = []

        for i in range(half, len(work) - half):
            seg_h = work["high"].iloc[i - half : i + half + 1]
            seg_l = work["low"].iloc[i - half : i + half + 1]
            hi = float(work["high"].iloc[i])
            lo = float(work["low"].iloc[i])
            if seg_h.argmax() == half:
                levels.append(hi)
            if seg_l.argmin() == half:
                levels.append(lo)

        if not levels:
            return []

        levels_sorted = sorted(set(round(x, 12) for x in levels))
        return levels_sorted

    def is_near_level(
        self,
        current_price: float,
        levels: list[float],
        threshold_pct: float = 0.5,
    ) -> dict[str, bool]:
        """
        block_long: price within threshold_pct of a resistance (level above).
        block_short: price within threshold_pct of a support (level below).
        """
        if current_price <= 0 or not levels:
            return {"block_long": False, "block_short": False}

        thr = threshold_pct / 100.0
        block_long = False
        block_short = False

        for lvl in levels:
            dist = abs(lvl - current_price) / current_price
            if dist > thr:
                continue
            if lvl > current_price:
                block_long = True
            elif lvl < current_price:
                block_short = True

        return {"block_long": block_long, "block_short": block_short}
