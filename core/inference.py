from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pandas_ta as ta

from backtest.strategies import (
    MarketRegimeOrchestrator,
    attach_orchestrator_state_columns,
    orchestrator_state_from_df_row,
)
from core.utils import detect_pa_signals


class SignalGenerator:
    """Generate live trade intents from latest market snapshot."""

    def __init__(self, config_path: str | Path = "configs/symbols_config.json") -> None:
        self.config_path = Path(config_path)
        self.orchestrator = MarketRegimeOrchestrator()
        self.default_params: dict[str, float] = {
            "adx_threshold": 22.0,
            "vol_mult": 1.2,
            "sl_mult_pas": 1.5,
            "tp_mult_pas": 5.0,
            "sl_mult_tb": 3.0,
        }
        self.configs: dict[str, dict[str, float]] = self._load_symbol_configs()

    def _load_symbol_configs(self) -> dict[str, dict[str, float]]:
        if not self.config_path.exists():
            return {}
        payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        symbols = payload.get("symbols", {})
        out: dict[str, dict[str, float]] = {}
        for symbol, cfg in symbols.items():
            hp = cfg.get("hyperparams", {}) if isinstance(cfg, dict) else {}
            if isinstance(hp, dict):
                out[str(symbol)] = {str(k): float(v) for k, v in hp.items()}
        return out

    @staticmethod
    def _prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
        x = df.copy()
        x.columns = [str(c).strip().lower() for c in x.columns]
        if "timestamp" in x.columns and "time" not in x.columns:
            x = x.rename(columns={"timestamp": "time"})

        for col in ("open", "high", "low", "close", "volume"):
            if col not in x.columns:
                raise ValueError(f"Missing required column: {col}")
            x[col] = pd.to_numeric(x[col], errors="coerce")
        if "time" in x.columns:
            x["time"] = pd.to_datetime(x["time"], utc=True, errors="coerce")
            x = x.dropna(subset=["time", "open", "high", "low", "close", "volume"]).copy()
            x = x.sort_values("time").reset_index(drop=True)
        else:
            x = x.dropna(subset=["open", "high", "low", "close", "volume"]).copy()
            x = x.reset_index(drop=True)

        x = detect_pa_signals(x)
        x["hh_500"] = x["high"].rolling(500).max().shift(1)
        x["ll_500"] = x["low"].rolling(500).min().shift(1)
        x["ema_200"] = ta.ema(x["close"], length=200)
        x["ema_50"] = ta.ema(x["close"], length=50)
        x["vol_sma_20"] = ta.sma(x["volume"], length=20)
        adx_df = ta.adx(x["high"], x["low"], x["close"], length=14)
        adx_col = next((c for c in adx_df.columns if c.startswith("ADX_")), None) if adx_df is not None else None
        if adx_col is not None:
            x["adx_14"] = adx_df[adx_col]

        # Needed by orchestrator internals even when strategy is disabled.
        x["rsi_14"] = ta.rsi(x["close"], length=14)
        bb = ta.bbands(x["close"], length=20, std=2)
        if bb is not None:
            bbl = next((c for c in bb.columns if c.startswith("BBL_")), None)
            bbm = next((c for c in bb.columns if c.startswith("BBM_")), None)
            if bbl:
                x["bb_lower"] = bb[bbl]
            if bbm:
                x["bb_mid"] = bb[bbm]

        # Adds ATR/ADX/Z-score state columns required for regime detection.
        attach_orchestrator_state_columns(x)
        return x

    def analyze_market(
        self,
        symbol: str,
        df: pd.DataFrame,
        current_capital: float,
    ) -> list[dict[str, Any]] | None:
        if df is None or df.empty or len(df) < 550:
            return None

        data = self._prepare_indicators(df)
        if len(data) < 550:
            return None

        row_idx = len(data) - 1
        state = orchestrator_state_from_df_row(data, row_idx)
        if state is None:
            return []

        regime = self.orchestrator.identify_market_regime(state)
        allocations = self.orchestrator.calculate_dynamic_allocation(regime)
        hyperparams = self.configs.get(symbol, self.default_params)

        row = data.iloc[row_idx]
        orders = self.orchestrator.generate_signals(
            row=row,
            current_capital=float(current_capital),
            current_regime=regime,
            allocations=allocations,
            current_atr=float(state["current_atr"]),
            adx=float(state["adx"]),
            hyperparams=hyperparams,
        )
        return orders if orders else []

