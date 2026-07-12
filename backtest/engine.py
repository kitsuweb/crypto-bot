from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from backtest.strategies import MarketRegimeOrchestrator, orchestrator_state_from_df_row


class PositionManager:
    def __init__(self, initial_capital: float) -> None:
        self.capital = float(initial_capital)
        self.open_positions: list[dict[str, Any]] = []
        self.trade_history: list[dict[str, Any]] = []

    def process_candle(self, row: Any) -> None:
        low = float(getattr(row, "low", 0.0))
        high = float(getattr(row, "high", 0.0))
        candle_time = getattr(row, "time", None)

        survivors: list[dict[str, Any]] = []
        for pos in self.open_positions:
            strategy = str(pos.get("strategy", ""))
            side = str(pos.get("type", "LONG")).upper()
            pos["highest_seen"] = max(float(pos.get("highest_seen", pos["entry"])), high)
            pos["lowest_seen"] = min(float(pos.get("lowest_seen", pos["entry"])), low)

            if side == "SHORT":
                if strategy == "PAS":
                    if high >= float(pos["sl"]):
                        pnl = float(pos["qty"]) * (float(pos["entry"]) - float(pos["sl"]))
                        self.capital += pnl
                        self.trade_history.append(
                            {
                                "time": candle_time,
                                "strategy": pos["strategy"],
                                "type": "SL",
                                "entry": float(pos["entry"]),
                                "exit": float(pos["sl"]),
                                "qty": float(pos["qty"]),
                                "pnl": float(pnl),
                                "capital": float(self.capital),
                            }
                        )
                    elif low <= float(pos["tp"]):
                        pnl = float(pos["qty"]) * (float(pos["entry"]) - float(pos["tp"]))
                        self.capital += pnl
                        self.trade_history.append(
                            {
                                "time": candle_time,
                                "strategy": pos["strategy"],
                                "type": "TP",
                                "entry": float(pos["entry"]),
                                "exit": float(pos["tp"]),
                                "qty": float(pos["qty"]),
                                "pnl": float(pnl),
                                "capital": float(self.capital),
                            }
                        )
                    else:
                        survivors.append(pos)
                    continue

                if strategy == "TB":
                    if float(pos["lowest_seen"]) <= (
                        float(pos["entry"]) - (float(pos["risk_distance"]) * 2.0)
                    ):
                        new_sl = float(pos["lowest_seen"]) + (float(pos["risk_distance"]) * 1.5)
                        if new_sl < float(pos["sl"]):
                            pos["sl"] = new_sl

                    if high >= float(pos["sl"]):
                        pnl = float(pos["qty"]) * (float(pos["entry"]) - float(pos["sl"]))
                        self.capital += pnl
                        self.trade_history.append(
                            {
                                "time": candle_time,
                                "strategy": pos["strategy"],
                                "type": "SL",
                                "entry": float(pos["entry"]),
                                "exit": float(pos["sl"]),
                                "qty": float(pos["qty"]),
                                "pnl": float(pnl),
                                "capital": float(self.capital),
                            }
                        )
                    else:
                        survivors.append(pos)
                    continue

                if high >= float(pos["sl"]):
                    pnl = float(pos["qty"]) * (float(pos["entry"]) - float(pos["sl"]))
                    self.capital += pnl
                    self.trade_history.append(
                        {
                            "time": candle_time,
                            "strategy": pos["strategy"],
                            "type": "SL",
                            "entry": float(pos["entry"]),
                            "exit": float(pos["sl"]),
                            "qty": float(pos["qty"]),
                            "pnl": float(pnl),
                            "capital": float(self.capital),
                        }
                    )
                elif low <= float(pos["tp"]):
                    pnl = float(pos["qty"]) * (float(pos["entry"]) - float(pos["tp"]))
                    self.capital += pnl
                    self.trade_history.append(
                        {
                            "time": candle_time,
                            "strategy": pos["strategy"],
                            "type": "TP",
                            "entry": float(pos["entry"]),
                            "exit": float(pos["tp"]),
                            "qty": float(pos["qty"]),
                            "pnl": float(pnl),
                            "capital": float(self.capital),
                        }
                    )
                else:
                    survivors.append(pos)
                continue

            if strategy == "PAS":
                if low <= float(pos["sl"]):
                    pnl = float(pos["qty"]) * (float(pos["sl"]) - float(pos["entry"]))
                    self.capital += pnl
                    self.trade_history.append(
                        {
                            "time": candle_time,
                            "strategy": pos["strategy"],
                            "type": "SL",
                            "entry": float(pos["entry"]),
                            "exit": float(pos["sl"]),
                            "qty": float(pos["qty"]),
                            "pnl": float(pnl),
                            "capital": float(self.capital),
                        }
                    )
                elif high >= float(pos["tp"]):
                    pnl = float(pos["qty"]) * (float(pos["tp"]) - float(pos["entry"]))
                    self.capital += pnl
                    self.trade_history.append(
                        {
                            "time": candle_time,
                            "strategy": pos["strategy"],
                            "type": "TP",
                            "entry": float(pos["entry"]),
                            "exit": float(pos["tp"]),
                            "qty": float(pos["qty"]),
                            "pnl": float(pnl),
                            "capital": float(self.capital),
                        }
                    )
                else:
                    survivors.append(pos)
                continue

            if strategy == "TB":
                if float(pos["highest_seen"]) >= (
                    float(pos["entry"]) + (float(pos["risk_distance"]) * 2.0)
                ):
                    new_sl = float(pos["highest_seen"]) - (float(pos["risk_distance"]) * 1.5)
                    if new_sl > float(pos["sl"]):
                        pos["sl"] = new_sl

                if low <= float(pos["sl"]):
                    pnl = float(pos["qty"]) * (float(pos["sl"]) - float(pos["entry"]))
                    self.capital += pnl
                    self.trade_history.append(
                        {
                            "time": candle_time,
                            "strategy": pos["strategy"],
                            "type": "SL",
                            "entry": float(pos["entry"]),
                            "exit": float(pos["sl"]),
                            "qty": float(pos["qty"]),
                            "pnl": float(pnl),
                            "capital": float(self.capital),
                        }
                    )
                else:
                    survivors.append(pos)
                continue

            if low <= float(pos["sl"]):
                pnl = float(pos["qty"]) * (float(pos["sl"]) - float(pos["entry"]))
                self.capital += pnl
                self.trade_history.append(
                    {
                        "time": candle_time,
                        "strategy": pos["strategy"],
                        "type": "SL",
                        "entry": float(pos["entry"]),
                        "exit": float(pos["sl"]),
                        "qty": float(pos["qty"]),
                        "pnl": float(pnl),
                        "capital": float(self.capital),
                    }
                )
            elif high >= float(pos["tp"]):
                pnl = float(pos["qty"]) * (float(pos["tp"]) - float(pos["entry"]))
                self.capital += pnl
                self.trade_history.append(
                    {
                        "time": candle_time,
                        "strategy": pos["strategy"],
                        "type": "TP",
                        "entry": float(pos["entry"]),
                        "exit": float(pos["tp"]),
                        "qty": float(pos["qty"]),
                        "pnl": float(pnl),
                        "capital": float(self.capital),
                    }
                )
            else:
                survivors.append(pos)
        self.open_positions = survivors

    def add_orders(self, orders: list[dict[str, Any]], current_time: Any) -> None:
        open_strategies = {str(p.get("strategy", "")) for p in self.open_positions}
        for order in orders:
            strategy = str(order.get("strategy", ""))
            if strategy in open_strategies:
                continue
            pos = {
                "strategy": strategy,
                "type": str(order.get("type", "LONG")),
                "entry": float(order["entry"]),
                "sl": float(order["sl"]),
                "tp": float(order["tp"]),
                "qty": float(order["qty"]),
                "risk_distance": abs(float(order["entry"]) - float(order["sl"])),
                "highest_seen": float(order["entry"]),
                "lowest_seen": float(order["entry"]),
                "opened_at": current_time,
            }
            self.open_positions.append(pos)
            self.trade_history.append(
                {
                    "time": current_time,
                    "strategy": strategy,
                    "type": "ENTRY",
                    "entry": float(pos["entry"]),
                    "exit": None,
                    "qty": float(pos["qty"]),
                    "pnl": 0.0,
                    "capital": float(self.capital),
                }
            )
            open_strategies.add(strategy)


@dataclass
class BacktestEngine:
    min_history_bars: int = 550

    def run(
        self,
        df: pd.DataFrame,
        initial_capital: float = 1000.0,
        hyperparams: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Iterate candles, evaluate market regime/allocation dynamically, and
        return a regime trace DataFrame for downstream analytics.
        """
        if df is None or df.empty:
            return {
                "initial_capital": float(initial_capital),
                "final_capital": float(initial_capital),
                "regime_trace": pd.DataFrame(),
                "trade_history": [],
            }

        pm = PositionManager(initial_capital=initial_capital)
        orchestrator = MarketRegimeOrchestrator()
        regime_rows: list[dict[str, Any]] = []
        use_precomputed_state = "_orc_z_slope" in df.columns

        for i, row in enumerate(df.itertuples(index=False), start=1):
            pm.process_candle(row)

            if i < self.min_history_bars:
                candle_time = getattr(row, "time", i - 1)
                regime_rows.append(
                    {
                        "time": candle_time,
                        "regime": "WARMUP",
                        "w_TB": 0.0,
                        "w_MR": 0.0,
                        "w_PAS": 0.0,
                        "capital": pm.capital,
                        "orders_count": 0,
                        "orders": "",
                    }
                )
                continue

            try:
                if use_precomputed_state:
                    state = orchestrator_state_from_df_row(df, i - 1)
                    if state is None:
                        continue
                else:
                    history_slice = df.iloc[:i].copy()
                    state = orchestrator.calculate_state_vector(history_slice)
                regime = orchestrator.identify_market_regime(state)
                allocations = orchestrator.calculate_dynamic_allocation(regime)
            except Exception:
                # Skip bars where state vector is not yet reliable.
                continue

            current_atr = float(state.get("current_atr", 0.0))
            current_adx = float(state.get("adx", 0.0))
            orders = orchestrator.generate_signals(
                row=row,
                current_capital=pm.capital,
                current_regime=regime,
                allocations=allocations,
                current_atr=current_atr,
                adx=current_adx,
                hyperparams=hyperparams,
            )
            candle_time = getattr(row, "time", i - 1)
            pm.add_orders(orders, candle_time)

            regime_rows.append(
                {
                    "time": candle_time,
                    "regime": regime,
                    "w_TB": float(allocations["TB"]),
                    "w_MR": float(allocations["MR"]),
                    "w_PAS": float(allocations["PAS"]),
                    "capital": float(pm.capital),
                    "orders_count": len(orders),
                    "orders": repr(orders) if orders else "",
                }
            )

        regime_trace = pd.DataFrame(regime_rows)
        out_path = Path("data") / "regime_trace.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        regime_trace.to_csv(out_path, index=False)
        return {
            "initial_capital": float(initial_capital),
            "final_capital": float(pm.capital),
            "regime_trace": regime_trace,
            "trade_history": pm.trade_history,
        }

