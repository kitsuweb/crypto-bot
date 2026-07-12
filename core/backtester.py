from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from core.orchestrator import StrategyOrchestrator
from strategies.base import BaseStrategy


@dataclass
class BacktestTrade:
    side: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    pnl_usdt: float
    pnl_pct: float
    reason: str


class BacktestEngine:
    def __init__(
        self,
        fee_rate: float = 0.0006,
        trailing_percent: float = 0.01,
        break_even_trigger_pct: float = 10.0,
        emergency_loss_pct: float = -5.0,
    ) -> None:
        self.fee_rate = fee_rate
        self.trailing_percent = trailing_percent
        self.break_even_trigger_pct = break_even_trigger_pct
        self.emergency_loss_pct = emergency_loss_pct

    async def run(
        self,
        df: pd.DataFrame | dict[str, pd.DataFrame],
        strategies: list[BaseStrategy],
        initial_balance: float = 1000.0,
    ) -> dict[str, Any]:
        data_map = self._normalize_data(df)
        orchestrator = StrategyOrchestrator(strategies=strategies, entry_threshold=0.8)
        base = data_map["5m"] if "5m" in data_map else next(iter(data_map.values()))

        balance = float(initial_balance)
        equity_curve: list[float] = [balance]
        trades: list[BacktestTrade] = []
        position: dict[str, Any] | None = None

        for i in range(60, len(base)):
            ts = base.index[i]
            candle = base.iloc[i]
            market_slice = self._slice_upto(data_map, ts)
            report = await orchestrator.get_combined_signal(market_slice)
            signal = int(report["final_signal"])
            score = float(report["total_score"])

            if position is not None:
                self._update_dynamic_stops(position, candle, self.trailing_percent)
                close_px, close_reason = self._check_exit(
                    position=position,
                    candle=candle,
                    score=score,
                    ts=ts,
                    break_even_trigger_pct=self.break_even_trigger_pct,
                    emergency_loss_pct=self.emergency_loss_pct,
                )
                if close_px is not None:
                    trade = self._close_position(
                        position=position,
                        exit_time=ts,
                        exit_price=close_px,
                        reason=close_reason,
                        fee_rate=self.fee_rate,
                    )
                    balance += trade.pnl_usdt
                    trades.append(trade)
                    position = None

            if position is None and signal in (1, -1):
                side = "long" if signal == 1 else "short"
                entry_price = float(candle["close"])
                qty = balance / entry_price if entry_price > 0 else 0.0
                if qty > 0:
                    stop = (
                        entry_price * 0.99
                        if side == "long"
                        else entry_price * 1.01
                    )
                    position = {
                        "side": side,
                        "entry_time": ts,
                        "entry_price": entry_price,
                        "qty": qty,
                        "stop_price": stop,
                        "peak": entry_price,
                        "trough": entry_price,
                        "be_done": False,
                    }

            equity_curve.append(
                self._mark_to_market(
                    balance, position, float(candle["close"]), self.fee_rate
                )
            )

        if position is not None:
            last_ts = base.index[-1]
            last_px = float(base.iloc[-1]["close"])
            trade = self._close_position(
                position=position,
                exit_time=last_ts,
                exit_price=last_px,
                reason="end_of_data",
                fee_rate=self.fee_rate,
            )
            balance += trade.pnl_usdt
            trades.append(trade)
            equity_curve.append(balance)

        return self._build_report(initial_balance, balance, trades, equity_curve)

    @staticmethod
    def _normalize_data(df: pd.DataFrame | dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        if isinstance(df, pd.DataFrame):
            return {"5m": df.copy()}
        out: dict[str, pd.DataFrame] = {}
        for tf, frame in df.items():
            if frame is None or frame.empty:
                continue
            out[tf] = frame.sort_index().copy()
        if not out:
            raise ValueError("No data provided for backtest.")
        return out

    @staticmethod
    def _slice_upto(data: dict[str, pd.DataFrame], ts: pd.Timestamp) -> dict[str, pd.DataFrame]:
        return {tf: frame.loc[:ts].copy() for tf, frame in data.items()}

    @staticmethod
    def _mark_to_market(
        balance: float,
        position: dict[str, Any] | None,
        price: float,
        fee_rate: float,
    ) -> float:
        if position is None:
            return balance
        entry = float(position["entry_price"])
        qty = float(position["qty"])
        side = position["side"]
        gross = (price - entry) * qty if side == "long" else (entry - price) * qty
        fees = (entry * qty + price * qty) * fee_rate
        return balance + (gross - fees)

    def _update_dynamic_stops(
        self, position: dict[str, Any], candle: pd.Series, trailing_percent: float
    ) -> None:
        side = position["side"]
        high = float(candle["high"])
        low = float(candle["low"])
        entry = float(position["entry_price"])
        stop_price = float(position["stop_price"])

        if side == "long":
            position["peak"] = max(float(position["peak"]), high)
            trail_stop = float(position["peak"]) * (1.0 - trailing_percent)
            position["stop_price"] = max(stop_price, trail_stop)
        else:
            position["trough"] = min(float(position["trough"]), low)
            trail_stop = float(position["trough"]) * (1.0 + trailing_percent)
            position["stop_price"] = min(stop_price, trail_stop)

        mark = float(candle["close"])
        pnl_pct = (
            ((mark - entry) / entry) * 100.0
            if side == "long"
            else ((entry - mark) / entry) * 100.0
        )
        if pnl_pct >= self.break_even_trigger_pct and not bool(position["be_done"]):
            be_price = entry * 1.001 if side == "long" else entry * 0.999
            if side == "long":
                position["stop_price"] = max(float(position["stop_price"]), be_price)
            else:
                position["stop_price"] = min(float(position["stop_price"]), be_price)
            position["be_done"] = True

    @staticmethod
    def _check_exit(
        position: dict[str, Any],
        candle: pd.Series,
        score: float,
        ts: pd.Timestamp,
        break_even_trigger_pct: float,
        emergency_loss_pct: float,
    ) -> tuple[float | None, str]:
        del ts
        side = position["side"]
        stop_price = float(position["stop_price"])
        low = float(candle["low"])
        high = float(candle["high"])
        close = float(candle["close"])
        entry = float(position["entry_price"])

        if side == "long" and low <= stop_price:
            return stop_price, "stop_or_trailing"
        if side == "short" and high >= stop_price:
            return stop_price, "stop_or_trailing"

        pnl_pct = (
            ((close - entry) / entry) * 100.0
            if side == "long"
            else ((entry - close) / entry) * 100.0
        )
        opposing = (side == "long" and score < 0) or (side == "short" and score > 0)
        if pnl_pct > break_even_trigger_pct and opposing:
            return close, "smart_exit_profit_reversal"
        if pnl_pct < emergency_loss_pct and opposing:
            return close, "smart_exit_loss_reversal"
        return None, ""

    @staticmethod
    def _close_position(
        position: dict[str, Any],
        exit_time: pd.Timestamp,
        exit_price: float,
        reason: str,
        fee_rate: float,
    ) -> BacktestTrade:
        side = position["side"]
        entry = float(position["entry_price"])
        qty = float(position["qty"])
        gross = (exit_price - entry) * qty if side == "long" else (entry - exit_price) * qty
        fees = (entry * qty + exit_price * qty) * fee_rate
        pnl_usdt = gross - fees
        pnl_pct = (pnl_usdt / (entry * qty)) * 100.0 if entry * qty > 0 else 0.0
        return BacktestTrade(
            side=side,
            entry_time=position["entry_time"],
            exit_time=exit_time,
            entry_price=entry,
            exit_price=exit_price,
            pnl_usdt=pnl_usdt,
            pnl_pct=pnl_pct,
            reason=reason,
        )

    @staticmethod
    def _build_report(
        initial_balance: float,
        final_balance: float,
        trades: list[BacktestTrade],
        equity_curve: list[float],
    ) -> dict[str, Any]:
        total = len(trades)
        wins = sum(1 for t in trades if t.pnl_usdt > 0)
        win_rate = (wins / total) * 100.0 if total else 0.0

        peak = equity_curve[0] if equity_curve else initial_balance
        max_dd = 0.0
        for val in equity_curve:
            peak = max(peak, val)
            if peak > 0:
                dd = ((peak - val) / peak) * 100.0
                max_dd = max(max_dd, dd)

        return {
            "initial_balance": initial_balance,
            "final_balance": final_balance,
            "total_trades": total,
            "winning_trades": wins,
            "win_rate_pct": win_rate,
            "max_drawdown_pct": max_dd,
            "trades": [t.__dict__ for t in trades],
        }
