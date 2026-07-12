from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

from core.backtest_precompute import (
    SymbolPrecompute,
    build_symbol_precompute,
    combined_signal_at_k,
)
from core.orchestrator import StrategyOrchestrator
from core.risk_manager import RiskManager
from strategies.base import BaseStrategy


@dataclass
class SimTrade:
    side: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    pnl_usdt: float
    pnl_pct: float
    reason: str


class Backtester:
    _QUIET_LOGGER_NAMES = (
        "core.orchestrator",
        "strategies",
        "pandas_ta",
    )

    def __init__(
        self,
        initial_balance: float = 100.0,
        fee_rate: float = 0.001,
        atr_multiplier: float = 1.5,
        max_quote_per_trade: float = 100.0,
        max_quote_fraction_of_balance: float = 0.05,
        slip_market: float = 0.0005,
        slip_stop_extra: float = 0.001,
        max_directional_positions: int = 4,
        use_step_trailing: bool = False,
        step_levels: list[tuple[float, float, float]] | None = None,
        use_scale_out: bool = True,
        scale_out_r: float = 1.5,
        scale_out_amount: float = 0.5,
        use_dynamic_position_sizing: bool = False,
        fixed_risk_fraction: float = 0.02,
        entry_threshold: float = 0.8,
        use_btc_regime_filter: bool = False,
        max_open_trades: int = 5,
        dynamic_risk_base: float = 0.02,
        dynamic_risk_mid: float = 0.035,
        dynamic_risk_high: float = 0.05,
    ) -> None:
        self.initial_balance = float(initial_balance)
        self.fee_rate = float(fee_rate)
        self.atr_multiplier = float(atr_multiplier)
        self.max_quote_per_trade = float(max_quote_per_trade)
        self.max_quote_fraction_of_balance = float(max_quote_fraction_of_balance)
        self.slip_market = float(slip_market)
        self.slip_stop_extra = float(slip_stop_extra)
        self.max_directional_positions = int(max_directional_positions)
        self.use_step_trailing = bool(use_step_trailing)
        self.step_levels = sorted(
            step_levels or [(1.75, 1.5, 3.0), (2.2, 2.0, 4.0)],
            key=lambda x: x[0],
        )
        self.use_scale_out = bool(use_scale_out)
        self.scale_out_r = float(scale_out_r)
        self.scale_out_amount = max(0.0, min(float(scale_out_amount), 1.0))
        self.use_dynamic_position_sizing = bool(use_dynamic_position_sizing)
        self.fixed_risk_fraction = max(0.0, min(float(fixed_risk_fraction), 1.0))
        self.entry_threshold = float(entry_threshold)
        self.use_btc_regime_filter = bool(use_btc_regime_filter)
        self.max_open_trades = max(1, int(max_open_trades))
        self.dynamic_risk_base = max(0.0, min(float(dynamic_risk_base), 1.0))
        self.dynamic_risk_mid = max(0.0, min(float(dynamic_risk_mid), 1.0))
        self.dynamic_risk_high = max(0.0, min(float(dynamic_risk_high), 1.0))
        self._atr_helper = RiskManager(risk_per_trade_percent=1.0)
        self._log = logging.getLogger(__name__)

    def calculate_dynamic_risk(self, total_score: float, threshold: float) -> float:
        strength = abs(float(total_score))
        if strength <= float(threshold):
            return self.dynamic_risk_base
        if strength > 2.0:
            return self.dynamic_risk_high
        if strength > 1.2:
            return self.dynamic_risk_mid
        return self.dynamic_risk_base

    def _quote_allocation(self, balance: float, total_score: float = 0.0) -> float:
        if self.use_dynamic_position_sizing:
            risk_fraction = self.calculate_dynamic_risk(total_score, self.entry_threshold)
        else:
            risk_fraction = self.fixed_risk_fraction
        risk_fraction = max(0.0, min(float(risk_fraction), 1.0))
        risk_quote = balance * risk_fraction
        cap_quote = min(self.max_quote_per_trade, balance * self.max_quote_fraction_of_balance)
        return min(risk_quote, cap_quote)

    def _slip_entry(self, side: str, price: float) -> float:
        """Рыночный вход: ухудшение на slip_market."""
        if side == "long":
            return price * (1.0 + self.slip_market)
        return price * (1.0 - self.slip_market)

    def _slip_exit(self, side: str, price: float, reason: str) -> float:
        """Рыночный выход + доп. проскальзывание на стопе."""
        if side == "long":
            p = price * (1.0 - self.slip_market)
        else:
            p = price * (1.0 + self.slip_market)
        if reason == "stop_or_trailing":
            if side == "long":
                p *= 1.0 - self.slip_stop_extra
            else:
                p *= 1.0 + self.slip_stop_extra
        return p

    @classmethod
    @contextmanager
    def _quiet_strategy_logs(cls) -> Any:
        """Avoid per-bar INFO spam from orchestrator/strategies during backtest."""
        loggers = [logging.getLogger(name) for name in cls._QUIET_LOGGER_NAMES]
        saved = [(lg, lg.level) for lg in loggers]
        for lg in loggers:
            lg.setLevel(logging.WARNING)
        try:
            yield
        finally:
            for lg, prev in saved:
                lg.setLevel(prev)

    @staticmethod
    def _market_upto(
        base: pd.DataFrame,
        end_idx: int,
        full_5m: pd.DataFrame,
        full_1h: pd.DataFrame,
        full_4h: pd.DataFrame,
        daily_1d: pd.DataFrame,
    ) -> dict[str, pd.DataFrame]:
        """
        Data available after bar `end_idx` has closed (inclusive).
        15m: iloc[: end_idx + 1]; higher TF: timestamp <= base.index[end_idx].
        """
        if end_idx < 0 or end_idx >= len(base):
            raise IndexError("end_idx out of range for base OHLCV")
        m15 = base.iloc[: end_idx + 1].copy()
        cutoff = base.index[end_idx]
        return {
            "15m": m15,
            "5m": full_5m.loc[:cutoff].copy(),
            "1h": full_1h.loc[:cutoff].copy(),
            "4h": full_4h.loc[:cutoff].copy(),
            "1d": daily_1d.loc[:cutoff].copy(),
        }

    async def run_symbol(
        self,
        symbol: str,
        data_15m: pd.DataFrame,
        data_5m: pd.DataFrame,
        data_1h: pd.DataFrame,
        data_4h: pd.DataFrame,
        strategies: list[BaseStrategy],
        simulation_start_ts: pd.Timestamp | str | None = None,
        warmup_min_bars: int = 100,
        progress_every: int = 5000,
        directional_exposure: dict[str, int] | None = None,
        use_fast_precompute: bool = True,
    ) -> dict[str, Any]:
        base = data_15m.sort_index().copy()
        full_5m = data_5m.sort_index().copy()
        full_1h = data_1h.sort_index().copy()
        full_4h = data_4h.sort_index().copy()

        if len(base) < 200:
            raise ValueError(f"Not enough 15m candles for {symbol}: {len(base)}")

        daily_1d: pd.DataFrame | None = None
        if not use_fast_precompute:
            daily_1d = (
                full_4h.resample("1D")
                .agg(
                    {
                        "open": "first",
                        "high": "max",
                        "low": "min",
                        "close": "last",
                        "volume": "sum",
                    }
                )
                .dropna()
            )

        orchestrator: StrategyOrchestrator | None = None
        if not use_fast_precompute:
            orchestrator = StrategyOrchestrator(
                strategies=strategies, entry_threshold=self.entry_threshold
            )

        pc = (
            build_symbol_precompute(base, full_5m, full_1h, full_4h)
            if use_fast_precompute
            else None
        )
        balance = self.initial_balance
        equity_curve: list[float] = [balance]
        trades: list[SimTrade] = []
        pos: dict[str, Any] | None = None
        pending_signal = 0
        pending_score = 0.0

        if simulation_start_ts is not None:
            sim_ts = pd.Timestamp(simulation_start_ts)
            if sim_ts.tzinfo is None:
                sim_ts = sim_ts.tz_localize("UTC")
            else:
                sim_ts = sim_ts.tz_convert("UTC")
            first_sim = int(base.index.searchsorted(sim_ts))
            if first_sim < warmup_min_bars:
                self._log.warning(
                    "%s: до старта симуляции только %s баров 15m (желательно >= %s).",
                    symbol,
                    first_sim,
                    warmup_min_bars,
                )
            start_i = max(first_sim, warmup_min_bars)
        else:
            start_i = max(120, warmup_min_bars)
        if start_i >= len(base):
            raise ValueError(
                f"{symbol}: simulation start index {start_i} >= len {len(base)}"
            )
        total_steps = len(base) - start_i

        for i in range(start_i, len(base)):
            if pos is not None:
                pending_signal = 0

            current_step = i - start_i + 1
            if (
                progress_every > 0
                and (current_step % progress_every == 0 or current_step == total_steps)
            ):
                self._log.info(
                    "Символ %s: обработано %s/%s",
                    symbol,
                    current_step,
                    total_steps,
                )

            candle = base.iloc[i]

            # 1) Вход по open текущей свечи = «следующая» после сигнала на закрытии i-1
            if pos is None and pending_signal in (1, -1):
                want_long = pending_signal == 1
                blocked = False
                if directional_exposure is not None:
                    if want_long:
                        if directional_exposure.get("long", 0) >= self.max_directional_positions:
                            blocked = True
                    else:
                        if directional_exposure.get("short", 0) >= self.max_directional_positions:
                            blocked = True
                if blocked:
                    pending_signal = 0
                    pending_score = 0.0
                else:
                    side = "long" if want_long else "short"
                    entry_raw = float(candle["open"])
                    entry_px = self._slip_entry(side, entry_raw)
                    if use_fast_precompute:
                        atr_df = base.iloc[:i]
                    else:
                        assert daily_1d is not None
                        market_at_entry = self._market_upto(
                            base, i - 1, full_5m, full_1h, full_4h, daily_1d
                        )
                        atr_df = market_at_entry["15m"]
                    atr = self._atr_helper.calculate_atr_stop(
                        atr_df, self.atr_multiplier
                    )
                    if atr is None or atr <= 0:
                        atr = entry_px * 0.01
                    quote = self._quote_allocation(balance, pending_score)
                    qty = quote / entry_px if entry_px > 0 else 0.0
                    if qty > 0:
                        stop_loss, take_profit = self._init_sl_tp(side, entry_px, atr)
                        risk_r = abs(entry_px - stop_loss)
                        if not isfinite(risk_r) or risk_r <= 0:
                            risk_r = max(entry_px * 0.01, 1e-9)
                        pos = {
                            "side": side,
                            "entry_time": base.index[i],
                            "entry": entry_px,
                            "qty": qty,
                            "initial_qty": qty,
                            "stop": stop_loss,
                            "initial_stop": stop_loss,
                            "take_profit": take_profit,
                            "trail_anchor": entry_px,
                            "be_done": False,
                            "risk_r": risk_r,
                            "step_flags": set(),
                            "scaled_out": False,
                            "scale_out_realized_pnl": 0.0,
                        }
                        if directional_exposure is not None:
                            key = "long" if side == "long" else "short"
                            directional_exposure[key] = directional_exposure.get(key, 0) + 1
                    pending_signal = 0
                    pending_score = 0.0

            # 2) Сигнал на прошлом: данные только до закрытия i-1
            if use_fast_precompute:
                assert pc is not None
                score = float(combined_signal_at_k(pc, i - 1)[0])
            else:
                assert daily_1d is not None and orchestrator is not None
                market_for_exits = self._market_upto(
                    base, i - 1, full_5m, full_1h, full_4h, daily_1d
                )
                with self._quiet_strategy_logs():
                    report_exit = await orchestrator.get_combined_signal(
                        market_for_exits
                    )
                score = float(report_exit["total_score"])

            # 3) Сначала проверка выхода по уровню на начало свечи (без обновления
            #    трейлинга на этой же свече — иначе look-ahead внутри бара).
            if pos is not None:
                _ = self._try_scale_out(pos, candle)
                exit_raw, raw_reason = self._check_exit(pos, candle, score)
                if exit_raw is not None:
                    reason = raw_reason
                    if bool(pos.get("scaled_out")):
                        reason = f"scaled_out + {raw_reason}"
                    exit_filled = self._slip_exit(pos["side"], exit_raw, raw_reason)
                    trade = self._close_trade(
                        pos, base.index[i], exit_filled, reason
                    )
                    balance += trade.pnl_usdt
                    trades.append(trade)
                    if directional_exposure is not None:
                        key = "long" if pos["side"] == "long" else "short"
                        directional_exposure[key] = max(
                            0, directional_exposure.get(key, 1) - 1
                        )
                    pos = None
                    pending_signal = 0
                    pending_score = 0.0
                else:
                    if self.use_step_trailing:
                        self._update_step_trailing(pos, candle)
                    else:
                        self._update_stops(pos, candle)

            # 4) Сигнал на следующий вход: после закрытия свечи i (0..i включительно)
            if pos is None:
                if use_fast_precompute:
                    assert pc is not None
                    score_next, signal_next = combined_signal_at_k(pc, i)
                    pending_signal = int(signal_next)
                    pending_score = float(score_next)
                else:
                    assert daily_1d is not None and orchestrator is not None
                    market_for_next = self._market_upto(
                        base, i, full_5m, full_1h, full_4h, daily_1d
                    )
                    with self._quiet_strategy_logs():
                        report_next = await orchestrator.get_combined_signal(
                            market_for_next
                        )
                    pending_signal = int(report_next["final_signal"])
                    pending_score = float(report_next["total_score"])

            mark = float(candle["close"])
            equity_curve.append(self._equity(balance, pos, mark))

        if pos is not None:
            last_ts = base.index[-1]
            last_raw = float(base.iloc[-1]["close"])
            last_filled = self._slip_exit(pos["side"], last_raw, "end_of_data")
            trade = self._close_trade(pos, last_ts, last_filled, "end_of_data")
            balance += trade.pnl_usdt
            trades.append(trade)
            if directional_exposure is not None:
                key = "long" if pos["side"] == "long" else "short"
                directional_exposure[key] = max(0, directional_exposure.get(key, 1) - 1)
            equity_curve.append(balance)

        return self._report(symbol, trades, equity_curve, balance)

    def _unrealized_pnl(self, pos: dict[str, Any], mark: float) -> float:
        entry = float(pos["entry"])
        qty = float(pos["qty"])
        side = pos["side"]
        gross = (mark - entry) * qty if side == "long" else (entry - mark) * qty
        fees = (entry * qty + mark * qty) * self.fee_rate
        return gross - fees

    def _portfolio_equity(
        self,
        balance: float,
        positions: dict[str, dict[str, Any] | None],
        bases: dict[str, pd.DataFrame],
        ts: pd.Timestamp,
    ) -> float:
        eq = float(balance)
        for sym, p in positions.items():
            if p is None:
                continue
            row = bases[sym].loc[ts]
            mark = float(row["close"])
            eq += self._unrealized_pnl(p, mark)
        return eq

    @staticmethod
    def monthly_avg_pl_from_trades(trades: list[SimTrade]) -> float:
        if not trades:
            return 0.0
        by_month: dict[str, float] = {}
        for t in trades:
            et = t.exit_time
            if hasattr(et, "tz_convert") and et.tzinfo is not None:
                et = et.tz_convert("UTC")
            key = f"{et.year:04d}-{et.month:02d}"
            by_month[key] = by_month.get(key, 0.0) + t.pnl_usdt
        return sum(by_month.values()) / len(by_month)

    async def run_portfolio_year(
        self,
        bundles: dict[str, dict[str, pd.DataFrame]],
        strategies: list[BaseStrategy],
        simulation_start_ts: pd.Timestamp | str,
        warmup_min_bars: int = 200,
        progress_every: int = 5000,
        use_fast_precompute: bool = True,
    ) -> dict[str, Any]:
        """
        Один общий баланс, синхронные 15m-метки по всем символам (пересечение индексов),
        лимит одновременных LONG/SHORT по портфелю.
        """
        if not bundles:
            raise ValueError("bundles is empty")

        bases: dict[str, pd.DataFrame] = {}
        full: dict[str, dict[str, pd.DataFrame]] = {}
        for sym, dfs in bundles.items():
            bases[sym] = dfs["15m"].sort_index().copy()
            full[sym] = {
                "5m": dfs["5m"].sort_index().copy(),
                "1h": dfs["1h"].sort_index().copy(),
                "4h": dfs["4h"].sort_index().copy(),
            }

        common_idx = bases[next(iter(bases))].index
        for sym, b in bases.items():
            common_idx = common_idx.intersection(b.index)
        common_idx = common_idx.sort_values()
        self._log.info(
            "Портфель: пересечение 15m-индексов — %s баров, символов %s",
            len(common_idx),
            len(bases),
        )
        if len(common_idx) < warmup_min_bars + 50:
            raise ValueError(f"Insufficient aligned history: {len(common_idx)} bars")

        daily_1d: dict[str, pd.DataFrame] = {}
        if not use_fast_precompute:
            for sym in bases:
                daily_1d[sym] = (
                    full[sym]["4h"]
                    .resample("1D")
                    .agg(
                        {
                            "open": "first",
                            "high": "max",
                            "low": "min",
                            "close": "last",
                            "volume": "sum",
                        }
                    )
                    .dropna()
                )

        pcs: dict[str, SymbolPrecompute] = {}
        sym_i_at: dict[str, np.ndarray] = {}
        if use_fast_precompute:
            for sym in bases:
                pcs[sym] = build_symbol_precompute(
                    bases[sym], full[sym]["5m"], full[sym]["1h"], full[sym]["4h"]
                )
                sym_i_at[sym] = bases[sym].index.get_indexer(common_idx)

        btc_symbol = "BTC/USDT:USDT" if "BTC/USDT:USDT" in bases else None
        btc_regime = np.zeros(len(common_idx), dtype=np.int8)
        if self.use_btc_regime_filter and btc_symbol is not None:
            btc_4h = full[btc_symbol]["4h"].sort_index()
            if not btc_4h.empty:
                btc_close_4h = btc_4h["close"].astype(float)
                btc_ema_200_4h = btc_close_4h.ewm(span=200, adjust=False).mean()
                btc_close_at = btc_close_4h.reindex(common_idx, method="ffill")
                btc_ema_at = btc_ema_200_4h.reindex(common_idx, method="ffill")
                valid = (~btc_close_at.isna()) & (~btc_ema_at.isna())
                bull = (btc_close_at > btc_ema_at) & valid
                bear = (btc_close_at < btc_ema_at) & valid
                btc_regime[bull.to_numpy()] = 1
                btc_regime[bear.to_numpy()] = -1

        sim_ts = pd.Timestamp(simulation_start_ts)
        if sim_ts.tzinfo is None:
            sim_ts = sim_ts.tz_localize("UTC")
        else:
            sim_ts = sim_ts.tz_convert("UTC")
        first_sim = int(common_idx.searchsorted(sim_ts))
        start_gi = max(first_sim, warmup_min_bars)
        if start_gi >= len(common_idx):
            raise ValueError("simulation start beyond data")

        orchestrator: StrategyOrchestrator | None = None
        if not use_fast_precompute:
            orchestrator = StrategyOrchestrator(
                strategies=strategies, entry_threshold=self.entry_threshold
            )

        balance = float(self.initial_balance)
        positions: dict[str, dict[str, Any] | None] = {s: None for s in bases}
        pending: dict[str, int] = {s: 0 for s in bases}
        pending_scores: dict[str, float] = {s: 0.0 for s in bases}
        trades_by_symbol: dict[str, list[SimTrade]] = {s: [] for s in bases}
        equity_curve: list[float] = [balance]

        total_steps = len(common_idx) - start_gi
        gc_every = 20000

        for gi in range(start_gi, len(common_idx)):
            ts = common_idx[gi]
            step_num = gi - start_gi + 1
            if (
                progress_every > 0
                and (step_num % progress_every == 0 or step_num == total_steps)
            ):
                self._log.info(
                    "Портфель: обработано %s/%s (ts=%s)",
                    step_num,
                    total_steps,
                    ts,
                )

            for sym in sorted(bases.keys()):
                base = bases[sym]
                if use_fast_precompute:
                    iq = int(sym_i_at[sym][gi])
                    if iq < 0:
                        continue
                    i = iq
                else:
                    i = int(base.index.get_loc(ts))
                candle = base.iloc[i]
                f5, f1, f4 = full[sym]["5m"], full[sym]["1h"], full[sym]["4h"]
                pos = positions[sym]

                if pos is None and pending[sym] in (1, -1):
                    want_long = pending[sym] == 1
                    n_long, n_short = self._direction_counts(positions)
                    n_open = sum(1 for p in positions.values() if p is not None)
                    blocked = (
                        n_open >= self.max_open_trades
                        or (want_long and n_long >= self.max_directional_positions)
                        or (
                        not want_long and n_short >= self.max_directional_positions
                        )
                    )
                    if (
                        not blocked
                        and self.use_btc_regime_filter
                        and btc_symbol is not None
                        and sym != btc_symbol
                    ):
                        regime = int(btc_regime[gi])
                        if (regime > 0 and not want_long) or (regime < 0 and want_long):
                            blocked = True
                    if blocked:
                        pending[sym] = 0
                        pending_scores[sym] = 0.0
                    else:
                        side = "long" if want_long else "short"
                        entry_raw = float(candle["open"])
                        entry_px = self._slip_entry(side, entry_raw)
                        if use_fast_precompute:
                            atr_df = base.iloc[:i]
                        else:
                            d1 = daily_1d[sym]
                            market_at_entry = self._market_upto(
                                base, i - 1, f5, f1, f4, d1
                            )
                            atr_df = market_at_entry["15m"]
                        atr = self._atr_helper.calculate_atr_stop(
                            atr_df, self.atr_multiplier
                        )
                        if atr is None or atr <= 0:
                            atr = entry_px * 0.01
                        quote = self._quote_allocation(balance, pending_scores[sym])
                        qty = quote / entry_px if entry_px > 0 else 0.0
                        if qty > 0:
                            sl, tp = self._init_sl_tp(side, entry_px, atr)
                            risk_r = abs(entry_px - sl)
                            if not isfinite(risk_r) or risk_r <= 0:
                                risk_r = max(entry_px * 0.01, 1e-9)
                            positions[sym] = {
                                "side": side,
                                "entry_time": ts,
                                "entry": entry_px,
                                "qty": qty,
                                "initial_qty": qty,
                                "stop": sl,
                                "initial_stop": sl,
                                "take_profit": tp,
                                "trail_anchor": entry_px,
                                "be_done": False,
                                "risk_r": risk_r,
                                "step_flags": set(),
                                "scaled_out": False,
                                "scale_out_realized_pnl": 0.0,
                            }
                        pending[sym] = 0
                        pending_scores[sym] = 0.0

                pos = positions[sym]
                if use_fast_precompute:
                    score = float(combined_signal_at_k(pcs[sym], i - 1)[0])
                else:
                    d1 = daily_1d[sym]
                    assert orchestrator is not None
                    market_for_exits = self._market_upto(base, i - 1, f5, f1, f4, d1)
                    with self._quiet_strategy_logs():
                        report_exit = await orchestrator.get_combined_signal(
                            market_for_exits
                        )
                    score = float(report_exit["total_score"])

                if pos is not None:
                    _ = self._try_scale_out(pos, candle)
                    exit_raw, raw_reason = self._check_exit(pos, candle, score)
                    if exit_raw is not None:
                        reason = raw_reason
                        if bool(pos.get("scaled_out")):
                            reason = f"scaled_out + {raw_reason}"
                        exit_filled = self._slip_exit(pos["side"], exit_raw, raw_reason)
                        trade = self._close_trade(pos, ts, exit_filled, reason)
                        balance += trade.pnl_usdt
                        trades_by_symbol[sym].append(trade)
                        positions[sym] = None
                        pending[sym] = 0
                        pending_scores[sym] = 0.0
                    else:
                        if self.use_step_trailing:
                            self._update_step_trailing(pos, candle)
                        else:
                            self._update_stops(pos, candle)

                pos = positions[sym]
                if pos is None:
                    if use_fast_precompute:
                        score_next, signal_next = combined_signal_at_k(pcs[sym], i)
                        pending[sym] = int(signal_next)
                        pending_scores[sym] = float(score_next)
                    else:
                        d1 = daily_1d[sym]
                        assert orchestrator is not None
                        market_for_next = self._market_upto(base, i, f5, f1, f4, d1)
                        with self._quiet_strategy_logs():
                            report_next = await orchestrator.get_combined_signal(
                                market_for_next
                            )
                        pending[sym] = int(report_next["final_signal"])
                        pending_scores[sym] = float(report_next["total_score"])

            eq = self._portfolio_equity(balance, positions, bases, ts)
            equity_curve.append(eq)

            if gc_every > 0 and step_num % gc_every == 0:
                gc.collect()

        for sym in sorted(bases.keys()):
            pos = positions[sym]
            if pos is None:
                continue
            last_ts = bases[sym].index[-1]
            last_raw = float(bases[sym].iloc[-1]["close"])
            last_filled = self._slip_exit(pos["side"], last_raw, "end_of_data")
            trade = self._close_trade(pos, last_ts, last_filled, "end_of_data")
            balance += trade.pnl_usdt
            trades_by_symbol[sym].append(trade)
            positions[sym] = None

        equity_curve.append(balance)

        all_trades: list[SimTrade] = []
        for sym in bases:
            all_trades.extend(trades_by_symbol[sym])

        gross_profit = sum(t.pnl_usdt for t in all_trades if t.pnl_usdt > 0)
        gross_loss_abs = abs(sum(t.pnl_usdt for t in all_trades if t.pnl_usdt < 0))
        wins = sum(1 for t in all_trades if t.pnl_usdt > 0)
        losses = sum(1 for t in all_trades if t.pnl_usdt <= 0)
        port_win_rate = (wins / (wins + losses)) * 100.0 if (wins + losses) else 0.0
        port_pf = (
            gross_profit / gross_loss_abs if gross_loss_abs > 1e-12 else float("inf")
        )
        total_pl = balance - self.initial_balance

        peak_eq = equity_curve[0] if equity_curve else self.initial_balance
        max_dd_usd = 0.0
        max_dd_pct = 0.0
        running_peak = peak_eq
        for eq in equity_curve:
            running_peak = max(running_peak, eq)
            max_dd_usd = max(max_dd_usd, running_peak - eq)
            if running_peak > 0:
                max_dd_pct = max(max_dd_pct, ((running_peak - eq) / running_peak) * 100.0)
        recovery_factor = (
            total_pl / max_dd_usd if max_dd_usd > 1e-9 else float("inf")
        )

        n_sym = len(bases)
        notional_per_coin = self.initial_balance / max(n_sym, 1)

        per_symbol_rows: list[dict[str, Any]] = []
        for sym in sorted(bases.keys()):
            tr = trades_by_symbol[sym]
            sym_pl = sum(t.pnl_usdt for t in tr)
            sym_roi = (sym_pl / notional_per_coin) * 100.0 if notional_per_coin else 0.0
            wins_s = sum(1 for t in tr if t.pnl_usdt > 0)
            losses_s = sum(1 for t in tr if t.pnl_usdt <= 0)
            wr_s = (
                (wins_s / (wins_s + losses_s)) * 100.0
                if (wins_s + losses_s)
                else 0.0
            )
            gp_s = sum(t.pnl_usdt for t in tr if t.pnl_usdt > 0)
            gl_s = abs(sum(t.pnl_usdt for t in tr if t.pnl_usdt < 0))
            pf_s = gp_s / gl_s if gl_s > 1e-12 else float("inf")
            eq_s = [self.initial_balance]
            run_b = float(self.initial_balance)
            for t in tr:
                run_b += t.pnl_usdt
                eq_s.append(run_b)
            peak_s = eq_s[0]
            max_dd_s = 0.0
            rp = peak_s
            for e in eq_s:
                rp = max(rp, e)
                max_dd_s = max(max_dd_s, (rp - e) / rp * 100.0 if rp > 0 else 0.0)
            per_symbol_rows.append(
                {
                    "symbol": sym,
                    "total_profit_usdt": sym_pl,
                    "total_profit_pct": sym_roi,
                    "win_rate_pct": wr_s,
                    "profit_factor": pf_s,
                    "max_drawdown_pct": max_dd_s,
                    "total_trades": len(tr),
                    "monthly_avg_pl": self.monthly_avg_pl_from_trades(tr),
                }
            )

        return {
            "per_symbol": per_symbol_rows,
            "portfolio": {
                "initial_balance": self.initial_balance,
                "final_balance": balance,
                "total_profit_usdt": total_pl,
                "win_rate_pct": port_win_rate,
                "profit_factor": port_pf,
                "max_drawdown_usd": max_dd_usd,
                "max_drawdown_pct": max_dd_pct,
                "recovery_factor": recovery_factor,
                "total_trades": len(all_trades),
                "equity_curve": equity_curve,
            },
            "trades_by_symbol": trades_by_symbol,
        }

    @staticmethod
    def _direction_counts(
        positions: dict[str, dict[str, Any] | None],
    ) -> tuple[int, int]:
        n_long = n_short = 0
        for p in positions.values():
            if p is None:
                continue
            if p.get("side") == "long":
                n_long += 1
            else:
                n_short += 1
        return n_long, n_short

    @staticmethod
    def _init_sl_tp(side: str, entry: float, atr: float) -> tuple[float, float]:
        if side == "long":
            return entry - atr, entry + 2.0 * atr
        return entry + atr, entry - 2.0 * atr

    def _update_stops(self, pos: dict[str, Any], candle: pd.Series) -> None:
        side = pos["side"]
        high = float(candle["high"])
        low = float(candle["low"])
        entry = float(pos["entry"])

        if side == "long":
            pos["trail_anchor"] = max(float(pos["trail_anchor"]), high)
            trailing_stop = float(pos["trail_anchor"]) * 0.99
            pos["stop"] = max(float(pos["stop"]), trailing_stop)
        else:
            pos["trail_anchor"] = min(float(pos["trail_anchor"]), low)
            trailing_stop = float(pos["trail_anchor"]) * 1.01
            pos["stop"] = min(float(pos["stop"]), trailing_stop)

        close = float(candle["close"])
        pnl_pct = (
            ((close - entry) / entry) * 100.0
            if side == "long"
            else ((entry - close) / entry) * 100.0
        )
        if pnl_pct >= 10.0 and not bool(pos["be_done"]):
            be = entry * 1.001 if side == "long" else entry * 0.999
            if side == "long":
                pos["stop"] = max(float(pos["stop"]), be)
            else:
                pos["stop"] = min(float(pos["stop"]), be)
            pos["be_done"] = True

    def _update_step_trailing(self, pos: dict[str, Any], candle: pd.Series) -> None:
        side = pos["side"]
        entry = float(pos["entry"])
        mark = float(candle["close"])
        risk_r = float(pos.get("risk_r", 0.0))
        if risk_r <= 1e-12:
            return

        if side == "long":
            current_r = (mark - entry) / risk_r
        else:
            current_r = (entry - mark) / risk_r

        flags = pos.get("step_flags")
        if not isinstance(flags, set):
            flags = set()
            pos["step_flags"] = flags

        for idx, (trigger_r, new_sl_r, new_tp_r) in enumerate(self.step_levels):
            if idx in flags or current_r < float(trigger_r):
                continue

            if side == "long":
                candidate_stop = entry + float(new_sl_r) * risk_r
                candidate_tp = entry + float(new_tp_r) * risk_r
                pos["stop"] = max(float(pos["stop"]), candidate_stop)
                pos["take_profit"] = max(float(pos["take_profit"]), candidate_tp)
            else:
                candidate_stop = entry - float(new_sl_r) * risk_r
                candidate_tp = entry - float(new_tp_r) * risk_r
                pos["stop"] = min(float(pos["stop"]), candidate_stop)
                pos["take_profit"] = min(float(pos["take_profit"]), candidate_tp)

            flags.add(idx)

    def _try_scale_out(self, pos: dict[str, Any], candle: pd.Series) -> float:
        if not self.use_scale_out or bool(pos.get("scaled_out")):
            return 0.0
        if self.scale_out_r <= 0.0 or self.scale_out_amount <= 0.0:
            return 0.0

        side = pos["side"]
        entry = float(pos["entry"])
        risk_r = float(pos.get("risk_r", 0.0))
        qty = float(pos["qty"])
        if risk_r <= 1e-12 or qty <= 1e-12:
            return 0.0

        high = float(candle["high"])
        low = float(candle["low"])
        current_r = (
            (high - entry) / risk_r
            if side == "long"
            else (entry - low) / risk_r
        )
        if current_r < self.scale_out_r:
            return 0.0

        qty_close = qty * self.scale_out_amount
        qty_left = qty - qty_close
        if qty_close <= 1e-12 or qty_left <= 1e-12:
            return 0.0

        trigger_price = (
            entry + self.scale_out_r * risk_r
            if side == "long"
            else entry - self.scale_out_r * risk_r
        )
        fill_px = self._slip_exit(side, trigger_price, "scale_out")
        gross = (
            (fill_px - entry) * qty_close
            if side == "long"
            else (entry - fill_px) * qty_close
        )
        fees = (entry * qty_close + fill_px * qty_close) * self.fee_rate
        pnl = gross - fees

        pos["qty"] = qty_left
        pos["scaled_out"] = True
        pos["scale_out_realized_pnl"] = float(pos.get("scale_out_realized_pnl", 0.0)) + pnl

        # Безубыток: переносим стоп ровно на цену входа.
        if side == "long":
            be_stop = entry
            pos["stop"] = max(float(pos["stop"]), be_stop)
        else:
            be_stop = entry
            pos["stop"] = min(float(pos["stop"]), be_stop)

        return pnl

    @staticmethod
    def _check_exit(
        pos: dict[str, Any], candle: pd.Series, total_score: float
    ) -> tuple[float | None, str]:
        side = pos["side"]
        low = float(candle["low"])
        high = float(candle["high"])
        close = float(candle["close"])
        entry = float(pos["entry"])
        stop = float(pos["stop"])
        tp = float(pos["take_profit"])

        if side == "long":
            if low <= stop:
                return stop, "stop_or_trailing"
            if high >= tp:
                return tp, "take_profit"
        else:
            if high >= stop:
                return stop, "stop_or_trailing"
            if low <= tp:
                return tp, "take_profit"

        pnl_pct = (
            ((close - entry) / entry) * 100.0
            if side == "long"
            else ((entry - close) / entry) * 100.0
        )
        opposing = (side == "long" and total_score < 0) or (
            side == "short" and total_score > 0
        )
        if pnl_pct > 10.0 and opposing:
            return close, "smart_exit_profit_reversal"
        if pnl_pct < -5.0 and opposing:
            return close, "smart_exit_loss_reversal"
        return None, ""

    def _equity(self, balance: float, pos: dict[str, Any] | None, mark: float) -> float:
        if pos is None:
            return balance
        entry = float(pos["entry"])
        qty = float(pos["qty"])
        side = pos["side"]
        gross = (mark - entry) * qty if side == "long" else (entry - mark) * qty
        fees = (entry * qty + mark * qty) * self.fee_rate
        return balance + gross - fees

    def _close_trade(
        self,
        pos: dict[str, Any],
        exit_time: pd.Timestamp,
        exit_price: float,
        reason: str,
    ) -> SimTrade:
        entry = float(pos["entry"])
        qty = float(pos["qty"])
        side = pos["side"]
        gross = (
            (exit_price - entry) * qty
            if side == "long"
            else (entry - exit_price) * qty
        )
        fees = (entry * qty + exit_price * qty) * self.fee_rate
        pnl_usdt = gross - fees + float(pos.get("scale_out_realized_pnl", 0.0))
        initial_qty = float(pos.get("initial_qty", qty))
        notional = entry * initial_qty
        pnl_pct = (pnl_usdt / notional) * 100.0 if notional > 0 else 0.0
        return SimTrade(
            side=side,
            entry_time=pos["entry_time"],
            exit_time=exit_time,
            entry_price=entry,
            exit_price=exit_price,
            pnl_usdt=pnl_usdt,
            pnl_pct=pnl_pct,
            reason=reason,
        )

    def _report(
        self,
        symbol: str,
        trades: list[SimTrade],
        equity_curve: list[float],
        final_balance: float,
    ) -> dict[str, Any]:
        gross_profit = sum(t.pnl_usdt for t in trades if t.pnl_usdt > 0)
        gross_loss_abs = abs(sum(t.pnl_usdt for t in trades if t.pnl_usdt < 0))
        total_pl = final_balance - self.initial_balance
        total_pl_pct = (
            (total_pl / self.initial_balance) * 100.0
            if self.initial_balance > 0
            else 0.0
        )
        wins = sum(1 for t in trades if t.pnl_usdt > 0)
        losses = sum(1 for t in trades if t.pnl_usdt <= 0)
        win_rate = (wins / (wins + losses)) * 100.0 if (wins + losses) > 0 else 0.0
        profit_factor = (
            gross_profit / gross_loss_abs if gross_loss_abs > 0 else float("inf")
        )

        peak = equity_curve[0] if equity_curve else self.initial_balance
        max_dd = 0.0
        for eq in equity_curve:
            peak = max(peak, eq)
            if peak > 0:
                dd = ((peak - eq) / peak) * 100.0
                max_dd = max(max_dd, dd)

        return {
            "symbol": symbol,
            "initial_balance": self.initial_balance,
            "final_balance": final_balance,
            "total_profit_usdt": total_pl,
            "total_profit_pct": total_pl_pct,
            "win_rate_pct": win_rate,
            "max_drawdown_pct": max_dd,
            "profit_factor": profit_factor,
            "total_trades": len(trades),
            "trades": [t.__dict__ for t in trades],
        }
