import pandas as pd
import pandas_ta  # noqa: F401  # activates DataFrame.ta accessor


class RiskManager:
    def __init__(self, risk_per_trade_percent: float = 1.0) -> None:
        self.risk_per_trade_percent = risk_per_trade_percent

    def calculate_position_size(
        self, balance: float, entry_price: float, stop_loss_percent: float
    ) -> float:
        risk_amount_usd = balance * (self.risk_per_trade_percent / 100)
        stop_loss_fraction = stop_loss_percent / 100

        if entry_price <= 0 or stop_loss_fraction <= 0:
            return 0.0

        position_size = risk_amount_usd / (entry_price * stop_loss_fraction)
        return round(position_size, 3)

    def calculate_sl_tp(
        self,
        side: str,
        entry_price: float,
        sl_percent: float = 1.0,
        tp_percent: float = 2.0,
    ) -> tuple[float, float]:
        if side == "buy":
            stop_loss = entry_price * (1 - sl_percent / 100)
            take_profit = entry_price * (1 + tp_percent / 100)
        elif side == "sell":
            stop_loss = entry_price * (1 + sl_percent / 100)
            take_profit = entry_price * (1 - tp_percent / 100)
        else:
            return round(entry_price, 2), round(entry_price, 2)

        return round(stop_loss, 2), round(take_profit, 2)

    def calculate_atr_stop(self, df: pd.DataFrame, multiplier: float = 1.5) -> float | None:
        """Return stop distance in price units: ATR(14) * multiplier."""
        if df is None or len(df) < 20:
            return None
        work = df.dropna().copy()
        if len(work) < 20:
            return None
        work.ta.atr(high=work["high"], low=work["low"], close=work["close"], length=14, append=True)
        col = "ATRr_14"
        if col not in work.columns:
            return None
        atr = work[col].iloc[-1]
        if pd.isna(atr):
            return None
        return float(atr) * float(multiplier)
