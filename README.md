# Crypto Trading Bot

An automated crypto futures trading bot for Bybit. Runs multiple pluggable
strategies (trend-following, mean-reversion, breakout, VWAP, etc.) on a
watchlist of USDT perpetuals, manages risk and position sizing, and reports
status/PnL through a Telegram bot and a small FastAPI web dashboard. Includes
a backtesting engine used to validate strategies against historical OHLCV
data before they go live.

## Reviewing the project

Start with the backtesting engine to explore how strategies behave on historical data. Use `DRY_RUN` for simulations with a virtual balance. Historical results do not predict future returns.

## Features

- **Live trading** on Bybit perpetual futures via `ccxt`/`pybit`, with a
  `DRY_RUN` mode that simulates fills against a virtual balance instead of
  sending real orders.
- **Multiple strategies** (`strategies/`): trend follower, mean reversion
  (classic + linear-regression variant), breakout, volatility breakout,
  VWAP trend, and a combined "super signal" strategy — all built on a
  common `Strategy` base class.
- **Risk management**: per-trade risk %, leverage, stop-loss/take-profit,
  trailing/breakeven logic (`core/risk_manager.py`).
- **Backtesting**: a fast precomputed backtest engine (`core/backtest_engine.py`,
  `core/backtest_precompute.py`, `backtest/`) plus standalone scripts
  (`run_backtest.py`, `run_annual_backtest_2025.py`, `run_5year_backtest.py`,
  `run_2025_opt.py`) used to produce the `*_report.txt` files in this repo.
- **Telegram bot** (`core/tg_notifier.py`, built on `aiogram`) for trade
  notifications and inline settings controls (max risk, leverage, etc.).
- **Web dashboard** (`api.py`, `web/`, `templates/`) — a FastAPI app serving
  live stats, trade history and logs, meant to run alongside the bot.
- **Trade logging & analysis**: trades are persisted to SQLite
  (`core/db_manager.py`, `core/database.py`) and appended to CSV
  (`core/trade_logger.py`); `export_*.py` scripts pull trade/order history
  from Bybit for offline analysis.

## Tech stack

Python 3.10+, asyncio, `ccxt` / `pybit` (Bybit API), `pandas` + `pandas-ta`
(indicators), `aiogram` 3.x (Telegram bot), `FastAPI` + `uvicorn` (web
dashboard), `APScheduler` (scheduled jobs), `aiosqlite`/`sqlite3`
(persistence), `matplotlib` (PnL charts).

## Project structure

```
main.py            Entry point for the live trading bot (async main loop)
api.py              FastAPI app for the web dashboard (run with uvicorn)
core/               Exchange integration, risk management, DB, Telegram
                    notifier, backtest engine, trade logging, utilities
strategies/         Strategy implementations (one file per strategy) + base class
backtest/           Backtest engine + strategy adapters used by run_*.py scripts
tg_bot/             Placeholder for Telegram bot-specific modules
web/                Static assets + templates for the FastAPI dashboard
templates/          Additional HTML template(s)
gpt/                Static HTML/CSS mockup of a dashboard UI (design reference,
                    not wired into the running app)
configs/            Strategy hyperparameters per symbol (symbols_config.json)
data/               Runtime data directory (DB/log files are git-ignored)
history/            Sample historical OHLCV CSVs (see note below)
export_*.py         Scripts to pull trade/order history from Bybit for analysis
run_*.py            Standalone backtest runner scripts
*_report.txt        Aggregated backtest performance reports (P&L, win rate,
                    drawdown, etc.) kept as evidence of strategy performance
*.csv               Sample trade logs from live/VPS runs and backtests
```

## Setup

```bash
git clone <this-repo>
cd crypto-bot
cp .env.example .env   # fill in your Bybit + Telegram credentials
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Run the live bot:

```bash
python main.py
```

Run the web dashboard (separately, on port 8000 by default):

```bash
uvicorn api:app --reload
```

Run a backtest:

```bash
python run_backtest.py
```

All secrets are read from environment variables via `python-dotenv`
(`load_dotenv()` is called in `core/exchange_manager.py`,
`core/tg_notifier.py`, and `export_bybit_history.py`). See `.env.example`
for the full list of required variables (`BYBIT_API_KEY`,
`BYBIT_API_SECRET`, `BYBIT_TESTNET`, `DRY_RUN`, `DRY_RUN_START_BALANCE`,
`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`).

## Note on historical data

The original project's `history/` directory contains ~2.6 GB of cached
OHLCV data across 464 files (used to speed up repeated backtests). Only a
small sample (8 files, BTC/ETH/BNB/SOL/XRP on the 4h timeframe) is kept
here to illustrate the file format; the full dataset was excluded due to
size. Historical data can be regenerated via `core/history_loader.py` or
the Bybit API directly.
