"""Графики PnL / эквити из daily_stats (matplotlib, без файлов на диске)."""

from __future__ import annotations

import io
from datetime import datetime
from typing import BinaryIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


def generate_pnl_chart(
    daily_rows_asc: list[tuple[str, float]],
    *,
    reference_balance: float | None = None,
) -> BinaryIO:
    """
    Линейный график накопленного PnL по дням (UTC) из daily_stats.
    Стиль dark_background; итоговая доходность в %% от reference_balance (если задан).
    Возвращает BytesIO с PNG (позиция 0).
    """
    buf = io.BytesIO()
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#1a1a1a")
    ax.set_facecolor("#1a1a1a")

    if not daily_rows_asc:
        ax.text(
            0.5,
            0.5,
            "Нет данных в daily_stats",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=14,
            color="#cccccc",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Накопленный PnL (USDT)", color="white", fontsize=14)
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#1a1a1a")
        plt.close(fig)
        buf.seek(0)
        return buf

    days: list[datetime] = []
    daily_pnls: list[float] = []
    for day_str, pnl in daily_rows_asc:
        try:
            days.append(datetime.strptime(day_str, "%Y-%m-%d"))
            daily_pnls.append(float(pnl))
        except ValueError:
            continue

    if not days:
        ax.text(
            0.5,
            0.5,
            "Некорректные даты в daily_stats",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=14,
            color="#cccccc",
        )
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#1a1a1a")
        plt.close(fig)
        buf.seek(0)
        return buf

    cumulative: list[float] = []
    s = 0.0
    for p in daily_pnls:
        s += p
        cumulative.append(s)

    ax.plot(days, cumulative, color="#4ecdc4", linewidth=2.2, marker="o", markersize=4)
    ax.axhline(0.0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_title("Накопленный PnL по дням (UTC, daily_stats)", color="white", fontsize=14)
    ax.set_xlabel("Дата", color="#aaaaaa", fontsize=11)
    ax.set_ylabel("Суммарный PnL, USDT", color="#aaaaaa", fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate(rotation=30)

    total_pnl = float(cumulative[-1]) if cumulative else 0.0
    ref = float(reference_balance) if reference_balance is not None and reference_balance > 0 else None
    if ref is not None:
        ret_pct = (total_pnl / ref) * 100.0
        subtitle = f"Σ PnL: {total_pnl:+.4f} USDT  |  Доходность: {ret_pct:+.2f}% (к балансу {ref:.2f} USDT)"
    else:
        subtitle = f"Σ PnL: {total_pnl:+.4f} USDT  |  Доходность: n/a (баланс не задан)"
    fig.suptitle(subtitle, fontsize=10, color="#bbbbbb", y=0.02)

    ax.grid(True, alpha=0.25, color="#666666")
    for spine in ax.spines.values():
        spine.set_color("#444444")

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#1a1a1a")
    plt.close(fig)
    buf.seek(0)
    return buf
