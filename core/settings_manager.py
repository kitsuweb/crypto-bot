from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any


SETTINGS_FILE = Path(__file__).resolve().parent.parent / "bot_settings.json"
DEFAULT_SETTINGS: dict[str, float | int] = {"risk_pct": 5.0, "leverage": 10}
_SETTINGS_LOCK = asyncio.Lock()


def _normalize_settings(raw: dict[str, Any] | None) -> dict[str, float | int]:
    data = dict(DEFAULT_SETTINGS)
    if isinstance(raw, dict):
        risk = raw.get("risk_pct")
        lev = raw.get("leverage")
        try:
            if risk is not None:
                data["risk_pct"] = float(risk)
        except (TypeError, ValueError):
            pass
        try:
            if lev is not None:
                data["leverage"] = int(lev)
        except (TypeError, ValueError):
            pass
    return data


def _read_settings_sync() -> dict[str, float | int]:
    if not SETTINGS_FILE.exists():
        SETTINGS_FILE.write_text(
            json.dumps(DEFAULT_SETTINGS, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return dict(DEFAULT_SETTINGS)
    try:
        payload = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    data = _normalize_settings(payload)
    if data != payload:
        SETTINGS_FILE.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return data


def _write_settings_sync(data: dict[str, float | int]) -> None:
    SETTINGS_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


async def get_settings() -> dict[str, float | int]:
    async with _SETTINGS_LOCK:
        return await asyncio.to_thread(_read_settings_sync)


async def update_settings(key: str, value: float | int) -> dict[str, float | int]:
    async with _SETTINGS_LOCK:
        settings = await asyncio.to_thread(_read_settings_sync)
        settings[key] = value
        normalized = _normalize_settings(settings)
        await asyncio.to_thread(_write_settings_sync, normalized)
        return normalized
