"""
broker_time.py — turn MT5's times into UTC.

MT5 stamps candles and deals in the broker server's local time. Name its zone
as "broker_time_zone" in data/risk_config.json, e.g. "Europe/Athens" for a
server on UTC+2 in winter and UTC+3 in summer. Without it the times are taken
as UTC, as before. After setting it, delete data/*.parquet and download the
candles again, because the stored ones carry the old times.
"""
from __future__ import annotations

import pandas as pd

from core import config


def zone() -> str:
    raw = config.load_config(config.DEFAULT_CONFIG_PATH).raw
    return raw.get("broker_time_zone", "UTC")


def epoch_to_utc(seconds: pd.Series) -> pd.Series:
    """Candle times: broker wall-clock written as epoch seconds. A time in
    the hour that repeats when clocks go back becomes NaT."""
    wall = pd.to_datetime(seconds, unit="s", errors="coerce")
    return wall.dt.tz_localize(
        zone(), ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")


def deal_time_to_utc(stamp: str) -> str:
    """Deal times: "2026.01.05 12:00:00" from the EA. A stamp that names its
    own offset is kept."""
    if not stamp:
        return stamp
    t = pd.Timestamp(stamp.replace(".", "-", 2) if stamp[4:5] == "." else stamp)
    if t.tzinfo is None:
        t = t.tz_localize(zone(), ambiguous=True, nonexistent="shift_forward")
    return t.tz_convert("UTC").isoformat()
