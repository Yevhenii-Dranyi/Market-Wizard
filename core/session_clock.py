"""
session_clock.py — clock times that follow a named time zone.

A setting is "HH:MM", a fixed UTC time, or "HH:MM Zone/Name", local time in
that zone. The US close and FTMO's midnight are local times, so in UTC they
move by an hour when the clocks change.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

US_CLOSE = "16:00 America/New_York"
FTMO_RESET = "00:00 Europe/Prague"


def on_date(day: date, spec: str) -> datetime:
    """`spec` on calendar date `day`, as a UTC datetime."""
    hhmm, _, zone = spec.partition(" ")
    h, m = hhmm.split(":")
    try:
        tz = ZoneInfo(zone) if zone else timezone.utc
    except ZoneInfoNotFoundError as e:
        raise ValueError(f"unknown time zone in {spec!r}") from e
    return datetime.combine(day, time(int(h), int(m)), tz).astimezone(timezone.utc)


def last_at(now_utc: datetime, spec: str) -> datetime:
    """The most recent `spec` at or before `now_utc`."""
    return max(t for t in _around(now_utc, spec) if t <= now_utc)


def next_after(now_utc: datetime, spec: str) -> datetime:
    """The first `spec` strictly after `now_utc`."""
    return min(t for t in _around(now_utc, spec) if t > now_utc)


def _around(now_utc: datetime, spec: str) -> list[datetime]:
    day = now_utc.astimezone(timezone.utc).date()
    return [on_date(day + timedelta(days=d), spec) for d in (-2, -1, 0, 1, 2)]
