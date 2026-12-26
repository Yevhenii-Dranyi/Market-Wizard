"""The US close and FTMO's midnight move against UTC when clocks change."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from core import config, daily_pnl, daily_risk_accumulator, time_guards
from core.ftmo_clock import FtmoClock


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


CFG = time_guards.TimeGuardCfg(
    weekend_flat_all=True, daily_close_flat_classes=("index",),
    us_session_close_hhmm=config.DEFAULT_CONFIG["us_session_close_utc"],
    flat_buffer_minutes=5, no_entry_minutes_before_close=30,
)
RESET = config.DEFAULT_CONFIG["ftmo_daily_reset_utc"]


@pytest.mark.parametrize("friday, close_hour", [
    ((2026, 7, 10), 20),     # New York on summer time
    ((2026, 12, 11), 21),    # and on winter time
])
def test_weekend_close_follows_new_york(friday, close_hour):
    inside = utc(*friday, close_hour - 1, 57)
    assert time_guards.needs_weekend_flat(inside, CFG)
    assert not time_guards.needs_weekend_flat(utc(*friday, close_hour, 1), CFG)
    assert time_guards.next_weekend_flat_at(utc(*friday, 12), CFG) == \
        utc(*friday, close_hour - 1, 55)


@pytest.mark.parametrize("day_start", [
    daily_pnl.current_ftmo_day_start_utc,
    daily_risk_accumulator._current_ftmo_day_start,
])
@pytest.mark.parametrize("now, start", [
    (utc(2026, 7, 10, 22, 30), utc(2026, 7, 10, 22)),
    (utc(2026, 12, 10, 22, 30), utc(2026, 12, 9, 23)),
    (utc(2026, 12, 10, 23, 0), utc(2026, 12, 10, 23)),
])
def test_ftmo_day_starts_at_midnight_in_prague(day_start, now, start):
    assert day_start(now, RESET) == start


def test_ftmo_clock_follows_prague():
    clock = FtmoClock()
    assert clock.next_reset_utc(utc(2026, 7, 10, 12)) == utc(2026, 7, 10, 22)
    assert clock.next_reset_utc(utc(2026, 12, 10, 22, 30)) == utc(2026, 12, 10, 23)
    assert clock.is_within_pre_close_window(utc(2026, 12, 10, 22, 57), "index")
    assert not clock.is_within_pre_close_window(utc(2026, 12, 10, 21, 57), "index")


def test_a_time_without_a_zone_is_still_fixed_utc():
    """Saved settings such as "22:00" keep the meaning they had."""
    now = utc(2026, 12, 10, 22, 30)
    assert daily_pnl.current_ftmo_day_start_utc(now, "22:00") == \
        utc(2026, 12, 10, 22)


def test_a_bad_zone_is_refused_when_saving(tmp_path):
    cfg = config.default_config_dict()
    cfg["us_session_close_utc"] = "16:00 Mars/Olympus"
    with pytest.raises(ValueError):
        config.save_config(cfg, tmp_path / "risk_config.json")
