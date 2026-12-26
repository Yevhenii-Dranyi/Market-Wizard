"""MT5 stamps candles and deals in the broker's own time, not UTC."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from core import broker_time, config, data
from core.live_close_reconciler import LiveOpenContext, build_closed_record
from core.mt5_account import MT5AccountClient


@pytest.fixture
def athens(monkeypatch):
    """A broker on Athens time: UTC+2 in winter, UTC+3 in summer."""
    monkeypatch.setattr(broker_time, "zone", lambda: "Europe/Athens")


def test_zone_comes_from_the_local_settings(tmp_path, monkeypatch):
    path = tmp_path / "risk_config.json"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", path)
    assert broker_time.zone() == "UTC"
    path.write_text(json.dumps(
        config.default_config_dict() | {"broker_time_zone": "Europe/Athens"}))
    assert broker_time.zone() == "Europe/Athens"


def test_candle_times_are_converted_across_a_clock_change(athens, tmp_path):
    winter, summer = pd.Timestamp("2026-01-05 12:00"), pd.Timestamp("2026-07-06 12:00")
    rows = [{"time": int(t.timestamp()), "open": 1.1, "high": 1.2, "low": 1.0,
             "close": 1.1, "volume": 1} for t in (winter, summer)]

    def answer():
        while not (reqs := list((tmp_path / "req").glob("*.json"))):
            time.sleep(0.01)
        (tmp_path / "rep" / reqs[0].name).write_text(
            json.dumps({"ok": True, "data": rows}))

    (tmp_path / "req").mkdir()
    (tmp_path / "rep").mkdir()
    threading.Thread(target=answer).start()
    df = data.fetch_from_bridge("EURUSD", "H1", 2, bridge_dir=tmp_path, timeout_s=5)
    assert list(df["time"]) == [pd.Timestamp("2026-01-05 10:00", tz="UTC"),
                                pd.Timestamp("2026-07-06 09:00", tz="UTC")]


def _deal(time_utc: str) -> dict:
    return {"ticket": 7, "position_id": 7, "entry": 1, "symbol": "EURUSD",
            "volume": 0.1, "price": 1.1, "profit": -50.0, "time_utc": time_utc}


@pytest.mark.parametrize("sent, stored", [
    ("2026.01.05 12:00:00", "2026-01-05T10:00:00+00:00"),   # as the EA writes it
    ("2026-01-05T12:00:00+00:00", "2026-01-05T12:00:00+00:00"),  # already UTC
])
def test_deal_times_become_utc(athens, sent, stored):
    client = MT5AccountClient(
        bridge_call=lambda m, p: {"ok": True, "data": [_deal(sent)]})
    [deal] = client.history_deals_get(datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert deal.time_utc == stored


def test_a_close_is_never_dated_in_the_future():
    """Without the setting, broker time runs hours ahead, and a loss dated
    tomorrow would escape today's loss limit."""
    now = datetime.now(timezone.utc)
    client = MT5AccountClient(bridge_call=lambda m, p: {"ok": True, "data": [
        _deal((now + timedelta(hours=3)).strftime("%Y.%m.%d %H:%M:%S"))]})
    [deal] = client.history_deals_get(now)
    ctx = LiveOpenContext(
        ticket=7, deployment_id="d", symbol="EURUSD", tf="H1", strategy="x",
        direction="LONG", entry_price=1.2, stop_price=1.1, target_price=1.4,
        lots=0.1, opened_at_utc=now.isoformat())
    closed = datetime.fromisoformat(
        build_closed_record(ctx=ctx, out_deal=deal).closed_at_utc)
    assert now <= closed <= datetime.now(timezone.utc)


def test_history_is_asked_for_in_a_format_mt5_can_read():
    """StringToTime takes "yyyy-mm-dd hh:mi:ss"; ISO's T isn't documented."""
    asked = {}

    def bridge(method, params):
        asked.update(params)
        return {"ok": True, "data": []}
    MT5AccountClient(bridge_call=bridge).history_deals_get(
        datetime(2026, 1, 5, 9, 30, tzinfo=timezone.utc))
    assert asked == {"since_utc": "2026-01-05 09:30:00"}
