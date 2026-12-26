"""test_runner_closed_candles.py — the runner acts on finished candles only.

MT5's copy_rates starts at the candle that is still forming. Seconds after
the bar opens, its high, low and close all equal its open, so a signal
computed on it is not the one the backtest sees.
"""
from __future__ import annotations

import pandas as pd

from core import data_sync
from core.deployment import Deployment
from core.deployment_runner import DeploymentRunner, TickRecord


def test_forming_candle_never_reaches_the_strategy(tmp_path, monkeypatch):
    broker = pd.DataFrame({
        "time": pd.date_range("2026-05-05", periods=50, freq="h", tz="UTC"),
        "open": 1.10, "high": 1.11, "low": 1.09, "close": 1.105,
        "volume": 100,
    })
    seen = []

    def sync(ticker, tf, fetcher, *, count):
        seen.append(fetcher(ticker, tf, count))
        return seen[-1].head(0)    # ends the tick here

    monkeypatch.setattr(data_sync, "sync_to_now", sync)
    runner = DeploymentRunner(
        login=999, bridge_call=None, db_path=tmp_path / "v2.db",
        candle_fetcher=lambda ticker, tf, n: broker.tail(n),
        max_history_bars=20,
    )
    monkeypatch.setattr(runner, "_get_strategy", lambda d: object())
    runner._tick_deployment(
        Deployment(deployment_id="d1", strategy="x", ticker="EURUSD",
                   tf="H1", status="paper"),
        TickRecord(deployment_id="d1", occurred_at_utc=""),
        block_opens_reason=None, open_positions=[],
    )
    pd.testing.assert_frame_equal(seen[0], broker.iloc[-21:-1])
