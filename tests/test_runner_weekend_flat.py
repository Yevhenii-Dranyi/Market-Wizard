"""
test_runner_weekend_flat.py — pin the contract that DeploymentRunner
force-closes broker positions when the weekend-flat window fires.

Pre-fix the live runner had no weekend-flat enforcement at all.
backtest + paper_executor closed positions at Friday 19:55 UTC, but
the live runner just kept ticking — a Friday position would sit
through the weekend with full broker exposure to Sunday-night gaps.

This test:
  - Constructs a runner pointed at an in-memory bridge with the same
    call shape as the real one: `bridge_call(method, params)`
  - Has it report open positions, one of them opened by hand
  - Calls `_force_flat_if_close_window` with a Friday 19:55 UTC `now`
  - Asserts the bridge received `position_close` for the bot's own only
  - Asserts a `close:weekend_flat` row was written to bridge_events
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import pytest

from core import account_manager, deployment as dep_mod, deployment_runner, storage
from core.deployment import Deployment
from core.deployment_runner import DeploymentRunner
from core.live_close_reconciler import BOT_MAGIC


@pytest.fixture
def tmp_account(tmp_path, monkeypatch):
    """Set up a tmp account dir + writable v2.db under it."""
    accounts_dir = tmp_path / "accounts"
    accounts_dir.mkdir()
    # Patch the per-account paths so dep_mod / storage write into tmp_path
    monkeypatch.setattr(account_manager, "ACCOUNTS_DIR", accounts_dir)
    monkeypatch.setattr(
        account_manager, "ACCOUNTS_REGISTRY",
        tmp_path / "accounts.json",
    )
    login = 999
    acct_dir = accounts_dir / str(login)
    acct_dir.mkdir()
    db_path = acct_dir / "v2.db"
    storage.init_schema(db_path)
    # One live deployment
    dep = Deployment(
        deployment_id="rsi_30_70_EURUSD_M15_long",
        strategy="rsi_30_70", ticker="EURUSD", tf="M15",
        long_only=True, status="live",
    )
    dep_mod.save_deployments(login, [dep])
    return login, db_path


def _friday_close_window_utc() -> datetime:
    """Friday at 19:55 UTC — within the default close-window
    (us_session_close 20:00, flat_buffer 5min)."""
    # 2026-05-01 was a Friday
    return datetime(2026, 5, 1, 19, 55, tzinfo=timezone.utc)


def _position(ticket: int, magic: int) -> dict:
    return {"ticket": ticket, "symbol": "EURUSD", "type": 0, "volume": 0.5,
            "price_open": 1.1, "magic": magic}


class _Bridge:
    """Answers the way MT5BridgeFile.mq5 does. Keep the real signature: a
    mock with its own hid a force-flat that never reached the broker."""

    def __init__(self, positions: list[dict], close_reply: dict,
                 login: int = 999):
        self.login = login
        self.positions = positions
        self.close_reply = close_reply
        self.closed: list[int] = []

    def __call__(self, method: str, params: dict) -> dict:
        if method == "positions_get":
            return {"ok": True, "data": self.positions}
        if method == "account_info":
            return {"ok": True, "data": {"login": self.login}}
        if method == "position_close":
            self.closed.append(params["ticket"])
            return {"ok": True, "data": self.close_reply}
        return {"ok": False, "error": f"unknown method: {method}"}


def _force_flat(login, db_path, bridge, now: datetime) -> list[tuple]:
    """Run the check once; return the (method, ok) close events it logged."""
    runner = DeploymentRunner(
        login=login,
        candle_fetcher=lambda *a, **k: None,   # not used
        bridge_call=bridge,
        poll_seconds=60,
        db_path=db_path,
    )
    runner._force_flat_if_close_window(
        now.isoformat(), dep_mod.load_deployments(login),
    )
    c = sqlite3.connect(str(db_path))
    try:
        return c.execute(
            "SELECT method, ok FROM bridge_events WHERE method LIKE 'close:%'"
        ).fetchall()
    finally:
        c.close()


def test_force_flat_closes_open_position_on_friday_close(tmp_account):
    bridge = _Bridge([_position(12345, BOT_MAGIC)], {"ok": True})
    events = _force_flat(*tmp_account, bridge, _friday_close_window_utc())
    assert bridge.closed == [12345]
    assert events == [("close:weekend_flat", 1)]


def test_force_flat_records_a_refused_close_as_failed(tmp_account):
    """The bridge answers ok=True for the call and nests the broker's
    refusal under data."""
    bridge = _Bridge([_position(12345, BOT_MAGIC)],
                     {"ok": False, "error": "retcode", "retcode": 10018})
    events = _force_flat(*tmp_account, bridge, _friday_close_window_utc())
    assert events == [("close:weekend_flat", 0)]


def test_force_flat_leaves_manual_positions_alone(tmp_account):
    bridge = _Bridge([_position(1, 0), _position(2, BOT_MAGIC)], {"ok": True})
    _force_flat(*tmp_account, bridge, _friday_close_window_utc())
    assert bridge.closed == [2]


@pytest.mark.parametrize("bridge_login, closed", [(999, [7]), (111, [])])
def test_halted_deployment_is_still_flattened(tmp_account, monkeypatch,
                                              bridge_login, closed):
    """The emergency stop and the circuit breaker halt deployments but leave
    their positions open, so the close can't depend on one being active.
    It must never touch another account, though."""
    login, db_path = tmp_account
    dep_mod.update_status(login, "rsi_30_70_EURUSD_M15_long", "halted")

    class FridayClose(datetime):
        @classmethod
        def now(cls, tz=None):
            return _friday_close_window_utc()

    monkeypatch.setattr(deployment_runner, "datetime", FridayClose)
    bridge = _Bridge([_position(7, BOT_MAGIC)], {"ok": True}, bridge_login)
    DeploymentRunner(login=login, candle_fetcher=None, bridge_call=bridge,
                     db_path=db_path).tick_once()
    assert bridge.closed == closed


def test_force_flat_noop_outside_close_window(tmp_account):
    """Tuesday 10am UTC is well outside any close window → no-op."""
    bridge = _Bridge([_position(999, BOT_MAGIC)], {"ok": True})
    tuesday = datetime(2026, 4, 28, 10, 0, tzinfo=timezone.utc)
    assert _force_flat(*tmp_account, bridge, tuesday) == []
    assert bridge.closed == []


def test_force_flat_skips_when_no_bridge(tmp_account, caplog):
    """If bridge_call is None (e.g. dashboard runner with no MT5),
    skip silently — never crash."""
    login, db_path = tmp_account

    runner = DeploymentRunner(
        login=login,
        candle_fetcher=lambda *a, **k: None,
        bridge_call=None,
        poll_seconds=60,
        db_path=db_path,
    )

    deps = dep_mod.load_deployments(login)
    # Should not raise
    runner._force_flat_if_close_window(
        _friday_close_window_utc().isoformat(), deps,
    )
