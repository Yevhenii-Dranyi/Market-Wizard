"""test_live_tick.py — whole ticks of a live deployment against a fake broker.

The runner's guards were each tested alone, with hand-made inputs. On the real
path two of them crashed on every order and the order went out regardless, so
these tests start from candles and look at what reaches the broker.
"""
from __future__ import annotations

import dataclasses
import sqlite3
import sys
import types
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from core import (account_manager, circuit_breaker, config, daily_pnl, data_sync,
                  deployment as dep_mod, news_calendar, symbol_info_loader)
from core.deployment import Deployment
from core.deployment_runner import DeploymentRunner
from core.live_close_reconciler import BOT_MAGIC
from core.position_sizer import SymbolInfo
from core.risk_engine import LiveRiskTracker
from core.strategy import Signal

LOGIN = 999


class Broker:
    """An MT5 bridge with one account."""

    def __init__(self):
        self.positions: list[dict] = []
        self.deals: list[dict] = []
        self.orders: list[dict] = []
        self.broken: set[str] = set()     # methods that raise
        self.rejects = False
        self.equity = 100_000.0
        self.price = 1.1

    def __call__(self, method: str, params: dict) -> dict:
        if method in self.broken:
            raise TimeoutError(f"bridge did not respond to {method}")
        if method == "account_info":
            return self._ok({"login": LOGIN, "equity": self.equity})
        if method == "symbol_tick":
            return self._ok({"bid": self.price, "ask": self.price})
        if method == "positions_get":
            return self._ok(self.positions)
        if method == "history_deals_get":
            since = datetime.fromisoformat(
                params["since_utc"]).replace(tzinfo=timezone.utc)
            return self._ok([d for d in self.deals if d["closed_at"] >= since])
        if method == "order_send":
            self.orders.append(params)
            if self.rejects:
                return self._ok({"ok": False, "retcode": 10018})
            ticket = 100 + len(self.orders)
            self.positions.append({
                "ticket": ticket, "symbol": params["symbol"], "type": 0,
                "volume": params["lots"], "price_open": 1.1, "profit": 0.0,
                "magic": BOT_MAGIC})
            return self._ok({"ok": True, "ticket": ticket})
        return {"ok": False, "error": f"unknown method: {method}"}

    @staticmethod
    def _ok(data) -> dict:
        return {"ok": True, "data": data}

    def close_all(self, profit: float, days_ago: int = 0) -> None:
        """What the broker does when a stop or a target is hit."""
        at = datetime.now(timezone.utc) - timedelta(days=days_ago)
        for p in self.positions:
            self.deals.append({
                "ticket": p["ticket"] + 1000, "position_id": p["ticket"],
                "entry": 1, "symbol": p["symbol"], "volume": p["volume"],
                "price": 1.09, "profit": profit, "closed_at": at,
                "time_utc": at.strftime("%Y.%m.%d %H:%M:%S")})
        self.positions = []


class BuyEveryBar:
    name = "buy_every_bar"

    def signals(self, candles):
        return [Signal(bar_idx=len(candles) - 1, direction="LONG",
                       entry_price=1.1, stop_price=1.09, target_price=1.12)]


@pytest.fixture
def broker():
    return Broker()


@pytest.fixture
def tick(tmp_path, monkeypatch, broker):
    """tick() closes one more hourly candle and runs the runner once."""
    monkeypatch.setattr(account_manager, "ACCOUNTS_DIR", tmp_path / "accounts")
    monkeypatch.setattr(account_manager, "ACCOUNTS_REGISTRY",
                        tmp_path / "accounts.json")
    monkeypatch.setattr(account_manager, "EMERGENCY_STOP_FILE",
                        tmp_path / "EMERGENCY_STOP")
    settings = dataclasses.replace(
        config.load_config(tmp_path / "risk_config.json"),
        no_entry_minutes_before_close=0, weekend_flat_all=False,
        daily_close_flat_classes=(), live_safety_override_parity_recency=True)
    monkeypatch.setattr(config, "load_config", lambda *a: settings)
    # The dashboard module that holds these needs streamlit
    monkeypatch.setitem(sys.modules, "dashboards.components.state",
                        types.SimpleNamespace(
                            DEFAULT_LOTS={}, DEFAULT_MONEY_PER_UNIT={},
                            resolve_money_per_unit=lambda ticker: 100_000.0))
    monkeypatch.setattr(symbol_info_loader, "try_load", lambda t: SymbolInfo(
        name=t, tick_size=0.00001, tick_value=1.0, volume_step=0.01,
        volume_min=0.01, volume_max=100.0, digits=5, contract_size=100_000.0))
    monkeypatch.setattr(news_calendar, "find_blackout", lambda **k: None)
    monkeypatch.setattr(data_sync, "sync_to_now",
                        lambda ticker, tf, fetcher, *, count: fetcher(ticker, tf, count))
    dep_mod.save_deployments(LOGIN, [Deployment(
        deployment_id="d1", strategy="buy_every_bar", ticker="EURUSD",
        tf="H1", status="live", risk_pct=0.3)])

    first = datetime.now(timezone.utc).replace(
        minute=0, second=0, microsecond=0) - timedelta(hours=200)
    closed = [100]
    low = [1.099]

    def candles(ticker, tf, n):
        times = pd.date_range(first, periods=closed[0] + 1, freq="h")
        df = pd.DataFrame({"time": times, "open": 1.1, "high": 1.101,
                           "low": 1.099, "close": 1.1, "volume": 1.0})
        df.loc[len(df) - 2, "low"] = low[0]   # the last one is still forming
        return df.tail(n)

    runner = DeploymentRunner(login=LOGIN, candle_fetcher=candles,
                              bridge_call=broker,
                              db_path=account_manager.get_db_path(LOGIN))
    monkeypatch.setattr(runner, "_get_strategy", lambda d: BuyEveryBar())
    # Opens a bridge of its own and waits for MT5
    monkeypatch.setattr(runner, "_maybe_capture_forensic_snapshot",
                        lambda *a: None)

    def run(last_low=1.099):
        closed[0] += 1
        low[0] = last_low
        return runner.tick_once()[0]

    run.runner = runner
    return run


def test_a_signal_becomes_one_tracked_order(tick, broker):
    rec = tick()
    assert rec.error == ""
    [order] = broker.orders
    assert order["lots"] == 0.3               # 0.3% of 100,000 over 100 pips
    assert list(tick.runner._open_live_tickets) == [101]


def test_no_order_when_the_bridge_has_no_price(tick, broker):
    broker.broken.add("symbol_tick")        # as with the shipped EA
    rec = tick()
    assert broker.orders == []
    assert "preflight_tick refused" in rec.error


def test_no_order_when_the_price_has_run_away(tick, broker):
    broker.price = 1.1005                     # candles span 0.002, limit 10%
    rec = tick()
    assert broker.orders == []
    assert "drifted" in rec.error


@pytest.mark.parametrize("module, function", [
    ("core.preflight_tick", "check"),
    ("core.daily_risk_accumulator", "would_breach_cap"),
    ("core.circuit_breaker", "evaluate"),
])
def test_no_order_when_a_check_crashes(tick, broker, monkeypatch, module, function):
    def crash(*a, **k):
        raise RuntimeError("bug in the check")
    monkeypatch.setattr(f"{module}.{function}", crash)
    rec = tick()
    assert broker.orders == []
    assert "bug in the check" in rec.error


def test_no_order_past_the_daily_risk_cap(tick, broker):
    from core import daily_risk_accumulator
    daily_risk_accumulator.record_open(
        login=LOGIN, deployment_id="other", risk_usd=4_400.0,   # cap 4,500
        rollover_hhmm=config.load_config().ftmo_daily_reset_utc)
    rec = tick()
    assert broker.orders == []
    assert "daily_risk_cap" in rec.error


def test_no_order_when_open_positions_cannot_be_read(tick, broker):
    broker.broken.add("positions_get")
    rec = tick()
    assert broker.orders == []
    assert "positions_get" in rec.error


# ── Loss limits ──────────────────────────────────────────────────────

def _status() -> str:
    return dep_mod.load_deployments(LOGIN)[0].status


def _set_status(status: str) -> None:
    [d] = dep_mod.load_deployments(LOGIN)
    d.status = status
    dep_mod.save_deployments(LOGIN, [d])


def _tracker() -> LiveRiskTracker:
    return LiveRiskTracker(db_path=account_manager.get_db_path(LOGIN))


def test_a_loss_taken_at_the_broker_stops_the_day(tick, broker):
    tick()
    broker.close_all(profit=-5_000.0)         # daily limit 4,500
    rec = tick()
    assert "DAILY LOSS" in rec.error
    assert len(broker.orders) == 1
    assert _status() == "halted"


def test_an_open_loss_stops_the_day_too(tick, broker):
    tick()
    broker.positions[0]["profit"] = -5_000.0
    rec = tick()
    assert "DAILY LOSS" in rec.error
    assert _status() == "halted"


def test_a_loss_is_recorded_after_its_deployment_was_halted(tick, broker):
    tick()
    _set_status("halted")
    broker.close_all(profit=-300.0)
    tick.runner.tick_once()
    status = circuit_breaker.evaluate(account_manager.get_db_path(LOGIN))
    assert status.realised_total == -300.0


def test_three_losses_in_a_row_start_the_cooldown(tick, broker):
    for _ in range(3):
        tick()
        broker.close_all(profit=-10.0)
    rec = tick()
    assert len(broker.orders) == 3
    assert "cooldown" in rec.error


def test_yesterdays_losses_do_not_block_today(tick, broker):
    yesterday = datetime.now(timezone.utc) - timedelta(days=1)
    _tracker().reset_daily(at_utc=yesterday, day_start_balance=100_000.0)
    _tracker().record_trade_close(symbol="EURUSD", strategy="buy_every_bar",
                                  r_multiple=-1.0, pnl=-5_000.0,
                                  account_balance=100_000.0, now_utc=yesterday)
    rec = tick()
    assert rec.error == ""
    assert len(broker.orders) == 1


def test_todays_losses_survive_a_restart(tick, broker):
    tick()
    broker.close_all(profit=-1_000.0)
    tick()
    tick.runner._start_risk_day()             # as the next start would
    assert _tracker().account_daily_loss_pct() == pytest.approx(1.0)


def test_no_live_order_sized_on_a_guessed_balance(tick, broker):
    broker.equity = 0.0                       # unreadable
    rec = tick()
    assert broker.orders == []
    assert "account_balance" in rec.error


def test_a_loss_from_while_the_runner_was_off_is_still_found(tick, broker):
    tick()
    [ticket] = tick.runner._open_live_tickets.values()
    six_days_ago = datetime.now(timezone.utc) - timedelta(days=6)
    ticket["opened_at_utc"] = six_days_ago.isoformat()
    broker.close_all(profit=-300.0, days_ago=5)
    tick()
    status = circuit_breaker.evaluate(account_manager.get_db_path(LOGIN))
    assert (status.realised_today, status.realised_total) == (0.0, -300.0)


def test_no_order_while_closes_cannot_be_booked(tick, broker, monkeypatch):
    def crash(deployments):
        raise RuntimeError("journal locked")
    monkeypatch.setattr(tick.runner, "_reconcile_live_closes", crash)
    rec = tick()
    assert broker.orders == []
    assert "journal locked" in rec.error


# ── Practice trades and live ones ────────────────────────────────────

def _trades() -> list[tuple]:
    with sqlite3.connect(account_manager.get_db_path(LOGIN)) as c:
        return c.execute("SELECT mode, realized_pnl, closed_at_utc FROM trades"
                         " ORDER BY trade_idx").fetchall()


def test_a_live_trade_is_booked_from_the_broker_alone(tick, broker):
    """The candle touches the stop, but the broker still holds the trade."""
    tick()
    tick(last_low=1.08)
    assert _trades() == []
    broker.close_all(profit=-310.0)
    tick()
    [(mode, pnl, _)] = _trades()
    assert (mode, pnl) == ("live", -310.0)


def test_a_rejected_order_does_not_block_the_next_one(tick, broker):
    broker.rejects = True
    assert "REJECTED" in tick().error
    broker.rejects = False
    assert tick().error == ""
    assert list(tick.runner._open_live_tickets) == [102]


def test_a_practice_loss_is_dated_and_kept_out_of_the_live_day(tick, broker):
    _set_status("paper")
    tick()
    tick(last_low=1.08)
    [(mode, pnl, closed_at)] = _trades()
    assert mode == "paper" and pnl < 0
    assert datetime.fromisoformat(closed_at) <= datetime.now(timezone.utc)
    db = account_manager.get_db_path(LOGIN)
    assert daily_pnl.realized_pnl_today(db) == 0.0
    assert daily_pnl.realized_pnl_today_summary(db)["n_trades"] == 0
    assert broker.orders == []
