"""
test_emergency_stop_kills_executor.py — INVARIANT: the emergency-stop file
WORKS even if the dashboard is broken.

Touch the file, call live_executor.send_order, expect rejection with
check_id='emergency_stop'. The file path is checked freshly on every send
(not cached), so the operator can drop the file at any moment from any
process and the next order is refused.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from core import account_manager
from core.config import RiskConfig
from core.deployment import Deployment
from core.deployment_runner import DeploymentRunner, TickRecord
from core.live_executor import LiveExecutor, SafetyCheckRejection
from core.time_guards import TimeGuardCfg


def _build_cfg() -> RiskConfig:
    return RiskConfig(
        weekend_flat_all=True,
        daily_close_flat_classes=("stock", "index"),
        us_session_close_utc="20:00",
        flat_buffer_minutes=5,
        no_entry_minutes_before_close=30,
        daily_loss_cap_pct=4.5,
        max_consecutive_losses=3,
        max_open_positions=3,
        ftmo_daily_reset_utc="22:00",
        asset_class_overrides={"index": ("US100.cash",)},
        live_safety_allowed_accounts=(),
        live_safety_override_parity_recency=True,   # bypass parity for THIS test
        raw={},
    )


def _build_tg() -> TimeGuardCfg:
    return TimeGuardCfg(
        weekend_flat_all=True,
        daily_close_flat_classes=("stock", "index"),
        us_session_close_hhmm="20:00",
        flat_buffer_minutes=5,
        no_entry_minutes_before_close=30,
        asset_class_overrides={"index": ["US100.cash"]},
    )


SAFE_NOW = datetime(2026, 5, 5, 12, 0, tzinfo=timezone.utc)


def test_emergency_stop_blocks_send_order(tmp_path):
    """The simplest, blunt-force version of the safety test the spec called out."""
    db = tmp_path / "v2.db"

    def fake_bridge(method, params):
        return {"ok": True, "ticket": 1}

    ex = LiveExecutor(
        db_path=db, risk_config=_build_cfg(),
        time_guard_cfg=_build_tg(), account_login=1,
        bridge_call=fake_bridge, emergency_stop_dir=tmp_path,
    )
    # Touch the file
    (tmp_path / "EMERGENCY_STOP").touch()
    with pytest.raises(SafetyCheckRejection) as exc:
        ex.send_order(symbol="US100.cash", direction="LONG", lots=1.0,
                       sl=21000.0, tp=22000.0, strategy="vol_breakout",
                       idempotency_key="K", now_utc=SAFE_NOW)
    assert exc.value.check_id == "emergency_stop"


def test_emergency_stop_lets_closes_through(tmp_path):
    """The stop is for new risk. Blocking closes would trap open positions."""
    db = tmp_path / "v2.db"
    bridge = lambda m, p: {"ok": True, "ticket": 1}
    ex = LiveExecutor(db_path=db, risk_config=_build_cfg(),
                       time_guard_cfg=_build_tg(), account_login=1,
                       bridge_call=bridge, emergency_stop_dir=tmp_path)
    (tmp_path / "EMERGENCY_STOP").touch()
    assert ex.close_position(ticket=42, comment="manual").ticket == 42


def test_runner_executor_sees_the_dashboards_stop(tmp_path, monkeypatch):
    """The dashboard writes one shared stop file; the runner's database sits
    in a per-account folder. The executor must look where the file is."""
    monkeypatch.setattr(account_manager, "EMERGENCY_STOP_FILE",
                        tmp_path / "data" / "EMERGENCY_STOP")
    account_dir = tmp_path / "data" / "accounts" / "999"
    account_dir.mkdir(parents=True)
    bridge = lambda m, p: {"ok": True, "data": []}
    runner = DeploymentRunner(login=999, candle_fetcher=None,
                              bridge_call=bridge,
                              db_path=account_dir / "v2.db")
    dep = Deployment(deployment_id="d1", strategy="vol_breakout",
                     ticker="EURUSD", tf="H1", status="live")
    runner._mirror_opens_to_broker(dep, [], TickRecord(
        deployment_id="d1", occurred_at_utc=SAFE_NOW.isoformat()))
    account_manager.touch_emergency_stop()
    with pytest.raises(SafetyCheckRejection) as exc:
        runner._live_executor.send_order(
            symbol="EURUSD", direction="LONG", lots=0.1, sl=1.0, tp=1.2,
            strategy="vol_breakout", idempotency_key="K", now_utc=SAFE_NOW)
    assert exc.value.check_id == "emergency_stop"


def test_emergency_stop_removed_allows_orders(tmp_path):
    """If the operator REMOVES the file, the next call succeeds."""
    db = tmp_path / "v2.db"
    bridge = lambda m, p: {"ok": True, "ticket": 1}
    ex = LiveExecutor(db_path=db, risk_config=_build_cfg(),
                       time_guard_cfg=_build_tg(), account_login=1,
                       bridge_call=bridge, emergency_stop_dir=tmp_path)
    sentinel = tmp_path / "EMERGENCY_STOP"
    sentinel.touch()
    with pytest.raises(SafetyCheckRejection):
        ex.send_order(symbol="US100.cash", direction="LONG", lots=1.0,
                       sl=21000.0, tp=22000.0, strategy="vol_breakout",
                       idempotency_key="K1", now_utc=SAFE_NOW)
    # Remove file
    sentinel.unlink()
    order = ex.send_order(symbol="US100.cash", direction="LONG", lots=1.0,
                            sl=21000.0, tp=22000.0, strategy="vol_breakout",
                            idempotency_key="K2", now_utc=SAFE_NOW)
    assert order.ticket == 1
