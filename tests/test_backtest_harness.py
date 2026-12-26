"""test_backtest_harness.py — the harness must only credit fills the live bot could get."""
from __future__ import annotations

import pandas as pd
import pytest

from core.backtest import run_backtest
from core.strategy import Signal
from scripts.backtest_harness import (
    discover,
    lookahead_mismatches,
    main,
    next_open_signals,
)
from strategies.double_bottom import DoubleBottom, DoubleBottomParams
from strategies.ema_cross import EmaCross
from tests.fixtures.synthetic import sawtooth


def _candles(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    df.insert(0, "time", pd.date_range("2024-01-01", periods=len(df), freq="h", tz="UTC"))
    df["volume"] = 1.0
    return df


LONG = Signal(bar_idx=0, direction="LONG", entry_price=100.0, stop_price=98.0, target_price=110.0)
SHORT = Signal(bar_idx=0, direction="SHORT", entry_price=100.0, stop_price=102.0, target_price=90.0)


class TestGapFills:
    """Entry 100, then the next bar opens 5 beyond the stop and never comes back."""

    @pytest.mark.parametrize("sig,open_,expected", [(LONG, 93.0, -7.0), (SHORT, 107.0, -7.0)])
    def test_gap_through_stop_fills_at_the_open(self, sig, open_, expected):
        c = _candles([(100, 100, 100, 100), (open_, open_, open_, open_)])
        r = run_backtest(c, [sig], starting_balance=1000, lots=1,
                         money_per_unit_price=1, gap_fills=True)
        assert r.sum_realized_pnl == pytest.approx(expected)
        assert r.reconciles

    def test_default_is_unchanged(self):
        c = _candles([(100, 100, 100, 100), (93, 93, 93, 93)])
        r = run_backtest(c, [LONG], starting_balance=1000, lots=1, money_per_unit_price=1)
        assert r.sum_realized_pnl == pytest.approx(-2.0)

    def test_ordinary_stop_still_fills_at_the_stop(self):
        c = _candles([(100, 100, 100, 100), (99, 99, 95, 96)])
        r = run_backtest(c, [LONG], starting_balance=1000, lots=1,
                         money_per_unit_price=1, gap_fills=True)
        assert r.sum_realized_pnl == pytest.approx(-2.0)


class TestNextOpenSignals:
    def test_entry_moves_to_next_open_plus_spread_against_the_trade(self):
        c = _candles([(100, 100, 100, 100), (101, 101, 101, 101)])
        long_, short = next_open_signals(c, [LONG, SHORT], spread=0.5)
        assert (long_.entry_price, short.entry_price) == (101.5, 100.5)
        assert (long_.stop_price, long_.bar_idx) == (98.0, 0)

    def test_drops_signals_that_could_not_be_filled(self):
        # Opens beyond the stop, and a signal on the last bar has no next open.
        c = _candles([(100, 100, 100, 100), (97, 97, 97, 97)])
        last = Signal(bar_idx=1, direction="LONG", entry_price=97, stop_price=90, target_price=110)
        assert next_open_signals(c, [LONG, last], spread=0.0) == []


class TestLookahead:
    def test_honest_strategy_passes(self):
        c = sawtooth(n_cycles=15)
        assert EmaCross().signals(c), "fixture must produce signals"
        assert lookahead_mismatches(EmaCross(), c)[0] == 0

    def test_peeking_strategy_is_caught(self):
        class Peek:
            def signals(self, candles):
                c = candles["close"]
                return [Signal(i, "LONG", c[i], c[i] - 1, c[i] + 1)
                        for i in range(len(c) - 1) if c[i + 1] > c[i]]

        bad, checked = lookahead_mismatches(Peek(), sawtooth(n_cycles=15))
        assert bad == checked > 0

    def test_double_bottom_waits_until_its_low_is_known(self):
        # A pivot low needs 5 later bars to be known. The neckline breaks 2
        # bars after this one, at bar 172, but only bar 175 can act on it.
        lows = [120.0] * 200
        for k, v in enumerate([112, 106, 100, 106, 112]):
            lows[148 + k] = v
        for k, v in enumerate([112, 106, 100.1, 112, 125, 126, 127, 128]):
            lows[168 + k] = v
        c = _candles([(x, x + 1, x, x + 1) for x in lows])
        strat = DoubleBottom(DoubleBottomParams(require_divergence=False))
        assert [x.bar_idx for x in strat.signals(c)] == [175]
        assert [x.bar_idx for x in strat.signals(c.iloc[:176])] == [175]
        assert lookahead_mismatches(strat, c) == (0, 1)


def test_discover_finds_every_strategy_module():
    found = discover()
    assert {"ema_cross", "tsmom", "vol_breakout"} <= set(found)


def test_main_runs_end_to_end_from_csv(tmp_path, capsys):
    path = tmp_path / "EURUSD_H1.csv"
    sawtooth(n_cycles=15).to_csv(path, index=False)
    assert main(["--data", str(path), "--symbol", "EURUSD", "--strategy", "ema_cross"]) == 0
    assert "ema_cross" in capsys.readouterr().out
