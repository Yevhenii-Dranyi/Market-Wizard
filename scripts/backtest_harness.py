#!/usr/bin/env python3
"""
backtest_harness.py — backtest strategies on past candles with fills the live
bot could actually get. Reads a file, prints a table, and touches nothing else:
no bridge, no broker, no database.

Same engine as every other script (core.backtest), with four differences:
  1. Entry is the NEXT bar's open. The live bot only acts after a bar closes,
     so the signal bar's own prices are already gone.
  2. A bar that opens beyond the stop fills at that open (weekend/news gaps).
  3. Spread and overnight financing are charged.
  4. Each strategy is re-run on history cut off at the signal bar. A signal
     that is missing or different then (PEEKS) either used future bars or can
     never fire live. Ignore the results of any strategy with a non-zero count.

Parameters are fixed up front and never tuned here, so TEST is out-of-sample
only if you did not pick them by looking at the same period.

Usage:
    python scripts/backtest_harness.py --data data/EURUSD_H1.parquet --symbol EURUSD \\
        --money-per-unit 100000 --spread 0.0001
    python scripts/backtest_harness.py --data nas100_h1.csv --symbol US100.cash \\
        --spread 1.5 --strategy ema_cross --params-json '{"long_only": true}'

CSV columns: time,open,high,low,close,volume (time in UTC).
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import cost_defaults as cd
from core.asset_class import classify
from core.backtest import run_backtest
from core.backtest_stats import compute_full_stats, slice_result_to_oos
from core.data import load_parquet
from core.position_sizer import SymbolInfo
from core.storage import validate_candles
from core.strategy import Signal


def discover() -> dict[str, tuple[type, type]]:
    """{strategy name: (StrategyClass, ParamsClass)} for every strategies/*.py.

    dashboards.control has the same walk, but importing it needs Streamlit.
    """
    out = {}
    for path in sorted((ROOT / "strategies").glob("[!_]*.py")):
        mod = importlib.import_module(f"strategies.{path.stem}")
        classes = [c for _, c in inspect.getmembers(mod, inspect.isclass)
                   if c.__module__ == mod.__name__]
        strat = next(c for c in classes if hasattr(c, "signals"))
        params = next(c for c in classes if dataclasses.is_dataclass(c))
        out[strat.name] = (strat, params)
    return out


def load_candles(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return load_parquet(path)
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    validate_candles(df)
    return df


def next_open_signals(candles: pd.DataFrame, signals: list[Signal],
                      spread: float) -> list[Signal]:
    """Re-price each signal to fill at the next bar's open.

    The whole spread is charged at entry, which costs the same as paying half
    on each side of a mid price. bar_idx stays put so the engine starts
    checking stop and target on the fill bar itself. Signals with no next bar,
    or whose fill is already beyond the stop or target, are dropped.
    """
    opens = candles["open"].to_numpy()
    out = []
    for s in signals:
        if s.bar_idx + 1 >= len(opens):
            continue
        side = 1 if s.direction == "LONG" else -1
        entry = float(opens[s.bar_idx + 1]) + side * spread
        if side * s.stop_price < side * entry < side * s.target_price:
            out.append(dataclasses.replace(s, entry_price=entry))
    return out


def lookahead_mismatches(strategy, candles: pd.DataFrame, *, bars: int = 3000,
                         samples: int = 40) -> tuple[int, int]:
    """(bad, checked): sampled signals that change when later bars are removed."""
    recent = candles.tail(bars).reset_index(drop=True)
    # Second half only: strategies stay silent until they have enough history.
    signals = [s for s in strategy.signals(recent) if s.bar_idx >= len(recent) // 2]
    picked = signals[::max(1, len(signals) // samples)]
    bad = sum(s not in strategy.signals(recent.iloc[:s.bar_idx + 1]) for s in picked)
    return bad, len(picked)


def _describe(result, starting_balance: float) -> str:
    st = compute_full_stats(result, starting_balance=starting_balance)
    t_stat = st.sharpe_R * math.sqrt(st.n_trades)
    return (f"{st.n_trades:>6d} {st.profit_factor:>5.2f} {st.avg_R:>+7.3f} "
            f"{t_stat:>+6.1f} {st.max_dd_pct:>6.1f}%")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="candles, .csv or .parquet")
    ap.add_argument("--symbol", required=True, help="picks the asset class for financing")
    ap.add_argument("--strategy", default="all")
    ap.add_argument("--params-json", default="{}", help="overrides; needs one --strategy")
    ap.add_argument("--money-per-unit", type=float, default=1.0,
                    help="$ per 1.0 price unit per lot (100000 for EURUSD)")
    ap.add_argument("--spread", type=float, default=0.0, help="full spread in price units")
    ap.add_argument("--risk-pct", type=float, default=cd.DEFAULT_RISK_PCT)
    ap.add_argument("--train-pct", type=float, default=cd.DEFAULT_TRAIN_PCT)
    args = ap.parse_args(argv)

    strategies = discover()
    if args.strategy != "all":
        strategies = {args.strategy: strategies[args.strategy]}
    overrides = json.loads(args.params_json)
    if overrides and len(strategies) > 1:
        ap.error("--params-json needs a single --strategy")

    candles = load_candles(args.data)
    split = int(len(candles) * args.train_pct)
    balance = cd.DEFAULT_STARTING_BALANCE_USD
    # calc_lots only uses tick_value / tick_size, i.e. money per unit.
    symbol_info = SymbolInfo(name=args.symbol, tick_size=1.0, tick_value=args.money_per_unit,
                             volume_step=0.01, volume_min=0.01, volume_max=1000.0,
                             digits=5, contract_size=args.money_per_unit)
    asset_class = classify(args.symbol)
    financing = {}
    for side in ("long", "short"):
        rate = cd.financing_rate_for(asset_class, side)
        if rate is None:
            print(f"⚠ no sourced {side} financing rate for {asset_class}: NOT charged")
        financing[f"financing_usd_per_lot_per_day_{side}"] = cd.financing_usd_per_lot_per_day(
            annual_rate_pct=rate or 0.0, price=float(candles["close"].median()),
            contract_size=args.money_per_unit)

    print(f"{args.data.name}: {len(candles)} bars, {candles['time'].iloc[0]:%Y-%m-%d} to "
          f"{candles['time'].iloc[-1]:%Y-%m-%d}, test from {candles['time'].iloc[split]:%Y-%m-%d}")
    head = f"{'n':>6s} {'PF':>5s} {'avg_R':>7s} {'t':>6s} {'maxDD':>7s}"
    print(f"{'strategy':<26s} {'peeks':>7s} | {'TRAIN':<35s} | TEST")
    print(f"{'':<26s} {'':>7s} | {head} | {head}")
    for name, (strat_cls, params_cls) in strategies.items():
        strategy = strat_cls(params_cls(**overrides))
        bad, checked = lookahead_mismatches(strategy, candles)
        signals = next_open_signals(candles, strategy.signals(candles), args.spread)
        result = run_backtest(
            candles, signals, starting_balance=balance,
            money_per_unit_price=args.money_per_unit,
            commission_per_trade=cd.DEFAULT_COMMISSION_USD,
            slippage_per_fill_atr_frac=cd.DEFAULT_SLIPPAGE_ATR_FRAC,
            risk_pct=args.risk_pct, symbol_info=symbol_info,
            sizing_uses_running_balance=False, gap_fills=True, **financing)
        if not result.reconciles:
            print(f"⛔ {name}: trades and equity curve do not reconcile", file=sys.stderr)
            return 3
        train = dataclasses.replace(
            result, trades=[t for t in result.trades if t.entry_bar_idx < split],
            equity_curve=result.equity_curve.iloc[:split])
        test = slice_result_to_oos(result, split_bar_idx=split, candles=candles,
                                   rebase_to=balance)
        print(f"{name:<26s} {f'{bad}/{checked}':>7s} | {_describe(train, balance)} | "
              f"{_describe(test, balance)}")
    print("t = avg_R in standard errors. Testing many strategies, expect some |t| > 2 by luck.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
