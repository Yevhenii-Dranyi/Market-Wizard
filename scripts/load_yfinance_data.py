#!/usr/bin/env python3
"""
load_yfinance_data.py — fetch candles from Yahoo Finance, validate them,
save to data/<symbol>_<tf>.parquet.

A no-broker alternative to load_real_data.py. Same output contract, so the
backtester / sweeps / optimizer read these parquets without knowing the
difference. Use it to research when the MT5 bridge isn't available.

Yahoo tickers differ from broker symbols, so --symbol lets you save under
the name the rest of the repo expects:

  python scripts/load_yfinance_data.py --ticker ^NDX --symbol US100.cash --tf H1
  python scripts/load_yfinance_data.py --ticker GC=F --symbol XAUUSD --tf D1
  python scripts/load_yfinance_data.py --ticker EURUSD=X --tf D1

Caveat: Yahoo reports no real volume for FX and index CFDs — those bars come
back with volume 0. Strategies that gate on volume will behave differently
here than on live broker data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.data import save_parquet

# tf -> (yfinance interval, max lookback days Yahoo allows for that interval)
# None = no practical cap. Yahoo silently returns empty frames past these.
TF_MAP: dict[str, tuple[str, int | None]] = {
    "D1": ("1d", None),
    "H4": ("1h", 730),   # Yahoo has no 4h; fetched as 1h then resampled
    "H1": ("1h", 730),
    "M30": ("30m", 60),
    "M15": ("15m", 60),
    "M5": ("5m", 60),
    "M1": ("1m", 7),
}


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance returns MultiIndex columns even for a single ticker."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def _to_candles(df: pd.DataFrame) -> pd.DataFrame:
    """Reshape a yfinance frame into the repo's candle contract."""
    df = _flatten_columns(df.copy())
    df = df.reset_index()

    time_col = next((c for c in ("Datetime", "Date", "index") if c in df.columns), None)
    if time_col is None:
        raise ValueError(f"no time column in yfinance frame: {list(df.columns)}")

    out = pd.DataFrame({
        "time": pd.to_datetime(df[time_col], utc=True),
        "open": pd.to_numeric(df["Open"], errors="coerce"),
        "high": pd.to_numeric(df["High"], errors="coerce"),
        "low": pd.to_numeric(df["Low"], errors="coerce"),
        "close": pd.to_numeric(df["Close"], errors="coerce"),
        "volume": pd.to_numeric(df.get("Volume", 0), errors="coerce").fillna(0.0),
    })

    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)]
    out = out.sort_values("time").drop_duplicates(subset="time", keep="last")
    return out.reset_index(drop=True)


def _repair_ohlc(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Clamp high/low so they bound open/close.

    Yahoo occasionally rounds high/low inside the open/close range, which
    trips validate_candles(). Clamping to the observed extreme is the minimal
    correction; dropping the bar would punch a hole in the series instead.
    """
    hi = df[["high", "open", "close"]].max(axis=1)
    lo = df[["low", "open", "close"]].min(axis=1)
    touched = int(((hi != df["high"]) | (lo != df["low"])).sum())
    df["high"], df["low"] = hi, lo
    return df, touched


def _resample_h4(df: pd.DataFrame) -> pd.DataFrame:
    g = df.set_index("time").resample("4h")
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(),
        "low": g["low"].min(), "close": g["close"].last(),
        "volume": g["volume"].sum(),
    }).dropna(subset=["open", "high", "low", "close"])
    return out.reset_index()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", required=True, help="Yahoo ticker, e.g. ^NDX, GC=F, EURUSD=X")
    ap.add_argument("--symbol", default=None,
                    help="Name to save under (default: --ticker). Use the broker "
                         "symbol so existing configs resolve, e.g. US100.cash")
    ap.add_argument("--tf", default="H1", choices=sorted(TF_MAP))
    ap.add_argument("--bars", type=int, default=8000, help="Keep at most the last N bars")
    ap.add_argument("--period", default=None,
                    help="Override Yahoo period (default: widest the interval allows)")
    ap.add_argument("--out", default=None,
                    help="Output parquet path (default: data/<symbol>_<tf>.parquet)")
    args = ap.parse_args()

    try:
        import yfinance as yf
    except ImportError:
        print("⛔ yfinance not installed — run: pip install yfinance", file=sys.stderr)
        return 1

    symbol = args.symbol or args.ticker
    interval, max_days = TF_MAP[args.tf]
    period = args.period or (f"{max_days}d" if max_days else "max")

    out = Path(args.out) if args.out else ROOT / "data" / f"{symbol}_{args.tf}.parquet"

    print(f"→ {args.ticker} @ {interval} (period={period}) → {symbol}_{args.tf}")
    if max_days:
        print(f"  note: Yahoo caps {interval} history at ~{max_days} days")

    raw = yf.download(args.ticker, interval=interval, period=period,
                      auto_adjust=False, progress=False, threads=False)
    if raw is None or raw.empty:
        print(f"⛔ Yahoo returned no data for {args.ticker!r} at {interval}.\n"
              f"   Check the ticker on finance.yahoo.com — broker symbols like "
              f"'US100.cash' are not Yahoo tickers (try ^NDX).", file=sys.stderr)
        return 1

    df = _to_candles(raw)
    if args.tf == "H4":
        df = _resample_h4(df)
    df, touched = _repair_ohlc(df)
    if touched:
        print(f"  clamped high/low on {touched} bar(s) to satisfy OHLC invariants")

    if len(df) > args.bars:
        df = df.tail(args.bars).reset_index(drop=True)

    if df.empty:
        print("⛔ no valid bars survived cleaning", file=sys.stderr)
        return 1

    save_parquet(df, out)   # re-validates; raises loudly if anything is off

    zero_vol = int((df["volume"] == 0).sum())
    print(f"✓ {len(df)} bars  {df['time'].iloc[0]} → {df['time'].iloc[-1]}")
    if zero_vol == len(df):
        print("  ⚠ volume is 0 on every bar (normal for Yahoo FX/index quotes)")
    print(f"  saved → {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
