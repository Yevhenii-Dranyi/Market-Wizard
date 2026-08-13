"""
cost_defaults.py — SINGLE SOURCE OF TRUTH for backtest cost assumptions.

Every place that runs a backtest in this repo MUST import these
constants instead of hard-coding values. This guarantees the same cell
shows the same metrics in the Backtest page, the Composer, the Strategy
Library, the Strategy Compare page, the sweep scripts, and run_backtest.py
CLI — so the user can read a number in one place and trust it elsewhere.

History: pre-this-module, the Backtest page used $3 + 0.10×ATR while
the sweep tool used $4 + 0.05×ATR. A cell scored 23 in the sweep but
PF<1 when re-run interactively, because the user was unwittingly
comparing two different cost configs. Bug-class avoided here.

Tweaking the production cost model:
  1. Edit the constants below.
  2. Run scripts/rebaseline_catalog.py to re-run every catalog cell.
  3. v2.db now contains a self-consistent set of metrics. Composer +
     Library + Backtest page all read those metrics, all aligned.
"""
from __future__ import annotations


# ── Cost constants ────────────────────────────────────────────────────
# These match the production friction the user actually experiences on
# a typical FTMO-style account: $4 round-trip commission per trade
# (covers spread + broker fee), and 0.05 ATR slippage per fill (covers
# adverse fill on entry + exit). Lift either value if your broker is
# more expensive.

DEFAULT_COMMISSION_USD = 4.0
"""Round-trip commission per trade in USD. Charged once per closed
trade (the engine deducts $4 on close). Covers spread + broker fee."""

DEFAULT_SLIPPAGE_ATR_FRAC = 0.05
"""Slippage per fill as a fraction of the bar's ATR. Applied AGAINST
the trade at both entry and exit, so total round-trip cost is
2 × slippage_atr_frac × ATR. 0.05 = ~5% of ATR adverse on each fill."""

DEFAULT_STARTING_BALANCE_USD = 100_000.0
"""Starting equity for backtests. Aligned with FTMO standard $100k
challenge accounts so $-figures translate directly to challenge P&L."""

DEFAULT_TRAIN_PCT = 0.6
"""Fraction of bars used for in-sample training. The remaining 40%
is the OOS test partition that the hard gates evaluate."""


# ── Financing / overnight swap ────────────────────────────────────────
# Added 2026-08-12 per docs/trading-bot/06_PRIOR_ART.md §1.2: financing
# cost was previously UNMODELED in this file, so every multi-day-hold
# backtest (and every D1/H4 strategy in strategies/) has understated its
# true cost by this amount. On a 10-day index-CFD hold at a 1.5%-of-
# notional stop, financing alone is ~11% of the risk unit — against a
# ~2% cost/R budget. FX is far cheaper (~3% of risk unit at 10 days) but
# no longer negligible. These are PUBLISHED BROKER FORMULAS, not fitted —
# verify against your actual broker before trusting the $ figures below.
#
# Sources (see 06_PRIOR_ART.md §1.2 for full citations):
#   Index CFD: contracts × notional × (admin_fee_pct ± benchmark_rate) / 360
#     IG's published formula: 3% p.a. admin markup ON TOP OF the
#     benchmark rate, charged in both directions. Worked example (IG
#     published rates, mine): long S&P500 ≈ +1.2% div − 4.3% benchmark
#     − 3.0% admin ≈ −6.1% p.a. Short is roughly carry-neutral (≈0%) —
#     the asymmetry is real, not a typo.
#   FX: tom-next + ~0.8% p.a. admin markup (tastyfx published rates) —
#     roughly symmetric small cost both directions, ~0.3bp/day/side.
#   Metals/energy: NOT SOURCED — left at 0.0 rather than guessed. Measure
#     on your actual broker (hold a small position overnight, read the
#     debit) before relying on a nonzero figure here.
ASSET_CLASS_FINANCING_PCT_PA: dict[str, dict[str, float | None]] = {
    "index":  {"long": -6.1, "short": 0.0},
    "fx":     {"long": -0.8, "short": -0.8},
    "metal":  {"long": None, "short": None},   # unsourced — measure, don't guess
    "energy": {"long": None, "short": None},   # unsourced — measure, don't guess
    "stock":  {"long": None, "short": None},
    "other":  {"long": None, "short": None},
}
"""Annualised financing rate (% of notional per year, signed — negative
= cost to the account) by core.asset_class.AssetClass and direction.
`None` means "no sourced figure"; treat as 0.0 only if you've verified
your broker doesn't charge financing on that instrument (e.g. a
swap-free account), otherwise measure it before deploying capital."""


# ── Sizing defaults ───────────────────────────────────────────────────
# Used when the caller doesn't pass an explicit risk_pct or lots.

DEFAULT_RISK_PCT = 0.30
"""Risk-% per trade for dynamic sizing. 0.30% of equity = $300 at
$100k balance. Composer's auto-tuner can shrink this further."""


def financing_usd_per_lot_per_day(
    *, annual_rate_pct: float, price: float, contract_size: float,
) -> float:
    """Derive a $/lot/day financing rate from a published annual % rate.

    notional_per_lot = price × contract_size
    $/lot/day = notional_per_lot × annual_rate_pct/100 / 360   (IG's own
                divisor — see ASSET_CLASS_FINANCING_PCT_PA docstring)

    Pass the result straight into core.backtest.run_backtest's
    financing_usd_per_lot_per_day_long/_short. Sign follows annual_rate_pct
    (negative = cost, which is the normal case here).
    """
    notional_per_lot = price * contract_size
    return notional_per_lot * (annual_rate_pct / 100.0) / 360.0


def financing_rate_for(asset_class: str, direction: str) -> float | None:
    """Look up the annualised %/yr financing rate for an asset class +
    direction ('long'/'short'). Returns None if unsourced (see the
    ASSET_CLASS_FINANCING_PCT_PA docstring) — caller must decide whether
    to treat that as 0.0 or refuse to backtest until it's measured."""
    row = ASSET_CLASS_FINANCING_PCT_PA.get(asset_class)
    if row is None:
        return None
    return row.get(direction)


# ── Display helper ────────────────────────────────────────────────────

def cost_config_badge() -> str:
    """One-line human-readable summary for UI display.

    Used by Composer / Library / Backtest page captions so the user
    can see at a glance which cost model produced the displayed
    metrics — and confirm every view is on the same benchmark."""
    return (
        f"${DEFAULT_COMMISSION_USD:.0f} commission · "
        f"{DEFAULT_SLIPPAGE_ATR_FRAC:.2f}×ATR slip · "
        f"${DEFAULT_STARTING_BALANCE_USD:,.0f} bal · "
        f"{int(DEFAULT_TRAIN_PCT*100)}/{int((1-DEFAULT_TRAIN_PCT)*100)} "
        f"train/test"
    )


def as_dict() -> dict:
    """Snapshot of all defaults, for storage alongside backtest runs
    so we can detect later if a cached metric was produced under a
    different cost regime."""
    return {
        "commission_usd": DEFAULT_COMMISSION_USD,
        "slippage_atr_frac": DEFAULT_SLIPPAGE_ATR_FRAC,
        "starting_balance_usd": DEFAULT_STARTING_BALANCE_USD,
        "train_pct": DEFAULT_TRAIN_PCT,
        "risk_pct": DEFAULT_RISK_PCT,
    }
