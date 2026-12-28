"""Generate synthetic market panels, replay orders and audit selection bias."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from validation_lab.chart import render
from validation_lab.costs import CostModel
from validation_lab.engine import run_weight_backtest
from validation_lab.evidence import review_selection, search_audit
from validation_lab.reconciliation import reconcile_frames
from validation_lab.figures import render_figures
from validation_lab.selection import evaluate_selection
from validation_lab.statistics import probability_of_backtest_overfitting
from validation_lab.validation_extras import ValidationExtrasConfig
from validation_lab.walkforward import WalkForwardConfig


def fixture(seed=17):
    """Synthetic daily prices and precommitted random allocations. No feed or signal."""
    dates = pd.bdate_range("2020-01-02", periods=720)
    market, orders = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    symbols = ["A", "B", "C", "D"]
    gaps = market.normal(0, .006, (len(dates), 4))
    moves = market.normal(0, .012, gaps.shape)
    close = pd.DataFrame(
        100 * np.cumprod((1 + gaps) * (1 + moves), axis=0), index=dates, columns=symbols
    )
    opening = close / (1 + moves)
    prices = close.assign(INDEX=close.mean(axis=1))
    volume = pd.DataFrame(30_000_000., index=dates, columns=symbols)
    books = {}
    for i in range(8):
        # Fixed calendar, random targets, flat every fourth block.
        targets = orders.dirichlet(np.ones(4), size=36)
        targets[::4] = 0.
        books[f"book_{i}"] = pd.DataFrame(targets.repeat(20, axis=0), dates, symbols)
    return prices, opening, volume, books


def run(seed=17):
    close, opening, volume, books = fixture(seed)

    def replay(weights, timing, extended=False):
        return run_weight_backtest(
            close, weights, "INDEX", 100_000., CostModel(transaction_bps=1, slippage_bps=2,
                                                         impact_coef=.001),
            open_prices=opening, dollar_volume=volume, fill_timing=timing,
            validation_n_permutations=199, validation_seed=seed, n_trials=len(books),
            walk_forward_config=WalkForwardConfig() if extended else None,
            validation_extras_config=ValidationExtrasConfig() if extended else None,
            factor_returns=close[["INDEX"]].pct_change().rename(columns={"INDEX": "market"}),
        )

    # Fix the execution comparison before inspecting any results.
    reference = replay(books["book_0"], "close")
    anchor = replay(books["book_0"], "next_open", extended=True)
    panel = pd.DataFrame({
        name: (anchor if name == "book_0" else replay(weights, "next_open")).equity["net_return"]
        for name, weights in books.items()
    })
    report = {
        "seed": seed, "synthetic": True, "bars": len(close),
        "anchor": "book_0", "close_sharpe": reference.metrics["sharpe_net"],
        "next_open_sharpe": anchor.metrics["sharpe_net"],
        "metrics": anchor.metrics, "validation": anchor.validation,
        "diagnostics": anchor.validation_extras, "fixed_book": anchor.walk_forward,
        "selection": evaluate_selection(panel),
        "pbo": probability_of_backtest_overfitting(panel.to_numpy(), n_splits=8),
    }
    report["search_audit"] = search_audit(panel)
    report["retrospective_screen"] = review_selection(report["selection"], report["pbo"])

    # Separate feed controls, never used to select the eight portfolios.
    feed = pd.DataFrame({"symbol": "A", "date": close.index, "close": close["A"]})
    scaled = feed.assign(close=feed.close / 2)
    spike = scaled.copy()
    spike.iloc[100, spike.columns.get_loc("close")] *= 1.1
    report["feed_controls"] = {
        "scaled_levels": reconcile_frames(feed, scaled),
        "scaled_returns": reconcile_frames(feed, scaled, basis="returns"),
        "spike_returns": reconcile_frames(feed, spike, basis="returns"),
    }
    tables = {"equity": anchor.equity, "fills": anchor.trades,
              "round_trips": anchor.completed_trades, "candidates": panel}
    return report, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    report, tables = run(args.seed)
    payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "validation.json").write_text(payload + "\n", encoding="utf-8")
    (args.output / "selection.svg").write_text(render(report["selection"]), encoding="utf-8")
    for name, svg in render_figures(report, tables).items():
        (args.output / name).write_text(svg, encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=name in ("equity", "candidates"))
    print(f"Output: {args.output} | PBO: {report['pbo']['pbo']:.1%}")
    print("Median held-out Sharpe:", report["selection"]["median_sharpe"])
    ci = report["diagnostics"]["block_bootstrap"]
    print("Block-bootstrap 95% interval:", ci["ci_lower"], ci["ci_upper"])


if __name__ == "__main__":
    main()
