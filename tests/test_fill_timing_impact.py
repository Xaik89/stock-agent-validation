from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from validation_lab.costs import CostModel
from validation_lab.engine import run_weight_backtest

ZERO_COST = CostModel(transaction_bps=0.0, slippage_bps=0.0)


def test_next_open_fill_forgoes_entry_overnight_gap() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    # The position decided at d1 (close 100) sees a +28% overnight jump into d2's open.
    close = pd.DataFrame({"AAA": [100.0, 100.0, 130.0, 130.0]}, index=dates)
    open_prices = pd.DataFrame({"AAA": [100.0, 100.0, 128.0, 130.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [0.0, 1.0, 1.0, 1.0]}, index=dates)

    base = run_weight_backtest(close, weights, None, 100_000.0, ZERO_COST, fill_timing="close")
    nxt = run_weight_backtest(
        close, weights, None, 100_000.0, ZERO_COST, open_prices=open_prices, fill_timing="next_open"
    )

    # Close-fill captures the full close->close move; next-open misses the overnight gap.
    assert base.metrics["ending_equity"] == pytest.approx(130_000.0)
    assert nxt.metrics["ending_equity"] == pytest.approx(101_562.5)
    assert nxt.metrics["ending_equity"] < base.metrics["ending_equity"]


def test_next_open_matches_close_when_all_return_is_intraday() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    close = pd.DataFrame({"AAA": [100.0, 110.0, 121.0, 133.1]}, index=dates)
    # open[T] == close[T-1]: there is no overnight gap, so next-open must equal close-fill.
    open_prices = pd.DataFrame({"AAA": [100.0, 100.0, 110.0, 121.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 1.0, 1.0]}, index=dates)

    base = run_weight_backtest(close, weights, None, 100_000.0, ZERO_COST, fill_timing="close")
    nxt = run_weight_backtest(
        close, weights, None, 100_000.0, ZERO_COST, open_prices=open_prices, fill_timing="next_open"
    )

    np.testing.assert_allclose(
        nxt.equity["equity"].to_numpy(), base.equity["equity"].to_numpy(), rtol=1e-12
    )


def test_next_open_requires_open_prices() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    close = pd.DataFrame({"AAA": [100.0, 101.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 1.0]}, index=dates)

    with pytest.raises(ValueError, match="open_prices"):
        run_weight_backtest(close, weights, None, 100_000.0, ZERO_COST, fill_timing="next_open")


def test_financing_charges_only_the_leveraged_fraction() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    close = pd.DataFrame({"AAA": [100.0, 100.0, 100.0, 100.0]}, index=dates)
    # 2x leveraged book held flat: only the borrowed 1x is funded.
    weights = pd.DataFrame({"AAA": [2.0, 2.0, 2.0, 2.0]}, index=dates)

    free = run_weight_backtest(close, weights, None, 100_000.0, ZERO_COST)
    financed = run_weight_backtest(
        close, weights, None, 100_000.0, ZERO_COST,
        financing_rate_annual=0.05, periods_per_year=252,
    )

    # Flat prices => gross is zero, so any drag is pure financing.
    assert free.metrics["avg_financing_return"] == pytest.approx(0.0)
    held_bars = (financed.equity["exposure"] > 0).sum()
    expected_per_bar = (2.0 - 1.0) * 0.05 / 252
    assert financed.equity.loc[financed.equity["exposure"] > 0, "financing_return"].to_numpy() == \
        pytest.approx(expected_per_bar)
    assert financed.metrics["ending_equity"] < free.metrics["ending_equity"]
    assert held_bars >= 1


def test_financing_not_charged_below_one_x() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    close = pd.DataFrame({"AAA": [100.0, 100.0, 100.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [0.5, 0.5, 0.5]}, index=dates)

    financed = run_weight_backtest(
        close, weights, None, 100_000.0, ZERO_COST, financing_rate_annual=0.05
    )
    assert (financed.equity["financing_return"] == 0.0).all()


def test_financing_scales_with_bar_frequency() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    close = pd.DataFrame({"AAA": [100.0, 100.0, 100.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [2.0, 2.0, 2.0]}, index=dates)

    daily = run_weight_backtest(
        close, weights, None, 100_000.0, ZERO_COST,
        financing_rate_annual=0.05, periods_per_year=252,
    )
    hourly = run_weight_backtest(
        close, weights, None, 100_000.0, ZERO_COST,
        financing_rate_annual=0.05, periods_per_year=1638,
    )
    # Same annual rate => a single intraday bar funds far less than a single daily bar.
    held = daily.equity["exposure"] > 0
    assert hourly.equity.loc[held, "financing_return"].mean() < \
        daily.equity.loc[held, "financing_return"].mean()


def test_impact_cost_penalizes_large_trades() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    close = pd.DataFrame({"AAA": [100.0, 100.0, 100.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 0.0, 1.0]}, index=dates)
    dollar_volume = pd.DataFrame({"AAA": [1e7, 1e7, 1e7]}, index=dates)

    no_impact = run_weight_backtest(
        close, weights, None, 1_000_000.0, ZERO_COST, dollar_volume=dollar_volume
    )
    with_impact = run_weight_backtest(
        close,
        weights,
        None,
        1_000_000.0,
        CostModel(transaction_bps=0.0, slippage_bps=0.0, impact_coef=0.2),
        dollar_volume=dollar_volume,
    )

    # Flat prices => gross is zero, so any equity loss is pure market impact.
    assert no_impact.metrics["ending_equity"] == pytest.approx(1_000_000.0)
    assert with_impact.metrics["ending_equity"] < no_impact.metrics["ending_equity"]
    assert (with_impact.trades["impact_bps"] > 0).all()


def test_impact_scales_with_account_size() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    close = pd.DataFrame({"AAA": [100.0, 100.0, 100.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 0.0, 1.0]}, index=dates)
    dollar_volume = pd.DataFrame({"AAA": [1e7, 1e7, 1e7]}, index=dates)
    cost_model = CostModel(transaction_bps=0.0, slippage_bps=0.0, impact_coef=0.2)

    small = run_weight_backtest(
        close, weights, None, 1_000_000.0, cost_model, dollar_volume=dollar_volume
    )
    large = run_weight_backtest(
        close, weights, None, 4_000_000.0, cost_model, dollar_volume=dollar_volume
    )

    # Higher AUM trades a larger share of ADV, so the impact drag per dollar grows.
    assert large.equity["cost_return"].sum() > small.equity["cost_return"].sum()


def test_impact_off_leaves_costs_flat_even_with_volume() -> None:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    close = pd.DataFrame({"AAA": [100.0, 101.0, 102.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 0.0, 1.0]}, index=dates)
    dollar_volume = pd.DataFrame({"AAA": [1e5, 1e5, 1e5]}, index=dates)
    cost_model = CostModel(transaction_bps=5.0, slippage_bps=5.0)  # impact_coef defaults to 0

    without_volume = run_weight_backtest(close, weights, None, 100_000.0, cost_model)
    with_volume = run_weight_backtest(
        close, weights, None, 100_000.0, cost_model, dollar_volume=dollar_volume
    )

    np.testing.assert_allclose(
        with_volume.equity["cost_return"].to_numpy(),
        without_volume.equity["cost_return"].to_numpy(),
        rtol=1e-12,
    )
    assert (with_volume.trades["impact_bps"] == 0.0).all()
