"""Benchmark family comparator.

Beating a single benchmark is a weak claim. This module compares an equity
curve against a small family of comparators — cash, the configured benchmark,
a 60/40 mix, and the equal-weight universe — and reports a warning when any
family member matches or exceeds the strategy on the chosen primary metric.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BenchmarkComparison:
    name: str
    annualized_return: float
    annualized_volatility: float
    sharpe: float
    max_drawdown: float
    beta: float | None = None


@dataclass(frozen=True)
class BenchmarkFamilyReport:
    primary_metric: str
    strategy: BenchmarkComparison
    family: list[BenchmarkComparison] = field(default_factory=list)
    members_beating_strategy: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_metric": self.primary_metric,
            "strategy": _comp_to_dict(self.strategy),
            "family": [_comp_to_dict(c) for c in self.family],
            "members_beating_strategy": list(self.members_beating_strategy),
        }


def _comp_to_dict(comp: BenchmarkComparison) -> dict[str, float | str | None]:
    return {
        "name": comp.name,
        "annualized_return": round(comp.annualized_return, 6),
        "annualized_volatility": round(comp.annualized_volatility, 6),
        "sharpe": round(comp.sharpe, 4),
        "max_drawdown": round(comp.max_drawdown, 6),
        "beta": round(comp.beta, 4) if comp.beta is not None else None,
    }


def _beta(returns: pd.Series, benchmark_returns: pd.Series | None) -> float | None:
    if benchmark_returns is None:
        return None
    joined = pd.concat([returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(joined) < 2:
        return None
    bench = joined.iloc[:, 1].to_numpy(dtype=float)
    var = bench.var(ddof=1)
    if var <= 0.0:
        return None
    cov = float(np.cov(joined.iloc[:, 0].to_numpy(dtype=float), bench)[0, 1])
    return cov / float(var)


def _summarize(
    name: str,
    equity: pd.Series,
    bars_per_year: int,
    benchmark_returns: pd.Series | None = None,
) -> BenchmarkComparison:
    ret_series = equity.pct_change().dropna()
    returns = ret_series.to_numpy(dtype=float)
    if len(returns) < 2:
        return BenchmarkComparison(name, 0.0, 0.0, 0.0, 0.0)
    ann_return = (
        float(np.prod(1.0 + returns)) ** (bars_per_year / len(returns)) - 1.0
        if (1.0 + returns).prod() > 0
        else -1.0
    )
    ann_vol = float(returns.std() * np.sqrt(bars_per_year))
    sharpe = float(returns.mean() / (returns.std() + 1e-12) * np.sqrt(bars_per_year))
    peak = equity.cummax()
    dd = (equity - peak) / peak.replace(0.0, np.nan)
    return BenchmarkComparison(
        name=name,
        annualized_return=ann_return,
        annualized_volatility=ann_vol,
        sharpe=sharpe,
        max_drawdown=float(dd.min(skipna=True)),
        beta=_beta(ret_series, benchmark_returns),
    )


def _equity_from_returns(returns: pd.Series) -> pd.Series:
    return (1.0 + returns.fillna(0.0)).cumprod()


def benchmark_family_report(
    strategy_equity: pd.Series,
    *,
    benchmark_close: pd.Series | None = None,
    rates_close: pd.Series | None = None,
    universe_close: pd.DataFrame | None = None,
    primary_metric: str = "sharpe",
    bars_per_year: int = 252,
    include_equal_weight: bool = True,
) -> BenchmarkFamilyReport:
    """Compare ``strategy_equity`` against cash, the benchmark, 60/40, and equal-weight.

    ``include_equal_weight=False`` drops the equal-weight-universe member. That is
    only legitimate when the universe is NOT an investable price panel — e.g. the
    per-name synthetic trade-NAV panels used by the multi-asset auction wiring,
    where each "price" series encodes the strategy's own signed per-trade P&L. An
    equal-weight portfolio of those is the strategy's own trade stream with the
    turnover costs hidden inside the NAVs (not a naive alternative an investor
    could buy), so comparing the net strategy against it is self-referential and
    cost-asymmetric. Real price universes must keep the member.
    """
    benchmark_ret: pd.Series | None = None
    if benchmark_close is not None and not benchmark_close.empty:
        aligned_bench = benchmark_close.reindex(strategy_equity.index).ffill().dropna()
        if not aligned_bench.empty:
            benchmark_ret = aligned_bench.pct_change().dropna()

    strategy_summary = _summarize(
        "strategy", strategy_equity, bars_per_year, benchmark_returns=benchmark_ret
    )

    family: list[BenchmarkComparison] = []

    cash_equity = pd.Series(1.0, index=strategy_equity.index)
    family.append(
        _summarize("cash", cash_equity, bars_per_year, benchmark_returns=benchmark_ret)
    )

    if benchmark_ret is not None:
        family.append(
            _summarize(
                "benchmark",
                _equity_from_returns(benchmark_ret),
                bars_per_year,
                benchmark_returns=benchmark_ret,
            )
        )

    if (
        benchmark_close is not None
        and rates_close is not None
        and not benchmark_close.empty
        and not rates_close.empty
    ):
        bench = benchmark_close.reindex(strategy_equity.index).ffill().pct_change()
        rates = rates_close.reindex(strategy_equity.index).ffill().pct_change()
        mix = (0.6 * bench + 0.4 * rates).dropna()
        if not mix.empty:
            family.append(
                _summarize(
                    "sixty_forty",
                    _equity_from_returns(mix),
                    bars_per_year,
                    benchmark_returns=benchmark_ret,
                )
            )

    if include_equal_weight and universe_close is not None and not universe_close.empty:
        rebased = universe_close.reindex(strategy_equity.index).ffill().pct_change()
        ew = rebased.mean(axis=1).dropna()
        if not ew.empty:
            family.append(
                _summarize(
                    "equal_weight",
                    _equity_from_returns(ew),
                    bars_per_year,
                    benchmark_returns=benchmark_ret,
                )
            )

    metric_attr = primary_metric
    if not hasattr(strategy_summary, metric_attr):
        metric_attr = "sharpe"
    strategy_score = getattr(strategy_summary, metric_attr)
    beat_by = [
        comp.name for comp in family if getattr(comp, metric_attr) >= strategy_score
    ]
    return BenchmarkFamilyReport(
        primary_metric=metric_attr,
        strategy=strategy_summary,
        family=family,
        members_beating_strategy=beat_by,
    )
