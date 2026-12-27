"""Combine independent diagnostics into a serializable report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from validation_lab.benchmarks import benchmark_family_report
from validation_lab.cost_stress import cost_stress_surface, cost_stress_warning
from validation_lab.factor_attribution import factor_attribution
from validation_lab.regimes import (
    bull_bear_slices,
    rate_stress_slice,
    vol_regime_slices,
)
from validation_lab.validation import (
    ExecutionModel,
    block_bootstrap_sharpe_ci,
    permutation_test_repeated,
    purged_embargoed_walk_forward,
)


class ValidationExtrasConfig(BaseModel):
    """Knobs for :func:`compute_validation_extras`. Defaults match the function.

    Strategy configs embed this as an optional submodel. Setting ``enabled=False``
    skips the aggregator entirely, which keeps unit-test runs fast.
    """

    enabled: bool = True
    block_size: int = Field(default=21, ge=2)
    label_horizon: int = Field(default=1, ge=1)
    embargo: int = Field(default=5, ge=0)
    permutation_seeds: tuple[int, ...] = (42, 1337, 2024)
    permutation_n: int = Field(default=200, ge=1)
    cost_fragility_threshold: float = Field(default=0.5, gt=0.0)
    primary_metric: str = "sharpe"
    # Only set False for synthetic per-trade NAV panels where equal-weighting the
    # universe reproduces the strategy's own trades without their turnover costs
    # (self-referential, non-investable). See benchmark_family_report's docstring.
    # The exclusion is recorded in the benchmark_family payload so a reader can
    # see the member was deliberately dropped, not silently missing.
    family_include_equal_weight: bool = True
    # Measured execution-cost envelope: when a strategy's fills are validated
    # against real venue prints (e.g. official auction crosses), the config may
    # declare the measured p95 per-side cost bound so the fragility warning is
    # driven by evidence instead of the generic 10x-friction grid cell. The
    # evidence string (artifact/card reference) is REQUIRED alongside the bound;
    # the generic grid gap is always still computed and reported.
    measured_cost_bound_bps: float | None = Field(default=None, gt=0.0)
    measured_cost_evidence: str | None = None

    @model_validator(mode="after")
    def _measured_bound_needs_evidence(self) -> ValidationExtrasConfig:
        if self.measured_cost_bound_bps is not None and not self.measured_cost_evidence:
            raise ValueError(
                "measured_cost_bound_bps requires measured_cost_evidence "
                "(artifact/card provenance for the measured envelope)"
            )
        return self


@dataclass
class ValidationExtrasReport:
    block_bootstrap: dict[str, Any]
    purged_walk_forward: dict[str, Any]
    permutation_repeated: dict[str, Any]
    permutation_block: dict[str, Any]
    regimes: dict[str, Any]
    cost_stress: dict[str, Any]
    benchmark_family: dict[str, Any]
    factor_attribution: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_bootstrap": self.block_bootstrap,
            "purged_walk_forward": self.purged_walk_forward,
            "permutation_repeated": self.permutation_repeated,
            "permutation_block": self.permutation_block,
            "regimes": self.regimes,
            "cost_stress": self.cost_stress,
            "benchmark_family": self.benchmark_family,
            "factor_attribution": self.factor_attribution,
            "warnings": list(self.warnings),
        }


def compute_validation_extras(
    *,
    execution_model: ExecutionModel,
    equity_curve: pd.Series,
    net_returns: pd.Series | None = None,
    benchmark_close: pd.Series | None = None,
    rates_close: pd.Series | None = None,
    universe_close: pd.DataFrame | None = None,
    factor_returns: pd.DataFrame | None = None,
    risk_free_rate: float = 0.0,
    bars_per_year: int = 252,
    block_size: int = 21,
    label_horizon: int = 1,
    embargo: int = 5,
    permutation_seeds: tuple[int, ...] = (42, 1337, 2024),
    permutation_n: int = 200,
    cost_fragility_threshold: float = 0.5,
    primary_metric: str = "sharpe",
    family_include_equal_weight: bool = True,
    measured_cost_bound_bps: float | None = None,
    measured_cost_evidence: str | None = None,
) -> ValidationExtrasReport:
    """Compute the hardening report from already-built engine artifacts."""
    block = block_bootstrap_sharpe_ci(
        equity_curve, block_size=block_size, bars_per_year=bars_per_year,
        excess_returns=None if net_returns is None else net_returns - risk_free_rate / bars_per_year,
    )
    purged = purged_embargoed_walk_forward(
        equity_curve,
        label_horizon=label_horizon,
        embargo=embargo,
        bars_per_year=bars_per_year,
    )
    perm_rep = permutation_test_repeated(
        execution_model,
        seeds=permutation_seeds,
        n_permutations=permutation_n,
        bars_per_year=bars_per_year,
    )
    # Conservative complement: shuffle contiguous return blocks so the null keeps
    # the autocorrelation the i.i.d. shuffle destroys. Reuses the block bootstrap's
    # block length so both hardening checks model the same dependence horizon.
    perm_block = permutation_test_repeated(
        execution_model,
        seeds=permutation_seeds,
        n_permutations=permutation_n,
        bars_per_year=bars_per_year,
        block_size=block_size,
    )

    regimes_payload: dict[str, Any] = {}
    if benchmark_close is not None and not benchmark_close.empty:
        regimes_payload["bull_bear"] = bull_bear_slices(
            equity_curve, benchmark_close, bars_per_year=bars_per_year
        )
        regimes_payload["vol"] = vol_regime_slices(
            equity_curve, benchmark_close, bars_per_year=bars_per_year
        )
    if rates_close is not None and not rates_close.empty:
        regimes_payload["rate_stress"] = rate_stress_slice(
            equity_curve, rates_close, bars_per_year=bars_per_year
        )

    surface = cost_stress_surface(
        execution_model,
        bars_per_year=bars_per_year,
        measured_cost_bound_bps=measured_cost_bound_bps,
        measured_cost_evidence=measured_cost_evidence,
    )
    cost_payload = surface.to_dict()

    bench_report = benchmark_family_report(
        equity_curve,
        benchmark_close=benchmark_close,
        rates_close=rates_close,
        universe_close=universe_close,
        primary_metric=primary_metric,
        bars_per_year=bars_per_year,
        include_equal_weight=family_include_equal_weight,
    )
    bench_payload = bench_report.to_dict()
    if not family_include_equal_weight:
        bench_payload["equal_weight_excluded"] = (
            "equal_weight member deliberately excluded: universe is a synthetic "
            "per-trade NAV panel (self-referential, cost-free reproduction of the "
            "strategy's own trades), not an investable price universe"
        )

    # Decompose the realized return stream into factor beta vs residual alpha.
    if factor_returns is not None and not factor_returns.empty:
        factor_payload = factor_attribution(
            equity_curve.pct_change(),
            factor_returns,
            rf_period=risk_free_rate / bars_per_year,
            periods_per_year=bars_per_year,
        )
    else:
        factor_payload = {"status": "skipped: no factor proxies available", "n_obs": 0}

    warnings: list[str] = []
    fragility = cost_stress_warning(surface, gap_threshold=cost_fragility_threshold)
    if fragility is not None:
        warnings.append(fragility)
    if bench_report.members_beating_strategy:
        warnings.append(
            "benchmark-family members match or beat the strategy on "
            f"{bench_report.primary_metric}: "
            f"{', '.join(bench_report.members_beating_strategy)}"
        )
    if isinstance(perm_rep, dict):
        p_max = perm_rep.get("p_value_max")
        p_min = perm_rep.get("p_value_min")
        if isinstance(p_max, int | float) and isinstance(p_min, int | float):
            if p_min <= 0.05 <= p_max:
                warnings.append(
                    "permutation p-value straddles 0.05 across seeds "
                    f"(min={p_min}, max={p_max}); seed sensitivity"
                )
    # The edge looks real under the i.i.d. null but dies once autocorrelation is
    # preserved -> it was largely a serial-dependence artifact, not signal timing.
    if isinstance(perm_rep, dict) and isinstance(perm_block, dict):
        iid_med = perm_rep.get("p_value_median")
        block_med = perm_block.get("p_value_median")
        if (
            isinstance(iid_med, int | float)
            and isinstance(block_med, int | float)
            and iid_med <= 0.05 < block_med
        ):
            warnings.append(
                "block permutation (autocorrelation-preserving) p-value "
                f"{block_med} > 0.05 while i.i.d. p-value {iid_med} <= 0.05; "
                "edge may be a serial-dependence artifact"
            )
    # The return stream is explained by factor beta with no significant residual
    # alpha -> the edge is factor exposure, not skill.
    if factor_payload.get("status") == "ok":
        alpha_t = factor_payload.get("alpha_tstat")
        dominant = factor_payload.get("dominant_factor")
        if isinstance(alpha_t, int | float) and abs(alpha_t) < 2.0 and dominant:
            warnings.append(
                f"factor attribution: residual alpha not significant (t={alpha_t:.2f}); "
                f"returns dominated by {dominant} beta"
            )

    return ValidationExtrasReport(
        block_bootstrap=block,
        purged_walk_forward=purged,
        permutation_repeated=perm_rep,
        permutation_block=perm_block,
        regimes=regimes_payload,
        cost_stress=cost_payload,
        benchmark_family=bench_payload,
        factor_attribution=factor_payload,
        warnings=warnings,
    )
