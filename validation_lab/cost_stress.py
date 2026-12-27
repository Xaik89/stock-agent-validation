"""Cost-stress surface.

Sweeps the configured backtest's ``CostModel`` across a grid of transaction,
slippage, and impact assumptions and recomputes the net-return Sharpe under
each. The output is a flat list of cells the run card uses to emit a
``cost_fragility_gap`` warning whenever the best-vs-worst spread is large
enough to threaten the headline gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from validation_lab.costs import CostModel
from validation_lab.validation import ExecutionModel


@dataclass(frozen=True)
class CostStressCell:
    transaction_bps: float
    slippage_bps: float
    impact_coef: float
    net_sharpe: float
    annualized_return: float


@dataclass(frozen=True)
class CostStressSurface:
    base: CostStressCell
    cells: list[CostStressCell] = field(default_factory=list)
    fragility_gap: float = 0.0
    impact_capacity_gap: float = 0.0
    bars_per_year: int = 252
    # Evidence-anchored stress: Sharpe(base cost) - Sharpe(measured p95 bound).
    # Present only when the config declares a measured execution-cost envelope
    # with provenance; the generic grid gap above is ALWAYS still reported.
    measured: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "bars_per_year": self.bars_per_year,
            "fragility_gap": round(self.fragility_gap, 4),
            "impact_capacity_gap": round(self.impact_capacity_gap, 4),
            "base": _cell_to_dict(self.base),
            "cells": [_cell_to_dict(c) for c in self.cells],
        }
        if self.measured is not None:
            payload["measured"] = self.measured
        return payload


def _cell_to_dict(cell: CostStressCell) -> dict[str, float]:
    return {
        "transaction_bps": cell.transaction_bps,
        "slippage_bps": cell.slippage_bps,
        "impact_coef": cell.impact_coef,
        "net_sharpe": round(cell.net_sharpe, 4),
        "annualized_return": round(cell.annualized_return, 6),
    }


def _net_return_series(model: ExecutionModel, cost_model: CostModel) -> np.ndarray:
    books = [book.to_numpy(dtype=float) for book, _ in model.return_legs]
    rets = [ret.to_numpy(dtype=float) for _, ret in model.return_legs]
    n_rows = model.cost_return.shape[0]
    gross = np.zeros(n_rows, dtype=float)
    for book_np, ret_np in zip(books, rets, strict=True):
        gross = gross + (book_np * ret_np).sum(axis=1)
    weights = model.trade_weights
    turnover = model.turnover
    if turnover is None:
        turnover = weights.diff().fillna(weights).abs().sum(axis=1)
    turnover = turnover.to_numpy(dtype=float)
    cost = turnover * cost_model.total_rate
    if model.financing_return is not None:
        cost += model.financing_return.to_numpy(dtype=float)
    # Treat impact as proportional to per-bar turnover at a fixed participation
    # of 1 — the worst-case fully-paid-impact bound the cost model expresses.
    if cost_model.impact_coef > 0.0:
        cost = cost + turnover * cost_model.impact_rate(1.0)
    return np.asarray(gross - cost, dtype=float)


def _sharpe(returns: np.ndarray, bars_per_year: int) -> float:
    if len(returns) < 2:
        return 0.0
    std = float(returns.std())
    if std == 0.0:
        return 0.0
    return float(returns.mean() / std * np.sqrt(bars_per_year))


def _annualized_return(returns: np.ndarray, bars_per_year: int) -> float:
    if len(returns) < 1:
        return 0.0
    total = float(np.prod(1.0 + returns))
    if total <= 0:
        return -1.0
    years = max(len(returns) / bars_per_year, 1e-9)
    return float(total ** (1.0 / years) - 1.0)


def cost_stress_surface(
    model: ExecutionModel,
    *,
    transaction_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
    slippage_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
    impact_grid: tuple[float, ...] = (0.0, 0.5, 1.0),
    bars_per_year: int = 252,
    measured_cost_bound_bps: float | None = None,
    measured_cost_evidence: str | None = None,
) -> CostStressSurface:
    """Sweep the cost grid and report the Sharpe surface plus the fragility gap."""
    rf = model.risk_free_rate / bars_per_year
    cells: list[CostStressCell] = []
    for tx, sl, im in product(transaction_grid, slippage_grid, impact_grid):
        cm = CostModel(transaction_bps=tx, slippage_bps=sl, impact_coef=im)
        net = _net_return_series(model, cm)
        cells.append(
            CostStressCell(
                transaction_bps=tx,
                slippage_bps=sl,
                impact_coef=im,
                net_sharpe=_sharpe(net - rf, bars_per_year),
                annualized_return=_annualized_return(net, bars_per_year),
            )
        )
    base_cm = model.cost_model
    # Respect the actual participation and financing in the executed baseline.
    base_net = sum((book * ret).sum(axis=1) for book, ret in model.return_legs)
    base_net = (base_net - model.cost_return).to_numpy(dtype=float)
    base_cell = CostStressCell(
        transaction_bps=base_cm.transaction_bps,
        slippage_bps=base_cm.slippage_bps,
        impact_coef=base_cm.impact_coef,
        net_sharpe=_sharpe(base_net - rf, bars_per_year),
        annualized_return=_annualized_return(base_net, bars_per_year),
    )
    # Separate spread sensitivity from the full-participation impact bound.
    friction_sharpes = [c.net_sharpe for c in cells if c.impact_coef == 0.0] or [
        c.net_sharpe for c in cells
    ]
    fragility_gap = (
        float(max(friction_sharpes) - min(friction_sharpes)) if friction_sharpes else 0.0
    )
    all_sharpes = [c.net_sharpe for c in cells]
    impact_capacity_gap = (
        float(min(friction_sharpes) - min(all_sharpes)) if all_sharpes else 0.0
    )
    measured: dict[str, Any] | None = None
    if measured_cost_bound_bps is not None:
        # "If true per-side friction sits at the measured p95 bound instead of the
        # modeled base, how much Sharpe is lost?" -- a continuous, grid-free number
        # anchored to real fill evidence rather than a generic 10x-friction cell.
        bound_cm = CostModel(
            transaction_bps=float(measured_cost_bound_bps),
            slippage_bps=0.0,
            impact_coef=0.0,
        )
        bound_net = _net_return_series(model, bound_cm)
        sharpe_at_bound = _sharpe(bound_net - rf, bars_per_year)
        measured = {
            "bound_bps_per_side": float(measured_cost_bound_bps),
            "evidence": measured_cost_evidence,
            "sharpe_at_base": round(base_cell.net_sharpe, 4),
            "sharpe_at_bound": round(sharpe_at_bound, 4),
            "fragility_gap_measured": round(
                float(base_cell.net_sharpe - sharpe_at_bound), 4
            ),
        }
    return CostStressSurface(
        base=base_cell,
        cells=cells,
        fragility_gap=fragility_gap,
        impact_capacity_gap=impact_capacity_gap,
        bars_per_year=bars_per_year,
        measured=measured,
    )


def cost_stress_warning(
    surface: CostStressSurface, *, gap_threshold: float = 0.5
) -> str | None:
    """Return a single warning string when the fragility gap exceeds threshold.

    When the surface carries a measured execution-cost envelope, the warning is
    driven by the measured gap (Sharpe at base vs at the measured p95 bound):
    the generic grid's worst cell stresses friction levels the venue's own fill
    evidence rules out, so blocking on it is uncertainty the data has already
    resolved. The generic gap stays in the payload either way.
    """
    if surface.measured is not None:
        measured_gap = float(surface.measured["fragility_gap_measured"])
        if measured_gap >= gap_threshold:
            return (
                f"measured cost-stress gap = {measured_gap:.3f} >= threshold "
                f"{gap_threshold} (Sharpe {surface.measured['sharpe_at_base']} at "
                f"base cost vs {surface.measured['sharpe_at_bound']} at the measured "
                f"{surface.measured['bound_bps_per_side']} bps/side bound); "
                "headline Sharpe is cost-sensitive within the measured envelope"
            )
        return None
    if surface.fragility_gap >= gap_threshold:
        return (
            f"cost-stress fragility gap = {surface.fragility_gap:.3f} "
            f">= threshold {gap_threshold}; headline Sharpe is cost-sensitive"
        )
    return None


def cost_stress_from_returns(
    returns: pd.Series, *, bars_per_year: int = 252
) -> dict[str, Any]:
    """Lightweight cost-stress proxy for tests / non-ExecutionModel callers.

    Applies a flat per-bar cost across a fixed grid (in bps of daily return).
    """
    grid_bps = (0.0, 1.0, 2.5, 5.0, 10.0)
    sharpes: list[dict[str, float]] = []
    for bps in grid_bps:
        adjusted = returns - (bps / 10_000.0)
        sharpes.append(
            {
                "cost_bps": bps,
                "net_sharpe": round(_sharpe(adjusted.to_numpy(dtype=float), bars_per_year), 4),
            }
        )
    gap = max(c["net_sharpe"] for c in sharpes) - min(c["net_sharpe"] for c in sharpes)
    return {"cells": sharpes, "fragility_gap": round(gap, 4)}
