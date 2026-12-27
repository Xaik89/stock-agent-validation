from __future__ import annotations


import numpy as np
import pandas as pd

from validation_lab.factor_attribution import (
    factor_attribution,
)


def test_factor_attribution_recovers_known_betas() -> None:
    rng = np.random.default_rng(0)
    n = 500
    idx = pd.date_range("2021-01-04", periods=n, freq="B")
    mkt = pd.Series(rng.normal(0.0004, 0.01, n), index=idx)
    size = pd.Series(rng.normal(0.0, 0.008, n), index=idx)
    factors = pd.DataFrame({"MKT": mkt, "SIZE": size})
    # y = 1.5*MKT - 0.5*SIZE + tiny noise, no alpha.
    y = 1.5 * mkt - 0.5 * size + pd.Series(rng.normal(0.0, 0.002, n), index=idx)

    res = factor_attribution(y, factors, periods_per_year=252)
    assert res["status"] == "ok"
    assert res["n_obs"] == n
    assert abs(res["factors"]["MKT"]["beta"] - 1.5) < 0.05
    assert abs(res["factors"]["SIZE"]["beta"] + 0.5) < 0.05
    assert res["factors"]["MKT"]["tstat"] > 5.0
    assert abs(res["alpha_tstat"]) < 2.0  # no real alpha
    assert res["r_squared"] > 0.9
    assert res["dominant_factor"] == "MKT"


def test_factor_attribution_isolates_pure_alpha() -> None:
    rng = np.random.default_rng(1)
    n = 400
    idx = pd.date_range("2021-01-04", periods=n, freq="B")
    factors = pd.DataFrame(
        {
            "MKT": rng.normal(0.0004, 0.01, n),
            "SIZE": rng.normal(0.0, 0.008, n),
        },
        index=idx,
    )
    # Constant daily alpha, no factor exposure.
    y = pd.Series(0.0008, index=idx) + pd.Series(rng.normal(0.0, 0.001, n), index=idx)

    res = factor_attribution(y, factors, periods_per_year=252)
    assert res["status"] == "ok"
    assert res["alpha_tstat"] > 5.0
    assert abs(res["alpha_annual"] - 0.0008 * 252) < 0.02
    assert abs(res["factors"]["MKT"]["beta"]) < 0.1
    assert res["r_squared"] < 0.1


def test_factor_attribution_skips_short_or_empty_input() -> None:
    idx = pd.date_range("2021-01-04", periods=10, freq="B")
    short = pd.Series(np.zeros(10), index=idx)
    factors = pd.DataFrame({"MKT": np.zeros(10)}, index=idx)
    assert factor_attribution(short, factors)["status"].startswith("skipped")
    assert factor_attribution(short, pd.DataFrame())["status"].startswith("skipped")
