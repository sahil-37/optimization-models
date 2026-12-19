"""Part II: Markowitz mean-variance portfolio optimisation.

    minimise   w' Σ w
    subject to Σ w_i = 1,  μ' w >= target,  w >= 0   (long-only, fully invested)

Solved with SLSQP (the problem is a small convex QP; Σ is positive definite).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import data


@dataclass
class Portfolio:
    weights: np.ndarray
    expected_return: float
    variance: float

    @property
    def volatility(self) -> float:
        return float(np.sqrt(self.variance))


def min_variance(
    target: float | None = None,
    mu: np.ndarray = data.EXPECTED_RETURN,
    cov: np.ndarray = data.COVARIANCE,
    exclude: list[int] | None = None,
) -> Portfolio:
    """Minimum-variance long-only portfolio, optionally with a minimum return.

    ``target=None`` gives the global minimum-variance portfolio.
    ``exclude`` lists asset indices forced to zero weight.
    """
    n = len(mu)
    bounds = [(0.0, 1.0)] * n
    for k in exclude or []:
        bounds[k] = (0.0, 0.0)

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}]
    if target is not None:
        cons.append({"type": "ineq", "fun": lambda w: w @ mu - target, "jac": lambda w: mu})

    x0 = np.array([0.0 if b == (0.0, 0.0) else 1.0 for b in bounds])
    x0 /= x0.sum()
    res = minimize(
        lambda w: w @ cov @ w,
        x0,
        jac=lambda w: 2 * cov @ w,
        bounds=bounds,
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 2000},
    )
    if not res.success:
        raise RuntimeError(f"target={target}: {res.message}")
    w = np.clip(res.x, 0, None)
    w /= w.sum()
    return Portfolio(weights=w, expected_return=float(w @ mu), variance=float(w @ cov @ w))


def frontier(
    targets: np.ndarray,
    exclude: list[int] | None = None,
) -> pd.DataFrame:
    """Efficient frontier: one minimum-variance portfolio per target return."""
    rows = []
    for t in targets:
        p = min_variance(t, exclude=exclude)
        rows.append({"target": t, "return": p.expected_return, "variance": p.variance,
                     "volatility": p.volatility, **dict(zip(data.ASSETS, p.weights))})
    return pd.DataFrame(rows)


def risk_contributions(w: np.ndarray, cov: np.ndarray = data.COVARIANCE) -> pd.Series:
    """Share of portfolio variance attributable to each asset (sums to 1).

    RC_i = w_i (Σ w)_i / (w' Σ w). A negative share means the asset lowers total
    risk: it hedges the rest of the portfolio.
    """
    marginal = cov @ w
    return pd.Series(w * marginal / (w @ cov @ w), index=data.ASSETS)
