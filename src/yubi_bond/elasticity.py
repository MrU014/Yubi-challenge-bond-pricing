"""Price elasticity of demand for primary issuance / order books.

Demand model: constant elasticity  ``Q(P) = A * P**(-eps)``  fitted by OLS on
``ln Q = ln A - eps * ln P``.  The bond engine links price and yield, so the
yield semi-elasticity of demand follows from the chain rule::

    dlnQ/dy = (dlnQ/dlnP) * (dlnP/dy) = (-eps) * (-D_mod) = eps * D_mod
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


class DemandFitError(ValueError):
    pass


def _t_crit_975(df: int) -> float:
    """Two-sided 95% Student-t critical value (Cornish-Fisher expansion, df >= 2)."""
    z = 1.959963984540054
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


@dataclass(frozen=True)
class DemandCurve:
    scale: float  # A
    elasticity: float  # eps (positive = demand falls as price rises)
    std_err: float
    ci95: tuple[float, float]
    r2: float
    n: int

    def quantity(self, price: float) -> float:
        return self.scale * price ** (-self.elasticity)

    def price_for_quantity(self, quantity: float) -> float:
        if quantity <= 0 or self.elasticity <= 0:
            raise DemandFitError("need quantity > 0 and elasticity > 0")
        return (self.scale / quantity) ** (1.0 / self.elasticity)


def fit_demand(prices: Sequence[float], quantities: Sequence[float]) -> DemandCurve:
    p = np.asarray(prices, dtype=np.float64)
    q = np.asarray(quantities, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1:
        raise DemandFitError("prices and quantities must be 1-D of equal length")
    keep = np.isfinite(p) & np.isfinite(q) & (p > 0) & (q > 0)
    p, q = p[keep], q[keep]
    n = p.size
    if n < 4:
        raise DemandFitError("need at least 4 valid (price, quantity) observations")
    x, y = np.log(p), np.log(q)
    sxx = float(np.sum((x - x.mean()) ** 2))
    if sxx <= 1e-18:
        raise DemandFitError("prices are constant; elasticity is unidentified")
    slope = float(np.sum((x - x.mean()) * (y - y.mean())) / sxx)
    intercept = float(y.mean() - slope * x.mean())
    resid = y - (intercept + slope * x)
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    s2 = sse / (n - 2)
    se = math.sqrt(s2 / sxx)
    tc = _t_crit_975(n - 2)
    eps = -slope
    return DemandCurve(
        scale=math.exp(intercept),
        elasticity=eps,
        std_err=se,
        ci95=(eps - tc * se, eps + tc * se),
        r2=1.0 - sse / sst if sst > 0 else 1.0,
        n=n,
    )


def yield_semi_elasticity(curve: DemandCurve, modified_duration: float) -> float:
    """``dlnQ/dy`` (per unit yield).  Multiply by 1e-4 for a 1bp move."""
    return curve.elasticity * modified_duration


@dataclass(frozen=True)
class IssuePlan:
    price: float
    quantity_sold: float
    proceeds: float
    binding: str  # which constraint determines the price


def optimal_issue_price(curve: DemandCurve, supply: float, p_min: float, p_max: float) -> IssuePlan:
    """Maximise proceeds ``P * min(Q(P), supply)`` over ``[p_min, p_max]``.

    For ``P <= P_clear`` (demand >= supply) proceeds rise linearly with P, beyond it
    they follow ``A * P**(1-eps)`` (monotone), so the optimum is one of
    ``{clip(P_clear), p_min, p_max}``.
    """
    if not (0 < p_min < p_max) or supply <= 0:
        raise DemandFitError("need 0 < p_min < p_max and supply > 0")
    clear = curve.price_for_quantity(supply)
    cands = {"supply-cap": min(max(clear, p_min), p_max), "p_min": p_min, "p_max": p_max}

    def proceeds(price: float) -> float:
        return price * min(curve.quantity(price), supply)

    price = max(cands.values(), key=proceeds)
    if clear > p_max:
        binding = "p_max (demand exceeds supply even at the upper price bound)"
    elif clear < p_min:
        binding = "p_min (demand below supply even at the lower price bound)"
    elif price == clear:
        binding = "market-clearing (demand == supply)"
    else:
        binding = "price bound"
    return IssuePlan(price, min(curve.quantity(price), supply), proceeds(price), binding)
