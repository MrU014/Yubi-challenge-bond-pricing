"""Yield solver: safeguarded Newton (bracketing + bisection fallback).

Dirty price is strictly decreasing and convex in ``y`` on ``(-f, inf)``, so the
root is unique whenever it exists.  Every iteration keeps a bracket
``[lo, hi]``; a Newton step that leaves the bracket (or is non-finite) is replaced
by bisection, so convergence is guaranteed and the result is deterministic.
"""

from __future__ import annotations

import math

from .pricing import Prepared, PricingError, dirty_price, price_and_derivs


class YieldNotFound(PricingError):
    """No yield reproduces the requested price."""


def solve_yield(
    p: Prepared,
    clean: float,
    guess: float = 0.05,
    tol: float = 1e-14,
    max_iter: int = 200,
    y_max: float = 100.0,
) -> float:
    if not math.isfinite(clean) or clean <= 0:
        raise YieldNotFound(f"{p.bond_id}: clean price must be positive and finite (got {clean})")
    target = clean + p.accrued
    f = p.freq
    lo = -f * (1.0 - 1e-9)
    hi = 1.0
    # expand hi until price(hi) <= target
    while dirty_price(p, hi) > target:
        hi *= 2.0
        if hi > y_max:
            raise YieldNotFound(f"{p.bond_id}: price {clean} too low for any yield <= {y_max}")
    if dirty_price(p, lo) < target:
        raise YieldNotFound(f"{p.bond_id}: price {clean} too high for any yield > -{f}")
    y = min(max(guess, lo + 1e-6), hi)
    for _ in range(max_iter):
        price, d1, _ = price_and_derivs(p, y)
        diff = price - target
        if diff == 0.0:
            return y
        if diff > 0:
            lo = y
        else:
            hi = y
        step_ok = d1 != 0.0 and math.isfinite(d1)
        y_new = y - diff / d1 if step_ok else float("nan")
        if not (math.isfinite(y_new) and lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) <= tol * max(1.0, abs(y)):
            return y_new
        y = y_new
    raise YieldNotFound(f"{p.bond_id}: solver did not converge")
