"""Zero-curve bootstrap and z-spread.

Discount factors are interpolated log-linearly in time (piecewise-flat forward
rates), which keeps the curve arbitrage-free whenever pillar DFs are decreasing.
Curve time is ACT/365F years from the valuation (settlement) date.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .pricing import Prepared, PricingError


class CurveError(PricingError):
    pass


def _t365(valuation: date, d: date) -> float:
    return (d - valuation).days / 365.0


@dataclass(frozen=True)
class ZeroCurve:
    valuation: date
    times: np.ndarray  # strictly increasing, times[0] == 0
    dfs: np.ndarray  # dfs[0] == 1

    def __post_init__(self) -> None:
        if self.times.size < 2 or self.times[0] != 0.0 or self.dfs[0] != 1.0:
            raise CurveError("curve needs a t=0 anchor and at least one pillar")
        if not np.all(np.diff(self.times) > 0):
            raise CurveError("curve times must be strictly increasing")
        if not np.all(self.dfs > 0) or not np.all(np.isfinite(self.dfs)):
            raise CurveError("discount factors must be positive and finite")

    def df(self, t: np.ndarray | float) -> np.ndarray | float:
        t_arr = np.asarray(t, dtype=np.float64)
        logd = np.log(self.dfs)
        out = np.exp(np.interp(t_arr, self.times, logd))
        # flat-forward extrapolation beyond the last pillar
        last_t, last_ld = self.times[-1], logd[-1]
        slope = (logd[-1] - logd[-2]) / (self.times[-1] - self.times[-2])
        beyond = t_arr > last_t
        out = np.where(beyond, np.exp(last_ld + slope * (t_arr - last_t)), out)
        return float(out) if np.ndim(t) == 0 else out

    def zero_rate(self, t: float) -> float:
        """Continuously compounded zero rate."""
        return -math.log(self.df(t)) / t


def _flow_times(p: Prepared, valuation: date) -> np.ndarray:
    return np.array([_t365(valuation, f.pay_date) for f in p.flows])


def price_on_curve(p: Prepared, curve: ZeroCurve, z_spread: float = 0.0) -> float:
    """Dirty price: sum CF_i * DF(t_i) * exp(-z * t_i)."""
    t = _flow_times(p, curve.valuation)
    return float(np.sum(p.cf * np.asarray(curve.df(t)) * np.exp(-z_spread * t)))


def bootstrap(valuation: date, instruments: Sequence[tuple[Prepared, float]]) -> ZeroCurve:
    """Bootstrap pillars at each instrument's final payment date.

    ``instruments`` are ``(prepared_bond, dirty_price)`` with distinct maturities.
    Each new pillar DF is found by bisection (monotone: price rises with DF_T).
    """
    items = sorted(instruments, key=lambda it: it[0].flows[-1].pay_date)
    times = [0.0]
    dfs = [1.0]
    for p, dirty in items:
        if not (math.isfinite(dirty) and dirty > 0):
            raise CurveError(f"{p.bond_id}: dirty price must be positive")
        t_flows = _flow_times(p, valuation)
        t_last = float(t_flows[-1])
        if t_last <= times[-1]:
            raise CurveError(f"{p.bond_id}: maturity not after previous pillar (duplicate maturities?)")
        lt = np.array(times)
        ld = np.log(np.array(dfs))

        def value(df_t: float) -> float:
            lt2 = np.append(lt, t_last)
            ld2 = np.append(ld, math.log(df_t))
            dfv = np.exp(np.interp(t_flows, lt2, ld2))
            return float(np.sum(p.cf * dfv))

        lo, hi = 1e-12, 10.0
        if not (value(lo) < dirty < value(hi)):
            raise CurveError(f"{p.bond_id}: price {dirty} not attainable by any positive discount factor")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if value(mid) < dirty:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-16 * mid:
                break
        times.append(t_last)
        dfs.append(0.5 * (lo + hi))
    return ZeroCurve(valuation, np.array(times), np.array(dfs))


def z_spread(p: Prepared, curve: ZeroCurve, dirty: float) -> float:
    """Continuous spread ``z`` such that the spread-shifted curve reprices ``dirty``."""
    if not (math.isfinite(dirty) and dirty > 0):
        raise CurveError(f"{p.bond_id}: dirty price must be positive")
    lo, hi = -1.0, 10.0
    f_lo, f_hi = price_on_curve(p, curve, lo) - dirty, price_on_curve(p, curve, hi) - dirty
    if f_lo < 0 or f_hi > 0:
        raise CurveError(f"{p.bond_id}: z-spread outside [{lo}, {hi}]")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if price_on_curve(p, curve, mid) > dirty:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)
