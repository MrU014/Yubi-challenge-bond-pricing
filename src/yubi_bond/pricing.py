"""Single-bond pricing, accrued interest and risk measures.

Model
-----
With settlement date ``s``, remaining cash flows ``CF_i`` paid at ``p_i`` and a
yield ``y`` compounded ``f`` times a year::

    t_1 = dcf(s, p_1),   t_i = t_{i-1} + dcf(p_{i-1}, p_i)          (exact rationals)
    P_dirty(y) = sum_i CF_i * (1 + y/f) ** (-f * t_i)
    P_clean    = P_dirty - accrued

which is the ISMA/Street "compounded" convention; chaining the discount factor
period by period is what makes ACT/ACT-ICMA reduce to ``w + i`` exponents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np

from .numerics import seqsum
from .bond import Bond, CashFlow, bond_dcf, generate_cashflows


_EXP_CAP = 700.0  # exp(700) ~ 1e304: keeps 0 * huge finite (never 0 * inf = NaN)


class MaturedBondError(ValueError):
    """Settlement is on/after the last payment date."""


class PricingError(ValueError):
    """Invalid pricing input (e.g. yield <= -frequency)."""


@dataclass(frozen=True)
class Prepared:
    bond_id: str
    settle: date
    freq: int  # yield compounding frequency
    cf: np.ndarray  # remaining cash-flow amounts (float64)
    t: np.ndarray  # cumulative discount times in years (float64)
    accrued: float
    flows: tuple[CashFlow, ...]


def prepare(bond: Bond, settle: date) -> Prepared:
    flows = tuple(f for f in generate_cashflows(bond) if f.pay_date > settle)
    if not flows:
        raise MaturedBondError(f"{bond.bond_id}: settlement {settle} is on/after final payment")
    first = flows[0]
    # First discount time.  Measured from the start of the current accrual period
    # (t = dcf(start, pay) - dcf(start, settle)), which equals dcf(settle, pay) for
    # additive conventions and matches the market (QuantLib) treatment of 30/360
    # day-clipping when settlement falls inside a period.  Exact rationals, rounded
    # to float once.
    if first.accrual_start < settle:
        acc = bond_dcf(bond, first.accrual_start, first.pay_date, first) - bond_dcf(
            bond, first.accrual_start, settle, first
        )
    else:
        acc = bond_dcf(bond, settle, first.pay_date, first)
    times = [float(acc)]
    for prev, f in zip(flows, flows[1:]):
        acc += bond_dcf(bond, prev.pay_date, f.pay_date, f)
        times.append(float(acc))
    if settle <= first.accrual_start:
        accrued = 0.0
    elif settle >= first.accrual_end:
        accrued = first.coupon
    else:
        accrued = first.outstanding * first.rate * float(bond_dcf(bond, first.accrual_start, settle, first))
    return Prepared(
        bond_id=bond.bond_id,
        settle=settle,
        freq=bond.yield_frequency,
        cf=np.array([f.amount for f in flows], dtype=np.float64),
        t=np.array(times, dtype=np.float64),
        accrued=accrued,
        flows=flows,
    )


def dirty_price(p: Prepared, y: float) -> float:
    f = p.freq
    if not y > -f:
        raise PricingError(f"yield {y} must be > -{f}")
    with np.errstate(over="ignore"):
        return float(seqsum((p.cf * np.exp(np.minimum(-f * p.t * np.log1p(y / f), _EXP_CAP)))[:, None])[0])


def clean_price(p: Prepared, y: float) -> float:
    return dirty_price(p, y) - p.accrued


def price_and_derivs(p: Prepared, y: float) -> tuple[float, float, float]:
    """Return ``(P, dP/dy, d2P/dy2)`` of the dirty price."""
    f = p.freq
    if not y > -f:
        raise PricingError(f"yield {y} must be > -{f}")
    n = f * p.t
    base = 1.0 + y / f
    with np.errstate(over="ignore", invalid="ignore"):
        pv = p.cf * np.exp(np.minimum(-n * np.log(base), _EXP_CAP))
        price = float(seqsum(pv[:, None])[0])
        d1 = float(-seqsum((n * pv)[:, None])[0] / (f * base))
        d2 = float(seqsum((n * (n + 1.0) * pv)[:, None])[0] / (f * f * base * base))
    return price, d1, d2


@dataclass(frozen=True)
class Risk:
    dirty: float
    clean: float
    accrued: float
    macaulay: float  # years
    modified: float  # years
    convexity: float  # years^2
    dv01: float  # price change per 1bp (per 100 face), positive number


def risk(p: Prepared, y: float) -> Risk:
    price, d1, d2 = price_and_derivs(p, y)
    mod = -d1 / price
    mac = mod * (1.0 + y / p.freq)
    return Risk(
        dirty=price,
        clean=price - p.accrued,
        accrued=p.accrued,
        macaulay=mac,
        modified=mod,
        convexity=d2 / price,
        dv01=-d1 * 1e-4,
    )


def is_finite_positive(x: float) -> bool:
    return math.isfinite(x) and x > 0
