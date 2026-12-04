"""Independent 60-digit Decimal reference pricer (used for numerical-parity tests).

It re-derives every number from the term sheet with exact rational day counts and
``decimal`` arithmetic -- coupons, accrued interest, discount times and the
``(1 + y/f) ** -(f t)`` power -- sharing only the *date* logic (schedule) with the
float engine.  The float engine must agree to ~1e-10 per 100 face.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction

from .bond import Bond, bond_dcf, generate_cashflows

PREC = 60


def _d(x: Fraction) -> Decimal:
    return Decimal(x.numerator) / Decimal(x.denominator)


def _dr(x: float) -> Decimal:
    return Decimal(repr(float(x)))


def reference_price(bond: Bond, settle: date, y: float) -> tuple[Decimal, Decimal]:
    """Return ``(dirty, accrued)`` as Decimals."""
    with localcontext() as ctx:
        ctx.prec = PREC
        flows = [f for f in generate_cashflows(bond) if f.pay_date > settle]
        if not flows:
            raise ValueError("matured")
        amort = dict(bond.amortization)
        # recompute outstanding / coupon / principal in Decimal
        all_flows = generate_cashflows(bond)
        outstanding = Decimal(100)
        amounts: dict[date, tuple[Decimal, Decimal, Decimal]] = {}
        for i, f in enumerate(all_flows):
            rate = _dr(f.rate)
            yf = _d(bond_dcf(bond, f.accrual_start, f.accrual_end, f))
            coupon = outstanding * rate * yf
            last = i == len(all_flows) - 1
            repaid = outstanding if last else Decimal(100) * _dr(amort.get(f.accrual_end, 0.0))
            principal = outstanding * _dr(bond.redemption) / Decimal(100) if last else repaid
            amounts[f.accrual_end] = (coupon, principal, outstanding)
            outstanding -= repaid
        first = flows[0]
        if first.accrual_start < settle:
            t = _d(bond_dcf(bond, first.accrual_start, first.pay_date, first)) - _d(
                bond_dcf(bond, first.accrual_start, settle, first)
            )
        else:
            t = _d(bond_dcf(bond, settle, first.pay_date, first))
        freq = Decimal(bond.yield_frequency)
        base = Decimal(1) + _dr(y) / freq
        total = Decimal(0)
        prev = first
        for k, f in enumerate(flows):
            if k > 0:
                t += _d(bond_dcf(bond, prev.pay_date, f.pay_date, f))
            prev = f
            coupon, principal, _ = amounts[f.accrual_end]
            total += (coupon + principal) * base ** (-(freq * t))
        c0, _, out0 = amounts[first.accrual_end]
        if settle <= first.accrual_start:
            accrued = Decimal(0)
        elif settle >= first.accrual_end:
            accrued = c0
        else:
            accrued = out0 * _dr(first.rate) * _d(bond_dcf(bond, first.accrual_start, settle, first))
        return total, accrued
