"""Term-sheet model and cash-flow generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache

from .calendars import BusinessDayConvention, get_calendar, parse_convention
from .daycount import DayCount, parse_daycount, year_fraction
from .schedule import Period, build_schedule

_VALID_FREQ = (0, 1, 2, 3, 4, 6, 12)  # 0 = zero-coupon


class TermSheetError(ValueError):
    """Raised for an invalid / inconsistent term sheet."""


@dataclass(frozen=True)
class Bond:
    """Fixed-rate bond term sheet.  Prices are quoted per 100 of original face.

    ``coupon_rate`` is the nominal annual rate (0.0725 = 7.25%).  ``frequency`` is
    coupons per year (0 for a zero-coupon bond).  ``amortization`` is a tuple of
    ``(date, fraction_of_original_face)`` principal repayments that must fall on
    coupon dates; the remainder is repaid at maturity at ``redemption`` per 100.
    ``step_ups`` is a tuple of ``(date, new_annual_rate)`` effective for accrual
    periods starting on or after ``date``.
    """

    bond_id: str
    issue_date: date
    maturity: date
    coupon_rate: float
    frequency: int
    daycount: DayCount
    convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: str = "WEEKENDS"
    holidays: tuple[date, ...] = ()
    eom: bool = False
    adjust_accrual: bool = False
    stub: str = "short"
    rule: str = "backward"
    redemption: float = 100.0
    amortization: tuple[tuple[date, float], ...] = ()
    step_ups: tuple[tuple[date, float], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "daycount", parse_daycount(self.daycount))
        object.__setattr__(self, "convention", parse_convention(self.convention))
        get_calendar(self.calendar, self.holidays)  # raises ValueError on an unknown calendar
        if self.stub not in ("short", "long") or self.rule not in ("backward", "forward"):
            raise TermSheetError(f"{self.bond_id}: stub must be short|long and rule backward|forward")
        if not self.bond_id:
            raise TermSheetError("bond_id is required")
        if self.maturity <= self.issue_date:
            raise TermSheetError(f"{self.bond_id}: maturity must be after issue date")
        if self.frequency not in _VALID_FREQ:
            raise TermSheetError(f"{self.bond_id}: frequency must be one of {_VALID_FREQ}")
        if not math.isfinite(self.coupon_rate) or self.coupon_rate < 0 or self.coupon_rate > 1:
            raise TermSheetError(f"{self.bond_id}: coupon_rate must be in [0, 1]")
        if not math.isfinite(self.redemption) or self.redemption <= 0:
            raise TermSheetError(f"{self.bond_id}: redemption must be > 0")
        if self.frequency == 0:
            if self.coupon_rate != 0 or self.amortization or self.step_ups:
                raise TermSheetError(f"{self.bond_id}: zero-coupon bond cannot have coupons/amortization")
            if self.daycount is DayCount.ACT_ACT_ICMA:
                raise TermSheetError(f"{self.bond_id}: ACT/ACT ICMA needs a coupon frequency")
        total = 0.0
        for d, frac in self.amortization:
            if not (0 < frac < 1) or not math.isfinite(frac):
                raise TermSheetError(f"{self.bond_id}: amortization fraction must be in (0,1)")
            if not (self.issue_date < d < self.maturity):
                raise TermSheetError(f"{self.bond_id}: amortization date {d} outside (issue, maturity)")
            total += frac
        if total >= 1:
            raise TermSheetError(f"{self.bond_id}: amortization fractions must sum to < 1")
        if len({d for d, _ in self.amortization}) != len(self.amortization):
            raise TermSheetError(f"{self.bond_id}: duplicate amortization dates")
        for _, r in self.step_ups:
            if not math.isfinite(r) or r < 0 or r > 1:
                raise TermSheetError(f"{self.bond_id}: step-up rate must be in [0, 1]")

    @property
    def yield_frequency(self) -> int:
        """Compounding frequency of the quoted yield (annual for zero-coupons)."""
        return self.frequency if self.frequency else 1


@dataclass(frozen=True)
class CashFlow:
    pay_date: date
    accrual_start: date
    accrual_end: date
    ref_start: date
    ref_end: date
    rate: float
    outstanding: float  # notional outstanding during the period (per 100 face)
    coupon: float
    principal: float

    @property
    def amount(self) -> float:
        return self.coupon + self.principal


def _rate_for(bond: Bond, accrual_start: date) -> float:
    rate = bond.coupon_rate
    for d, r in sorted(bond.step_ups):
        if accrual_start >= d:
            rate = r
    return rate


def bond_dcf(bond: Bond, d1: date, d2: date, p: Period | CashFlow) -> Fraction:
    return year_fraction(bond.daycount, d1, d2, p.ref_start, p.ref_end, bond.frequency or None)


@lru_cache(maxsize=8192)
def generate_cashflows(bond: Bond) -> tuple[CashFlow, ...]:
    cal = get_calendar(bond.calendar, bond.holidays)
    if bond.frequency == 0:
        pay = cal.adjust(bond.maturity, bond.convention)
        return (
            CashFlow(pay, bond.issue_date, bond.maturity, bond.issue_date, bond.maturity, 0.0, 100.0, 0.0, bond.redemption),
        )
    periods = build_schedule(
        bond.issue_date,
        bond.maturity,
        bond.frequency,
        cal,
        bond.convention,
        eom=bond.eom,
        adjust_accrual=bond.adjust_accrual,
        stub=bond.stub,
        rule=bond.rule,
    )
    ends = {p.accrual_end for p in periods[:-1]}
    amort = dict(bond.amortization)
    unknown = set(amort) - ends
    if unknown:
        raise TermSheetError(f"{bond.bond_id}: amortization dates not on coupon dates: {sorted(unknown)}")
    outstanding = 100.0
    flows = []
    for i, p in enumerate(periods):
        rate = _rate_for(bond, p.accrual_start)
        yf = float(bond_dcf(bond, p.accrual_start, p.accrual_end, p))
        coupon = outstanding * rate * yf
        if i == len(periods) - 1:
            principal = outstanding * bond.redemption / 100.0
            repaid = outstanding
        else:
            repaid = 100.0 * amort.get(p.accrual_end, 0.0)
            principal = repaid
        flows.append(
            CashFlow(p.pay_date, p.accrual_start, p.accrual_end, p.ref_start, p.ref_end, rate, outstanding, coupon, principal)
        )
        outstanding -= repaid
    return tuple(flows)
