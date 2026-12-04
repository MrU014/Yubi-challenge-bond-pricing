"""Coupon schedule generation (backward / forward, short / long stubs, EOM)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .calendars import BusinessDayConvention, Calendar
from .dates import add_months, is_end_of_month


@dataclass(frozen=True)
class Period:
    accrual_start: date
    accrual_end: date
    ref_start: date  # notional regular period (needed for ACT/ACT ICMA)
    ref_end: date
    pay_date: date


def _ladder_backward(start: date, maturity: date, step: int, eom: bool) -> list[date]:
    """Nominal (unadjusted) dates anchored on maturity: ``[d0 <= start, ..., maturity]``."""
    flag = eom and is_end_of_month(maturity)
    dates = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -k * step, flag)
        dates.append(d)
        if d <= start:
            break
        k += 1
    dates.reverse()
    return dates


def _ladder_forward(start: date, maturity: date, step: int, eom: bool) -> list[date]:
    """Nominal dates anchored on start: ``[start, ..., d_n >= maturity]``."""
    flag = eom and is_end_of_month(start)
    dates = [start]
    k = 1
    while True:
        d = add_months(start, k * step, flag)
        dates.append(d)
        if d >= maturity:
            break
        k += 1
    return dates


def build_schedule(
    start: date,
    maturity: date,
    frequency: int,
    calendar: Calendar,
    convention: BusinessDayConvention,
    eom: bool = False,
    adjust_accrual: bool = False,
    stub: str = "short",
    rule: str = "backward",
) -> tuple[Period, ...]:
    if frequency <= 0 or 12 % frequency:
        raise ValueError(f"frequency must divide 12 (got {frequency})")
    if maturity <= start:
        raise ValueError("maturity must be after start")
    if stub not in ("short", "long"):
        raise ValueError("stub must be 'short' or 'long'")
    if rule not in ("backward", "forward"):
        raise ValueError("rule must be 'backward' or 'forward'")
    step = 12 // frequency

    bounds: list[date]
    refs: list[tuple[date, date]]
    if rule == "backward":
        ladder = _ladder_backward(start, maturity, step, eom)
        if ladder[0] == start:
            bounds = ladder
            refs = list(zip(ladder[:-1], ladder[1:]))
        elif stub == "long" and len(ladder) >= 3:
            bounds = [start] + ladder[2:]
            refs = [(ladder[1], ladder[2])] + list(zip(ladder[2:-1], ladder[3:]))
        else:
            bounds = [start] + ladder[1:]
            refs = list(zip(ladder[:-1], ladder[1:]))
            # Reference period of a short first stub = (first regular date - one tenor),
            # the market/QuantLib convention (can differ by a day from the maturity-anchored
            # ladder when month lengths clamp, e.g. 28-Feb minus 3 months = 28-Nov, not 29-Nov).
            refs[0] = (add_months(ladder[1], -step, eom and is_end_of_month(ladder[1])), ladder[1])
    else:
        ladder = _ladder_forward(start, maturity, step, eom)
        if ladder[-1] == maturity:
            bounds = ladder
            refs = list(zip(ladder[:-1], ladder[1:]))
        elif stub == "long" and len(ladder) >= 3:
            bounds = ladder[:-2] + [maturity]
            refs = list(zip(ladder[:-3], ladder[1:-2])) + [(ladder[-3], ladder[-2])]
            # last period spans two notional periods; ref = the earlier one
        else:
            bounds = ladder[:-1] + [maturity]
            refs = list(zip(ladder[:-1], ladder[1:]))

    def adj(d: date) -> date:
        return calendar.adjust(d, convention)

    periods = []
    for (s, e), (rs, re) in zip(zip(bounds[:-1], bounds[1:]), refs):
        pay = adj(e)
        if adjust_accrual:
            s, e, rs, re = adj(s), adj(e), adj(rs), adj(re)
        if e <= s:
            raise ValueError(f"degenerate accrual period {s}..{e} after adjustment")
        periods.append(Period(s, e, rs, re, pay))
    return tuple(periods)
