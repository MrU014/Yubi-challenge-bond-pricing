"""Calendar-date helpers shared by day-count, schedule and calendar modules."""

from __future__ import annotations

import calendar as _pycal
from datetime import date, timedelta


def is_leap(year: int) -> bool:
    return _pycal.isleap(year)


_DIM = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def days_in_month(year: int, month: int) -> int:
    if month == 2 and _pycal.isleap(year):
        return 29
    return _DIM[month - 1]


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, n: int, eom: bool = False) -> date:
    """Shift ``d`` by ``n`` months, clamping the day to the target month length.

    With ``eom=True`` a date that is the last day of its month stays on the last
    day of the target month (so 28-Feb + 12 months = 28-Feb, but 29-Feb-2024 + 12
    months = 28-Feb-2025 and 28-Feb-2025 + 12m with eom = 28-Feb, etc.).
    """
    total = d.year * 12 + (d.month - 1) + n
    year, month0 = divmod(total, 12)
    month = month0 + 1
    last = days_in_month(year, month)
    if eom and is_end_of_month(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))


def add_days(d: date, n: int) -> date:
    return d + timedelta(days=n)
