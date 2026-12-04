"""Day-count conventions.

All fractions are computed *exactly* as :class:`fractions.Fraction` (integer day
counts over integer denominators).  The float engine converts with ``float()``
(correctly rounded) and the Decimal reference pricer converts to high precision,
so both engines see identical, error-free inputs.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction

from .dates import add_months, days_in_month, is_leap


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360_US = "30/360US"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


_ALIASES = {
    "ACT/360": DayCount.ACT_360,
    "ACTUAL/360": DayCount.ACT_360,
    "ACT/365": DayCount.ACT_365F,
    "ACT/365F": DayCount.ACT_365F,
    "ACT/365FIXED": DayCount.ACT_365F,
    "30/360": DayCount.THIRTY_360_US,
    "30/360US": DayCount.THIRTY_360_US,
    "30U/360": DayCount.THIRTY_360_US,
    "BONDBASIS": DayCount.THIRTY_360_US,
    "30E/360": DayCount.THIRTY_E_360,
    "30/360E": DayCount.THIRTY_E_360,
    "EUROBONDBASIS": DayCount.THIRTY_E_360,
    "ACT/ACT": DayCount.ACT_ACT_ISDA,
    "ACT/ACT ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT ISMA": DayCount.ACT_ACT_ICMA,
}


def parse_daycount(value: str | DayCount) -> DayCount:
    if isinstance(value, DayCount):
        return value
    key = str(value).strip().upper().replace("_", " ")
    try:
        return _ALIASES[key]
    except KeyError as exc:
        raise ValueError(f"unknown day-count convention: {value!r}") from exc


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and d.day == days_in_month(d.year, 2)


def _thirty_360_days(d1: date, d2: date, dc: DayCount) -> int:
    dd1, dd2 = d1.day, d2.day
    if dc is DayCount.THIRTY_E_360:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:  # 30/360 US (NASD) with end-of-February rules
        if _is_last_feb(d1) and _is_last_feb(d2):
            dd2 = 30
        if _is_last_feb(d1) or dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> Fraction:
    if d1.year == d2.year:
        return Fraction((d2 - d1).days, 366 if is_leap(d1.year) else 365)
    first = Fraction((date(d1.year + 1, 1, 1) - d1).days, 366 if is_leap(d1.year) else 365)
    last = Fraction((d2 - date(d2.year, 1, 1)).days, 366 if is_leap(d2.year) else 365)
    return first + (d2.year - d1.year - 1) + last


def _act_act_icma(d1: date, d2: date, rs: date, re: date, freq: int) -> Fraction:
    """ICMA (ISMA) fraction with reference period ``[rs, re]``.

    Long stubs (``d1 < rs`` or ``d2 > re``) are split at the notional regular
    coupon dates, each piece measured against its own reference period.
    """
    if d1 == d2:
        return Fraction(0)
    if d1 > d2:
        return -_act_act_icma(d2, d1, rs, re, freq)
    step = 12 // freq
    if d1 < rs:
        prev = add_months(rs, -step)
        return _act_act_icma(d1, rs, prev, rs, freq) + _act_act_icma(rs, d2, rs, re, freq)
    if d2 > re:
        nxt = add_months(re, step)
        return _act_act_icma(d1, re, rs, re, freq) + _act_act_icma(re, d2, re, nxt, freq)
    return Fraction((d2 - d1).days, freq * (re - rs).days)


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
) -> Fraction:
    """Exact year fraction between ``d1`` and ``d2`` (negative if ``d2 < d1``)."""
    if d1 == d2:
        return Fraction(0)
    if d1 > d2:
        return -year_fraction(dc, d2, d1, ref_start, ref_end, freq)
    if dc is DayCount.ACT_360:
        return Fraction((d2 - d1).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((d2 - d1).days, 365)
    if dc in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360):
        return Fraction(_thirty_360_days(d1, d2, dc), 360)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT ICMA needs ref_start, ref_end and frequency")
        return _act_act_icma(d1, d2, ref_start, ref_end, freq)
    raise ValueError(f"unsupported day count {dc}")

