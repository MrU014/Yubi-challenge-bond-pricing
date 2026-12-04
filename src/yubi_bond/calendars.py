"""Business-day calendars and date-adjustment conventions.

Built-in calendars
------------------
``NULL``      every day is a business day (used for parity tests / unadjusted)
``WEEKENDS``  Saturday and Sunday only
``US``        US federal-reserve settlement holidays (rule based, observed rules)
``INDIA``     weekends + the fixed-date national holidays (26-Jan, 15-Aug, 2-Oct,
              25-Dec).  Lunar/regional holidays (Diwali, Holi, Eid ...) change every
              year and are NOT computable by rule: supply them through
              ``Bond.holidays`` / ``extra_holidays`` (see ``data/``).
"""

from __future__ import annotations

from datetime import date, timedelta
from enum import Enum
from functools import lru_cache

from .dates import days_in_month


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


def parse_convention(value: str | BusinessDayConvention) -> BusinessDayConvention:
    if isinstance(value, BusinessDayConvention):
        return value
    key = str(value).strip().upper().replace(" ", "_")
    try:
        return BusinessDayConvention(key)
    except ValueError as exc:
        raise ValueError(f"unknown business-day convention: {value!r}") from exc


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th ``weekday`` (Mon=0) of the month; n=-1 means last."""
    if n > 0:
        first = date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        return first + timedelta(days=offset + 7 * (n - 1))
    last = date(year, month, days_in_month(year, month))
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _us_holidays(year: int) -> frozenset[date]:
    hol = {
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. day
        _nth_weekday(year, 2, 0, 3),  # Presidents' day
        _nth_weekday(year, 5, 0, -1),  # Memorial day
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),  # Labor day
        _nth_weekday(year, 10, 0, 2),  # Columbus day
        _observed(date(year, 11, 11)),
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),
    }
    ny = date(year, 1, 1)
    if ny.weekday() != 5:
        hol.add(_observed(ny))
    if date(year, 12, 31).weekday() == 4:  # next year's 1-Jan falls on Saturday -> observed Fri 31-Dec
        hol.add(date(year, 12, 31))
    if year >= 2022:
        hol.add(_observed(date(year, 6, 19)))
    return frozenset(hol)


def _india_holidays(year: int) -> frozenset[date]:
    return frozenset(date(year, m, d) for m, d in ((1, 26), (8, 15), (10, 2), (12, 25)))


class Calendar:
    def __init__(self, name: str, weekend: bool, rule=None, extra: frozenset[date] = frozenset()):
        self.name = name
        self._weekend = weekend
        self._rule = rule
        self._extra = extra
        self._cache: dict[int, frozenset[date]] = {}

    def _holidays(self, year: int) -> frozenset[date]:
        if self._rule is None:
            return frozenset()
        h = self._cache.get(year)
        if h is None:
            h = self._cache[year] = self._rule(year)
        return h

    def is_business_day(self, d: date) -> bool:
        if self._weekend and d.weekday() >= 5:
            return False
        if d in self._extra:
            return False
        return d not in self._holidays(d.year)

    def following(self, d: date) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=1)
        return d

    def preceding(self, d: date) -> date:
        while not self.is_business_day(d):
            d -= timedelta(days=1)
        return d

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        c = convention
        if c is BusinessDayConvention.UNADJUSTED:
            return d
        if c is BusinessDayConvention.FOLLOWING:
            return self.following(d)
        if c is BusinessDayConvention.PRECEDING:
            return self.preceding(d)
        if c is BusinessDayConvention.MODIFIED_FOLLOWING:
            f = self.following(d)
            return f if f.month == d.month else self.preceding(d)
        if c is BusinessDayConvention.MODIFIED_PRECEDING:
            p = self.preceding(d)
            return p if p.month == d.month else self.following(d)
        raise ValueError(f"unsupported convention {convention}")


_BUILTIN = {
    "NULL": (False, None),
    "WEEKENDS": (True, None),
    "US": (True, _us_holidays),
    "INDIA": (True, _india_holidays),
}


@lru_cache(maxsize=256)
def get_calendar(name: str, extra_holidays: tuple[date, ...] = ()) -> Calendar:
    key = name.strip().upper()
    if key not in _BUILTIN:
        raise ValueError(f"unknown calendar {name!r}; choose from {sorted(_BUILTIN)}")
    weekend, rule = _BUILTIN[key]
    return Calendar(key, weekend, rule, frozenset(extra_holidays))
