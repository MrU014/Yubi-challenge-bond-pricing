from datetime import date
from fractions import Fraction

import pytest
from hypothesis import given, strategies as st

from conftest import DATES, ql_daycount, qd
from yubi_bond.daycount import DayCount, parse_daycount, year_fraction

NON_ICMA = [d for d in DayCount if d is not DayCount.ACT_ACT_ICMA]


@pytest.mark.parametrize("dc", NON_ICMA)
@given(a=DATES, b=DATES)
def test_matches_quantlib(ql, dc, a, b):
    a, b = sorted([a, b])  # QuantLib's 30/360 is not antisymmetric for reversed dates; we define it to be
    got = float(year_fraction(dc, a, b))
    want = ql_daycount(ql, dc).yearFraction(qd(ql, a), qd(ql, b))
    assert abs(got - want) < 1e-12


@pytest.mark.parametrize("dc", NON_ICMA)
@given(a=DATES, b=DATES)
def test_antisymmetric_and_zero(dc, a, b):
    assert year_fraction(dc, a, b) == -year_fraction(dc, b, a)
    assert year_fraction(dc, a, a) == 0


@given(a=DATES, b=DATES, c=DATES)
def test_act_conventions_additive(a, b, c):
    a, b, c = sorted([a, b, c])
    for dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        assert year_fraction(dc, a, b) + year_fraction(dc, b, c) == year_fraction(dc, a, c)


def test_exact_rationals():
    assert year_fraction(DayCount.ACT_360, date(2024, 1, 1), date(2024, 7, 1)) == Fraction(182, 360)
    assert isinstance(year_fraction(DayCount.THIRTY_360_US, date(2024, 1, 31), date(2024, 3, 31)), Fraction)


def test_30_360_end_of_february_rules():
    us = DayCount.THIRTY_360_US
    # last day of Feb to last day of Feb: both treated as 30 -> exactly one year
    assert year_fraction(us, date(2023, 2, 28), date(2024, 2, 29)) == 1
    assert year_fraction(us, date(2024, 2, 29), date(2025, 2, 28)) == 1
    assert year_fraction(DayCount.THIRTY_E_360, date(2024, 1, 31), date(2024, 3, 31)) == Fraction(60, 360)


def test_act_act_isda_leap_split():
    # 2023-07-01 -> 2024-07-01 : 184/365 + 182/366
    got = year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 7, 1), date(2024, 7, 1))
    assert got == Fraction(184, 365) + Fraction(182, 366)


def test_icma_regular_period_is_exactly_one_over_freq():
    d = DayCount.ACT_ACT_ICMA
    for f, (s, e) in {2: (date(2024, 1, 15), date(2024, 7, 15)), 4: (date(2024, 2, 29), date(2024, 5, 29)), 1: (date(2023, 3, 1), date(2024, 3, 1))}.items():
        assert year_fraction(d, s, e, s, e, f) == Fraction(1, f)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, date(2024, 1, 1), date(2024, 2, 1))


def test_icma_long_stub_splits_at_notional_date():
    d = DayCount.ACT_ACT_ICMA
    # long first stub: 5 months stub + one regular 6m period => 1/2 + (stub part)
    start, rs, re = date(2023, 10, 1), date(2024, 1, 1), date(2024, 7, 1)
    got = year_fraction(d, start, re, rs, re, 2)
    assert got == Fraction(1, 2) + year_fraction(d, start, rs, date(2023, 7, 1), rs, 2)


def test_parse_aliases_and_errors():
    assert parse_daycount("act/365") is DayCount.ACT_365F
    assert parse_daycount("30/360") is DayCount.THIRTY_360_US
    with pytest.raises(ValueError):
        parse_daycount("ACT/999")
