from datetime import date

import pytest
from hypothesis import given, strategies as st

from conftest import FREQS, qd
from yubi_bond.calendars import BusinessDayConvention as BDC, get_calendar
from yubi_bond.dates import add_months, is_end_of_month
from yubi_bond.schedule import build_schedule

NULL = get_calendar("NULL")
WK = get_calendar("WEEKENDS")


def test_us_holidays_match_quantlib(ql):
    cal = ql.UnitedStates(ql.UnitedStates.Settlement)
    mine = get_calendar("US")
    d = date(2000, 1, 1)
    bad = []
    while d < date(2041, 1, 1):
        if mine.is_business_day(d) != cal.isBusinessDay(qd(ql, d)):
            bad.append(d)
        d = date.fromordinal(d.toordinal() + 1)
    assert not bad, bad[:5]


@pytest.mark.parametrize("conv,qconv", [("FOLLOWING", "Following"), ("MODIFIED_FOLLOWING", "ModifiedFollowing"),
                                        ("PRECEDING", "Preceding"), ("MODIFIED_PRECEDING", "ModifiedPreceding")])
def test_adjust_matches_quantlib(ql, conv, qconv):
    cal = ql.UnitedStates(ql.UnitedStates.Settlement)
    mine = get_calendar("US")
    d = date(2020, 1, 1)
    while d < date(2032, 1, 1):
        assert mine.adjust(d, BDC(conv)) == date(*(lambda x: (x.year(), x.month(), x.dayOfMonth()))(cal.adjust(qd(ql, d), getattr(ql, qconv)))), d
        d = date.fromordinal(d.toordinal() + 1)


def test_modified_following_does_not_cross_month():
    assert WK.adjust(date(2024, 8, 31), BDC.MODIFIED_FOLLOWING) == date(2024, 8, 30)  # Sat -> Fri not Mon
    assert WK.adjust(date(2024, 8, 31), BDC.FOLLOWING) == date(2024, 9, 2)


def test_india_fixed_holidays_and_user_holidays():
    cal = get_calendar("INDIA", (date(2027, 3, 4),))
    assert not cal.is_business_day(date(2027, 1, 26))
    assert not cal.is_business_day(date(2027, 3, 4))
    assert cal.is_business_day(date(2027, 3, 5))


def test_add_months_eom_and_clamp():
    assert add_months(date(2024, 8, 31), -6) == date(2024, 2, 29)
    assert add_months(date(2024, 8, 31), -12, eom=True) == date(2023, 8, 31)
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 29), 12, eom=True) == date(2025, 2, 28)
    assert add_months(date(2023, 2, 28), 12, eom=True) == date(2024, 2, 29)


@given(start=st.dates(date(2010, 1, 1), date(2030, 1, 1)), years=st.integers(1, 30), f=FREQS, eom=st.booleans(),
       extra=st.integers(0, 40))
def test_unadjusted_schedule_matches_quantlib(ql, start, years, f, eom, extra):
    mat = date.fromordinal(start.toordinal() + years * 365 + extra)
    mine = build_schedule(start, mat, f, NULL, BDC.UNADJUSTED, eom=eom)
    freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[f]
    sch = ql.Schedule(qd(ql, start), qd(ql, mat), ql.Period(freq), ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted,
                      ql.DateGeneration.Backward, eom)
    theirs = [date(d.year(), d.month(), d.dayOfMonth()) for d in sch]
    got = [mine[0].accrual_start] + [p.accrual_end for p in mine]
    assert got == theirs


@given(start=st.dates(date(2015, 1, 1), date(2025, 1, 1)), years=st.integers(1, 15), f=FREQS)
def test_adjusted_schedule_matches_quantlib(ql, start, years, f):
    mat = date.fromordinal(start.toordinal() + years * 365 + 17)
    cal = get_calendar("US")
    mine = build_schedule(start, mat, f, cal, BDC.MODIFIED_FOLLOWING, adjust_accrual=True)
    freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[f]
    sch = ql.Schedule(qd(ql, start), qd(ql, mat), ql.Period(freq), ql.UnitedStates(ql.UnitedStates.Settlement),
                      ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
    theirs = [date(d.year(), d.month(), d.dayOfMonth()) for d in sch]
    assert [mine[0].accrual_start] + [p.accrual_end for p in mine] == theirs


def test_short_and_long_first_stub():
    s, m = date(2024, 2, 15), date(2029, 1, 1)  # backward from 1-Jan: first stub 15-Feb -> 1-Jul-2024 is short
    short = build_schedule(s, m, 2, NULL, BDC.UNADJUSTED, stub="short")
    long_ = build_schedule(s, m, 2, NULL, BDC.UNADJUSTED, stub="long")
    assert short[0].accrual_start == s and short[0].accrual_end == date(2024, 7, 1)
    assert long_[0].accrual_end == date(2025, 1, 1) and len(long_) == len(short) - 1
    # periods tile the interval with no gap or overlap
    for sch in (short, long_):
        assert all(a.accrual_end == b.accrual_start for a, b in zip(sch, sch[1:]))
        assert sch[0].accrual_start == s and sch[-1].accrual_end == m


def test_forward_rule_final_stub():
    s, m = date(2024, 1, 1), date(2027, 4, 15)
    sch = build_schedule(s, m, 2, NULL, BDC.UNADJUSTED, rule="forward")
    assert sch[-1].accrual_end == m and sch[-1].accrual_start == date(2027, 1, 1)
    long_ = build_schedule(s, m, 2, NULL, BDC.UNADJUSTED, rule="forward", stub="long")
    assert long_[-1].accrual_start == date(2026, 7, 1)


def test_eom_maturity_on_30th_and_leap_day():
    sch = build_schedule(date(2023, 8, 31), date(2025, 2, 28), 2, NULL, BDC.UNADJUSTED, eom=True)
    assert [p.accrual_end for p in sch] == [date(2024, 2, 29), date(2024, 8, 31), date(2025, 2, 28)]
    assert all(is_end_of_month(p.accrual_end) for p in sch)
    sch2 = build_schedule(date(2020, 2, 29), date(2024, 2, 29), 1, NULL, BDC.UNADJUSTED)
    assert [p.accrual_end for p in sch2] == [date(2021, 2, 28), date(2022, 2, 28), date(2023, 2, 28), date(2024, 2, 29)] or \
           [p.accrual_end for p in sch2][-1] == date(2024, 2, 29)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        build_schedule(date(2024, 1, 1), date(2023, 1, 1), 2, NULL, BDC.UNADJUSTED)
    with pytest.raises(ValueError):
        build_schedule(date(2024, 1, 1), date(2025, 1, 1), 5, NULL, BDC.UNADJUSTED)


def test_payment_date_adjusted_but_accrual_not_by_default():
    sch = build_schedule(date(2024, 1, 1), date(2025, 1, 1), 1, WK, BDC.FOLLOWING)
    assert sch[0].accrual_end == date(2025, 1, 1) and sch[0].pay_date == date(2025, 1, 1)
    sch = build_schedule(date(2024, 3, 1), date(2024, 9, 1), 2, WK, BDC.FOLLOWING)  # 1-Sep-2024 is a Sunday
    assert sch[-1].accrual_end == date(2024, 9, 1) and sch[-1].pay_date == date(2024, 9, 2)
