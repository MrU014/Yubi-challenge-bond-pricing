from __future__ import annotations

from datetime import date

import pytest
from hypothesis import HealthCheck, settings, strategies as st

from yubi_bond.bond import Bond
from yubi_bond.daycount import DayCount

settings.register_profile("ci", max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("ci")

DATES = st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 12, 31))
DAYCOUNTS = st.sampled_from(list(DayCount))
FREQS = st.sampled_from([1, 2, 4, 12])


@st.composite
def bonds_and_settle(draw, min_years=1, max_years=30, zero_ok=True, with_holidays=False):
    """A random valid bond plus a settlement date strictly inside its life."""
    issue = draw(st.dates(min_value=date(2005, 1, 1), max_value=date(2030, 12, 31)))
    life_days = draw(st.integers(min_value=int(365 * min_years), max_value=int(365 * max_years)))
    maturity = date.fromordinal(issue.toordinal() + life_days)
    freq = draw(st.sampled_from([0, 1, 2, 4, 12] if zero_ok else [1, 2, 4, 12]))
    dc = draw(DAYCOUNTS)
    if freq == 0 and dc is DayCount.ACT_ACT_ICMA:
        dc = DayCount.ACT_365F
    cpn = 0.0 if freq == 0 else draw(st.floats(min_value=0.0, max_value=0.2))
    cal = draw(st.sampled_from(["NULL", "WEEKENDS", "US", "INDIA"])) if with_holidays else "NULL"
    conv = draw(st.sampled_from(["UNADJUSTED", "FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING"])) if with_holidays else "UNADJUSTED"
    bond = Bond(
        "H", issue, maturity, cpn, freq, dc, convention=conv, calendar=cal,
        eom=draw(st.booleans()), stub=draw(st.sampled_from(["short", "long"])),
    )
    off = draw(st.integers(min_value=0, max_value=max(0, life_days - 5)))
    settle = date.fromordinal(issue.toordinal() + off)
    return bond, settle


@pytest.fixture(scope="session")
def ql():
    return pytest.importorskip("QuantLib")


def qd(ql, d: date):
    return ql.Date(d.day, d.month, d.year)


def ql_daycount(ql, dc: DayCount):
    return {
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_365F: ql.Actual365Fixed(),
        DayCount.THIRTY_360_US: ql.Thirty360(ql.Thirty360.USA),
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European),
        DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
    }[dc]


def ql_freq(ql, f: int):
    return {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[f]
