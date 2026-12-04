"""Pricing: QuantLib parity, Decimal parity, closed forms and core invariants."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest
from hypothesis import assume, given, strategies as st

from conftest import bonds_and_settle, ql_daycount, ql_freq, qd
from yubi_bond.bond import Bond, TermSheetError, generate_cashflows
from yubi_bond.daycount import DayCount
from yubi_bond.pricing import MaturedBondError, PricingError, clean_price, dirty_price, prepare, price_and_derivs, risk
from yubi_bond.reference import reference_price
from yubi_bond.solver import YieldNotFound, solve_yield

YIELDS = st.floats(min_value=-0.02, max_value=0.30)


# ---------------------------------------------------------------- QuantLib parity
@given(case=bonds_and_settle(zero_ok=False, min_years=2), y=st.floats(0.0, 0.20))
def test_clean_accrued_duration_convexity_match_quantlib(ql, case, y):
    bond, settle = case
    try:
        p = prepare(bond, settle)
    except MaturedBondError:
        assume(False)
    ql.Settings.instance().evaluationDate = qd(ql, settle)
    f = bond.frequency
    sch = ql.Schedule(qd(ql, bond.issue_date), qd(ql, bond.maturity), ql.Period(ql_freq(ql, f)), ql.NullCalendar(),
                      ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, bond.eom)
    qdc = ql_daycount(ql, bond.daycount)
    qb = ql.FixedRateBond(0, 100.0, sch, [bond.coupon_rate], qdc)
    # QuantLib only builds the same schedule for the default (short) stub rule
    assume(bond.stub == "short")
    ir = ql.InterestRate(y, qdc, ql.Compounded, ql_freq(ql, f))
    assert abs(clean_price(p, y) - qb.cleanPrice(y, qdc, ql.Compounded, ql_freq(ql, f), qd(ql, settle))) < 1e-8
    assert abs(p.accrued - qb.accruedAmount(qd(ql, settle))) < 1e-9
    r = risk(p, y)
    assert abs(r.modified - ql.BondFunctions.duration(qb, ir, ql.Duration.Modified, qd(ql, settle))) < 1e-9
    assert abs(r.macaulay - ql.BondFunctions.duration(qb, ir, ql.Duration.Macaulay, qd(ql, settle))) < 1e-9
    assert abs(r.convexity - ql.BondFunctions.convexity(qb, ir, qd(ql, settle))) < 1e-7


# ---------------------------------------------------------------- Decimal reference parity
@given(case=bonds_and_settle(with_holidays=True), y=YIELDS)
def test_float_engine_equals_decimal_reference(case, y):
    bond, settle = case
    try:
        p = prepare(bond, settle)
    except MaturedBondError:
        assume(False)
    d, a = reference_price(bond, settle, y)
    assert abs(float(d) - dirty_price(p, y)) < 1e-9
    assert abs(float(a) - p.accrued) < 1e-12


def test_amortizing_and_stepup_decimal_parity():
    base = Bond("A", date(2024, 1, 15), date(2030, 1, 15), 0.08, 2, DayCount.THIRTY_360_US, calendar="NULL", convention="UNADJUSTED")
    ends = [f.accrual_end for f in generate_cashflows(base)]
    b = Bond("A", base.issue_date, base.maturity, 0.08, 2, DayCount.ACT_365F, calendar="INDIA",
             amortization=((ends[3], 0.25), (ends[7], 0.25)), step_ups=((ends[5], 0.09),), redemption=101.0)
    s = date(2026, 12, 4)
    p = prepare(b, s)
    d, a = reference_price(b, s, 0.07)
    assert abs(float(d) - dirty_price(p, 0.07)) < 1e-10
    flows = generate_cashflows(b)
    assert abs(sum(f.principal for f in flows) - (50.0 + 50.0 * 1.01)) < 1e-12
    assert flows[6].rate == 0.09 and flows[4].rate == 0.08
    assert flows[4].outstanding == 75.0 and flows[-1].outstanding == 50.0


# ---------------------------------------------------------------- closed forms
@given(years=st.integers(1, 30), y=st.floats(0.001, 0.2))
def test_zero_coupon_closed_form(years, y):
    b = Bond("Z", date(2025, 1, 1), date(2025 + years, 1, 1), 0.0, 0, DayCount.ACT_365F, calendar="NULL", convention="UNADJUSTED")
    s = date(2025, 1, 1)
    p = prepare(b, s)
    t = (b.maturity - s).days / 365
    assert abs(dirty_price(p, y) - 100 / (1 + y) ** t) < 1e-10
    assert p.accrued == 0.0
    assert abs(risk(p, y).macaulay - t) < 1e-12


@given(f=st.sampled_from([1, 2, 4, 12]), cpn=st.floats(0.01, 0.15), years=st.integers(1, 30))
def test_par_bond_prices_at_100_on_coupon_date(f, cpn, years):
    b = Bond("P", date(2024, 1, 1), date(2024 + years, 1, 1), cpn, f, DayCount.THIRTY_360_US, calendar="NULL", convention="UNADJUSTED")
    p = prepare(b, date(2024, 1, 1))
    assert abs(clean_price(p, cpn) - 100.0) < 1e-9
    assert abs(solve_yield(p, 100.0) - cpn) < 1e-12


@given(case=bonds_and_settle(), y=YIELDS)
def test_cashflow_totals_and_accrued_bounds(case, y):
    bond, settle = case
    flows = generate_cashflows(bond)
    assert abs(sum(f.principal for f in flows) - 100.0 * bond.redemption / 100.0) < 1e-9
    assert all(f.coupon >= 0 and f.outstanding > 0 for f in flows)
    try:
        p = prepare(bond, settle)
    except MaturedBondError:
        assume(False)
    assert 0.0 <= p.accrued <= p.flows[0].coupon + 1e-12
    assert all(a.pay_date < b.pay_date for a, b in zip(flows, flows[1:])) or bond.frequency == 0
    assert abs(clean_price(p, y) + p.accrued - dirty_price(p, y)) < 1e-12


def test_settlement_on_coupon_date_has_zero_accrued_and_excludes_that_flow():
    b = Bond("S", date(2024, 1, 15), date(2029, 1, 15), 0.06, 2, DayCount.THIRTY_360_US, calendar="NULL", convention="UNADJUSTED")
    p = prepare(b, date(2025, 7, 15))
    assert p.accrued == 0.0 and p.flows[0].pay_date > date(2025, 7, 15)
    assert abs(clean_price(p, 0.05) - dirty_price(p, 0.05)) < 1e-15


def test_matured_bond_and_bad_yield():
    b = Bond("M", date(2020, 1, 1), date(2025, 1, 1), 0.05, 1, DayCount.ACT_365F, calendar="NULL", convention="UNADJUSTED")
    with pytest.raises(MaturedBondError):
        prepare(b, date(2025, 1, 1))
    p = prepare(b, date(2024, 1, 1))
    with pytest.raises(PricingError):
        dirty_price(p, -1.0)  # y <= -f
    with pytest.raises(PricingError):
        dirty_price(p, -2.0)


# ---------------------------------------------------------------- monotonicity & derivatives
@given(case=bonds_and_settle(), ys=st.lists(YIELDS, min_size=2, max_size=8, unique=True))
def test_price_strictly_decreasing_and_convex_in_yield(case, ys):
    bond, settle = case
    try:
        p = prepare(bond, settle)
    except MaturedBondError:
        assume(False)
    ys = sorted(ys)
    prices = [dirty_price(p, y) for y in ys]
    # strictly decreasing unless every discount time is ~0 (settle at final payment)
    assume(p.t[-1] > 1e-3)
    assume(abs(ys[1] - ys[0]) > 1e-6)
    assert all(a > b or math.isclose(a, b, rel_tol=1e-12) for a, b in zip(prices, prices[1:]))
    assert risk(p, ys[0]).modified > 0 and risk(p, ys[0]).convexity > 0


@given(case=bonds_and_settle(zero_ok=False, min_years=2), y=st.floats(0.01, 0.15))
def test_analytic_derivatives_match_finite_differences(case, y):
    bond, settle = case
    try:
        p = prepare(bond, settle)
    except MaturedBondError:
        assume(False)
    h = 1e-5
    pm, pp = dirty_price(p, y - h), dirty_price(p, y + h)
    p0, d1, d2 = price_and_derivs(p, y)
    assert abs(d1 - (pp - pm) / (2 * h)) < 1e-4 * max(1.0, abs(d1))
    assert abs(d2 - (pp - 2 * p0 + pm) / h**2) < 1e-3 * max(1.0, abs(d2))
    assert abs(risk(p, y).dv01 - (-(pp - pm) / (2 * h)) * 1e-4) < 1e-6 * max(1.0, abs(d1)) * 1e-4 + 1e-9


# ---------------------------------------------------------------- solver
@given(case=bonds_and_settle(), y=st.floats(-0.02, 0.4))
def test_yield_round_trip(case, y):
    bond, settle = case
    try:
        p = prepare(bond, settle)
    except MaturedBondError:
        assume(False)
    assume(p.t[-1] > 0.05)
    clean = clean_price(p, y)
    assume(clean > 1e-6)
    got = solve_yield(p, clean)
    assert abs(clean_price(p, got) - clean) < 1e-9 * max(1.0, clean)


def test_solver_rejects_unattainable_and_garbage_prices():
    b = Bond("S", date(2024, 1, 1), date(2034, 1, 1), 0.05, 2, DayCount.THIRTY_360_US, calendar="NULL", convention="UNADJUSTED")
    p = prepare(b, date(2024, 1, 1))
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(YieldNotFound):
            solve_yield(p, bad)
    with pytest.raises(YieldNotFound):
        solve_yield(p, 1e300)  # above price at the lower yield bound
    with pytest.raises(YieldNotFound):
        solve_yield(p, 1e-30)  # needs y > Y_MAX


def test_negative_yield_and_extreme_yield():
    b = Bond("N", date(2024, 1, 1), date(2034, 1, 1), 0.01, 2, DayCount.THIRTY_360_US, calendar="NULL", convention="UNADJUSTED")
    p = prepare(b, date(2024, 1, 1))
    assert clean_price(p, -0.01) > 100
    assert abs(solve_yield(p, clean_price(p, -0.01)) + 0.01) < 1e-12
    assert abs(solve_yield(p, clean_price(p, 8.0)) - 8.0) < 1e-9


def test_leap_day_and_eom_edges():
    b = Bond("L", date(2024, 2, 29), date(2028, 2, 29), 0.06, 2, DayCount.ACT_ACT_ISDA, calendar="NULL", convention="UNADJUSTED", eom=True)
    p = prepare(b, date(2025, 4, 10))
    assert p.accrued > 0 and abs(solve_yield(p, clean_price(p, 0.07)) - 0.07) < 1e-12
    ends = [f.accrual_end for f in generate_cashflows(b)]
    assert ends[0] == date(2024, 8, 31) and ends[1] == date(2025, 2, 28) and ends[-1] == date(2028, 2, 29)
    assert prepare(b, date(2025, 2, 28)).accrued == 0.0  # settlement on an EOM coupon date


def test_term_sheet_validation():
    ok = dict(bond_id="T", issue_date=date(2024, 1, 1), maturity=date(2030, 1, 1), coupon_rate=0.05, frequency=2, daycount=DayCount.ACT_365F)
    Bond(**ok)
    for patch in (dict(maturity=date(2023, 1, 1)), dict(frequency=5), dict(coupon_rate=-0.1), dict(coupon_rate=float("nan")),
                  dict(redemption=0.0), dict(bond_id=""), dict(amortization=((date(2025, 1, 1), 1.0),)),
                  dict(amortization=((date(2025, 1, 1), 0.6), (date(2026, 1, 1), 0.6))),
                  dict(frequency=0, coupon_rate=0.05), dict(frequency=0, coupon_rate=0.0, daycount=DayCount.ACT_ACT_ICMA)):
        with pytest.raises(TermSheetError):
            Bond(**{**ok, **patch})
    with pytest.raises(TermSheetError):  # amortization off a coupon date
        generate_cashflows(Bond(**{**ok, "amortization": ((date(2025, 3, 3), 0.5),)}))


def test_regression_icma_first_stub_reference_period_matches_quantlib(ql):
    """Found by a 15k-example property hunt: reference period of a short first stub is
    (first regular date - one tenor), including QuantLib's EOM handling."""
    cases = [(date(2010, 11, 30), date(2012, 11, 29), 4, False, date(2010, 11, 30)),
             (date(2005, 2, 1), date(2007, 8, 28), 2, True, date(2005, 2, 1)),
             (date(2005, 11, 1), date(2008, 3, 30), 12, True, date(2005, 11, 1))]
    for issue, mat, f, eom, settle in cases:
        b = Bond("R", issue, mat, 0.06, f, DayCount.ACT_ACT_ICMA, calendar="NULL", convention="UNADJUSTED", eom=eom)
        ql.Settings.instance().evaluationDate = qd(ql, settle)
        sch = ql.Schedule(qd(ql, issue), qd(ql, mat), ql.Period(ql_freq(ql, f)), ql.NullCalendar(), ql.Unadjusted,
                          ql.Unadjusted, ql.DateGeneration.Backward, eom)
        dc = ql_daycount(ql, DayCount.ACT_ACT_ICMA)
        qb = ql.FixedRateBond(0, 100.0, sch, [0.06], dc)
        want = qb.cleanPrice(0.125, dc, ql.Compounded, ql_freq(ql, f), qd(ql, settle))
        assert abs(clean_price(prepare(b, settle), 0.125) - want) < 1e-9
