from __future__ import annotations

import json
import math
from datetime import date

import numpy as np
import pytest

from yubi_bond.bond import Bond
from yubi_bond.curve import CurveError, ZeroCurve, bootstrap, price_on_curve, z_spread
from yubi_bond.daycount import DayCount
from yubi_bond.elasticity import (DemandFitError, fit_demand, optimal_issue_price, yield_semi_elasticity)
from yubi_bond.io import DataError, load_market_data, parse_bond, parse_quote
from yubi_bond.pricing import prepare, risk
from yubi_bond.solver import solve_yield

V = date(2026, 1, 1)


def _gov(years, cpn=0.07):
    return Bond(f"G{years}", V, date(V.year + years, 1, 1), cpn, 2, DayCount.THIRTY_360_US, calendar="NULL", convention="UNADJUSTED")


def _true_df(t):
    return math.exp(-(0.06 + 0.004 * t) * t)


# ------------------------------------------------------------------ curve
def _instruments(years=(1, 2, 3, 5, 7, 10)):
    out = []
    for y in years:
        p = prepare(_gov(y), V)
        t = np.array([(f.pay_date - V).days / 365 for f in p.flows])
        out.append((p, float(np.sum(p.cf * np.array([_true_df(x) for x in t])))))
    return out


def test_bootstrap_reprices_every_input_and_dfs_decrease():
    inst = _instruments()
    c = bootstrap(V, inst)
    for p, dirty in inst:
        assert abs(price_on_curve(p, c) - dirty) < 1e-10
    assert np.all(np.diff(c.dfs) < 0)
    # coupon dates between pillars are interpolated: DF close to truth
    assert abs(c.df(4.0) - _true_df(4.0)) < 5e-3


def test_bootstrap_rejects_duplicate_maturity_and_bad_price():
    inst = _instruments((2, 3))
    with pytest.raises(CurveError):
        bootstrap(V, inst + [inst[0]])
    with pytest.raises(CurveError):
        bootstrap(V, [(inst[0][0], -1.0)])
    with pytest.raises(CurveError):
        bootstrap(V, [(inst[0][0], 1e9)])


def test_curve_validation_and_extrapolation():
    with pytest.raises(CurveError):
        ZeroCurve(V, np.array([0.0, 1.0, 1.0]), np.array([1.0, 0.9, 0.8]))
    with pytest.raises(CurveError):
        ZeroCurve(V, np.array([0.0, 1.0]), np.array([1.0, -0.1]))
    c = bootstrap(V, _instruments())
    assert c.df(50.0) < c.df(10.0) and c.df(0.0) == 1.0


def test_z_spread_is_zero_on_curve_and_recovers_injected_spread():
    inst = _instruments()
    c = bootstrap(V, inst)
    corp = prepare(Bond("C", V, date(2033, 1, 1), 0.09, 4, DayCount.ACT_365F, calendar="NULL", convention="UNADJUSTED"), V)
    assert abs(z_spread(corp, c, price_on_curve(corp, c))) < 1e-12
    for z in (-0.005, 0.01, 0.05):
        assert abs(z_spread(corp, c, price_on_curve(corp, c, z)) - z) < 1e-12
    with pytest.raises(CurveError):
        z_spread(corp, c, -1.0)


# ------------------------------------------------------------------ elasticity
def test_fit_recovers_exact_elasticity_without_noise():
    p = np.linspace(95, 105, 12)
    q = 400 * p ** -2.2
    d = fit_demand(p, q)
    assert abs(d.elasticity - 2.2) < 1e-10 and abs(d.scale / 400 - 1) < 1e-9 and d.r2 > 1 - 1e-12
    assert abs(d.quantity(100.0) - 400 * 100 ** -2.2) < 1e-9
    assert abs(d.price_for_quantity(d.quantity(97.0)) - 97.0) < 1e-9


def test_confidence_interval_is_calibrated_by_monte_carlo():
    rng = np.random.default_rng(42)
    hits, trials = 0, 600
    for _ in range(trials):
        p = rng.uniform(94, 106, 40)
        q = 300 * (p / 100) ** -2.0 * np.exp(rng.normal(0, 0.15, p.size))
        lo, hi = fit_demand(p, q).ci95
        hits += lo <= 2.0 <= hi
    assert 0.92 <= hits / trials <= 0.98  # nominal 95%


def test_fit_rejects_degenerate_input():
    with pytest.raises(DemandFitError):
        fit_demand([100] * 6, [1, 2, 3, 4, 5, 6])  # constant price
    with pytest.raises(DemandFitError):
        fit_demand([1, 2, 3], [1, 2, 3])  # too few
    with pytest.raises(DemandFitError):
        fit_demand([1, 2, 3], [1, 2])
    d = fit_demand([90, 95, 100, float("nan"), -3, 105, 110], [5, 4, 3, 2, 1, 2.5, 2.0])  # bad rows dropped
    assert d.n == 5


def test_optimal_issue_price_matches_brute_force_and_yield_link():
    d = fit_demand(np.linspace(95, 105, 20), 400 * np.linspace(95, 105, 20) ** -2.2)
    for supply, lo, hi in [(5e-3, 95, 105), (1e-4, 96, 104), (1e-1, 96, 104)]:
        plan = optimal_issue_price(d, supply, lo, hi)
        grid = np.linspace(lo, hi, 20001)
        rev = grid * np.minimum([d.quantity(x) for x in grid], supply)
        assert plan.proceeds >= rev.max() - 1e-9
    # yield semi-elasticity: dlnQ/dy by finite difference through the pricing engine
    p = prepare(_gov(10, 0.07), V)
    y0 = 0.07
    from yubi_bond.pricing import clean_price
    h = 1e-6
    dlnq_dy = (math.log(d.quantity(clean_price(p, y0 + h))) - math.log(d.quantity(clean_price(p, y0 - h)))) / (2 * h)
    # engine uses dirty-price duration; clean==dirty on a coupon date
    assert abs(dlnq_dy - yield_semi_elasticity(d, risk(p, y0).modified)) < 1e-4


# ------------------------------------------------------------------ io
GOOD = {"bond_id": "A", "issue_date": "2024-01-01", "maturity": "2030-01-01", "coupon_rate": 0.07, "frequency": 2, "daycount": "30/360"}


def test_parse_bond_ok_and_strict_rejections():
    assert parse_bond(GOOD).bond_id == "A"
    for patch in ({"maturity": "2023-01-01"}, {"daycount": "NOPE"}, {"coupon_rate": "7%"}, {"coupon_rate": True},
                  {"frequency": 2.0}, {"issue_date": "2024-02-30"}, {"extra": 1}, {"eom": "yes"},
                  {"coupon_rate": float("inf")}, {"calendar": "MARS"}, {"convention": "SOMEDAY"}, {"stub": "huge"}, {"amortization": [["2025-01-01", 0.5], ["2025-01-01", 0.2]]}):
        with pytest.raises(DataError):
            parse_bond({**GOOD, **patch})
    with pytest.raises(DataError):
        parse_bond({k: v for k, v in GOOD.items() if k != "daycount"})
    with pytest.raises(DataError):
        parse_bond("not a dict")  # type: ignore[arg-type]


def test_parse_quote_rules():
    assert parse_quote({"bond_id": "A", "clean_price": 99.5}).clean_price == 99.5
    assert parse_quote({"bond_id": "A", "yield": 0.07}).yld == 0.07
    for rec in ({"bond_id": "A"}, {"bond_id": "A", "clean_price": 1, "yield": 0.1}, {"bond_id": "A", "clean_price": -1},
                {"bond_id": "A", "clean_price": float("nan")}, {"bond_id": "A", "yield": 50}, {"clean_price": 1},
                {"bond_id": "A", "clean_price": 1, "junk": 2}):
        with pytest.raises(DataError):
            parse_quote(rec)


def test_loader_isolates_bad_records(tmp_path):
    feed = {"as_of": "2026-01-01", "bonds": [GOOD, {**GOOD, "bond_id": "A"}, {**GOOD, "bond_id": "B", "frequency": 7}],
            "quotes": [{"bond_id": "A", "clean_price": 99.0}, {"bond_id": "Z", "clean_price": 99.0},
                       {"bond_id": "A", "clean_price": 98.0}],
            "order_book": [{"price": 100, "quantity": 5}, {"price": "x", "quantity": 5}, {"quantity": 1}]}
    f = tmp_path / "m.json"
    f.write_text(json.dumps(feed))
    md = load_market_data(f)
    assert list(md.bonds) == ["A"] and list(md.quotes) == ["A"] and md.order_book == [(100.0, 5.0)]
    reasons = " | ".join(r for _, r in md.rejected)
    assert "duplicate bond_id" in reasons and "frequency" in reasons and "unknown bond" in reasons and "duplicate quote" in reasons
    assert len(md.rejected) == 6
    with pytest.raises(DataError):
        load_market_data(_write(tmp_path, {"bonds": []}))  # missing as_of


def _write(tmp_path, obj):
    f = tmp_path / "x.json"
    f.write_text(json.dumps(obj))
    return f
