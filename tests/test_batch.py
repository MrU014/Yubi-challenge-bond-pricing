"""Vectorised kernels: parity with the scalar engine and composition independence."""

from __future__ import annotations

from datetime import date

import numpy as np
from hypothesis import assume, given, settings, strategies as st

from conftest import bonds_and_settle
from yubi_bond.batch import (STATUS_BAD_INPUT, STATUS_OK, STATUS_PRICE_TOO_HIGH, STATUS_PRICE_TOO_LOW, BondBatch,
                             clean_batch, risk_batch, solve_yield_batch)
from yubi_bond.bond import Bond
from yubi_bond.daycount import DayCount
from yubi_bond.pricing import MaturedBondError, clean_price, prepare, risk
from yubi_bond.solver import solve_yield


def _prep(cases):
    out = []
    for bond, settle in cases:
        try:
            out.append(prepare(bond, settle))
        except MaturedBondError:
            pass
    return out


@given(cases=st.lists(bonds_and_settle(), min_size=1, max_size=12), data=st.data())
def test_batch_matches_scalar(cases, data):
    ps = _prep(cases)
    assume(ps)
    ys = np.array([data.draw(st.floats(-0.01, 0.25)) for _ in ps])
    b = BondBatch.from_prepared(ps)
    got = clean_batch(b, ys)
    want = np.array([clean_price(p, y) for p, y in zip(ps, ys)])
    assert np.max(np.abs(got - want)) < 1e-9
    rb = risk_batch(b, ys)
    for i, (p, y) in enumerate(zip(ps, ys)):
        r = risk(p, y)
        assert abs(rb.modified[i] - r.modified) < 1e-9 and abs(rb.dv01[i] - r.dv01) < 1e-10


@settings(max_examples=40)
@given(cases=st.lists(bonds_and_settle(), min_size=2, max_size=10), seed=st.integers(0, 10_000))
def test_result_is_bit_identical_regardless_of_batch_composition_chunking_and_padding(cases, seed):
    ps = _prep(cases)
    assume(len(ps) >= 2)
    rng = np.random.default_rng(seed)
    ys = rng.uniform(0.0, 0.15, len(ps))
    full = clean_batch(BondBatch.from_prepared(ps), ys)
    # priced alone (no padding at all)
    alone = np.array([clean_batch(BondBatch.from_prepared([p]), np.array([y]))[0] for p, y in zip(ps, ys)])
    assert np.array_equal(full, alone)
    # reversed order, chunk size 1 and 3
    perm = rng.permutation(len(ps))
    shuffled = clean_batch(BondBatch.from_prepared([ps[i] for i in perm]), ys[perm], chunk=3)
    assert np.array_equal(shuffled, full[perm])
    # padded with an extra long dummy bond
    long_bond = Bond("LONG", date(2020, 1, 1), date(2055, 1, 1), 0.05, 12, DayCount.ACT_365F)
    padded = clean_batch(BondBatch.from_prepared(ps + [prepare(long_bond, date(2026, 1, 1))]), np.append(ys, 0.05))[:-1]
    assert np.array_equal(padded, full)
    # solver likewise
    y1, s1 = solve_yield_batch(BondBatch.from_prepared(ps), full)
    y2, s2 = solve_yield_batch(BondBatch.from_prepared([ps[i] for i in perm]), full[perm], chunk=2)
    assert np.array_equal(y1[perm], y2, equal_nan=True) and np.array_equal(s1[perm], s2)


@given(cases=st.lists(bonds_and_settle(min_years=2), min_size=1, max_size=10), data=st.data())
def test_batch_solver_matches_scalar_and_round_trips(cases, data):
    ps = _prep(cases)
    assume(ps)
    ys = np.array([data.draw(st.floats(0.0, 0.25)) for _ in ps])
    b = BondBatch.from_prepared(ps)
    prices = clean_batch(b, ys)
    ok = prices > 1e-6
    assume(ok.any())
    ysol, st_ = solve_yield_batch(b, prices)
    for i in np.flatnonzero(ok):
        assert st_[i] == STATUS_OK
        assert abs(clean_price(ps[i], ysol[i]) - prices[i]) < 1e-9 * max(1, prices[i])
        assert abs(ysol[i] - solve_yield(ps[i], prices[i])) < 1e-9


def test_batch_statuses_for_bad_rows():
    b = Bond("S", date(2024, 1, 1), date(2034, 1, 1), 0.05, 2, DayCount.THIRTY_360_US, calendar="NULL", convention="UNADJUSTED")
    p = prepare(b, date(2024, 1, 1))
    batch = BondBatch.from_prepared([p] * 6)
    prices = np.array([100.0, np.nan, -5.0, 0.0, 1e300, 1e-30])
    y, st_ = solve_yield_batch(batch, prices)
    assert st_[0] == STATUS_OK and abs(y[0] - 0.05) < 1e-12
    assert list(st_[1:4]) == [STATUS_BAD_INPUT] * 3
    assert st_[4] == STATUS_PRICE_TOO_HIGH and st_[5] == STATUS_PRICE_TOO_LOW
    assert np.isnan(y[1:]).all()


def test_empty_batch_is_safe():
    b = BondBatch.from_prepared([])
    assert clean_batch(b, np.array([])).size == 0
    y, s = solve_yield_batch(b, np.array([]))
    assert y.size == 0 and s.size == 0


@given(cases=st.lists(bonds_and_settle(), min_size=1, max_size=8), seed=st.integers(0, 1000))
def test_scalar_and_batch_kernels_agree_bit_for_bit(cases, seed):
    ps = _prep(cases)
    assume(ps)
    ys = np.random.default_rng(seed).uniform(0.0, 0.2, len(ps))
    got = clean_batch(BondBatch.from_prepared(ps), ys)
    want = np.array([clean_price(p, y) for p, y in zip(ps, ys)])
    assert np.array_equal(got, want)
