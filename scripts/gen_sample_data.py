"""Generate the deterministic synthetic sample market file ``data/sample/market.json``.

Seeded: the same seed always yields byte-identical output.  Quotes are produced
from a known Nelson-Siegel curve plus per-bond credit spreads, so the engine's
recovered curve / z-spreads / elasticity can be checked against ground truth.
A handful of deliberately malformed records exercise the loader's rejection path.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yubi_bond.bond import Bond, generate_cashflows  # noqa: E402
from yubi_bond.curve import ZeroCurve, price_on_curve  # noqa: E402
from yubi_bond.daycount import DayCount  # noqa: E402
from yubi_bond.dates import add_months  # noqa: E402
from yubi_bond.pricing import MaturedBondError, prepare  # noqa: E402
from yubi_bond.solver import solve_yield  # noqa: E402

AS_OF = date(2026, 12, 4)
TRUE_NS = dict(b0=0.070, b1=-0.015, b2=0.010, tau=3.0)
TRUE_ELASTICITY = 2.4


def ns_zero(t: np.ndarray) -> np.ndarray:
    tau = TRUE_NS["tau"]
    x = t / tau
    f1 = (1 - np.exp(-x)) / x
    return TRUE_NS["b0"] + TRUE_NS["b1"] * f1 + TRUE_NS["b2"] * (f1 - np.exp(-x))


def true_curve() -> ZeroCurve:
    t = np.concatenate([[0.0], np.arange(0.25, 40.01, 0.25)])
    z = np.concatenate([[ns_zero(np.array([0.25]))[0]], ns_zero(np.maximum(t[1:], 1e-9))])
    return ZeroCurve(AS_OF, t, np.exp(-z * t))


def bond_to_json(b: Bond) -> dict:
    d: dict = {
        "bond_id": b.bond_id,
        "issue_date": b.issue_date.isoformat(),
        "maturity": b.maturity.isoformat(),
        "coupon_rate": round(b.coupon_rate, 6),
        "frequency": b.frequency,
        "daycount": b.daycount.value,
        "convention": b.convention.value,
        "calendar": b.calendar,
    }
    if b.eom:
        d["eom"] = True
    if b.amortization:
        d["amortization"] = [[x.isoformat(), f] for x, f in b.amortization]
    if b.step_ups:
        d["step_ups"] = [[x.isoformat(), r] for x, r in b.step_ups]
    return d


def make(n_bonds: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    curve = true_curve()

    curve_instruments = []
    for years, cpn, freq in [(0.5, 0, 0), (1, 0, 0), (2, 0.068, 2), (3, 0.067, 2), (5, 0.066, 2), (7, 0.067, 2),
                             (10, 0.068, 2), (15, 0.069, 2), (20, 0.070, 2), (30, 0.070, 2)]:
        mat = add_months(AS_OF, int(years * 12))
        b = Bond(f"GOV{years}", AS_OF, mat, cpn, freq, DayCount.THIRTY_360_US if freq else DayCount.ACT_365F,
                 calendar="NULL", convention="UNADJUSTED")
        p = prepare(b, AS_OF)
        dirty = price_on_curve(p, curve)
        curve_instruments.append({"bond": bond_to_json(b), "clean_price": round(dirty - p.accrued, 10)})

    dcs = [DayCount.THIRTY_360_US, DayCount.ACT_365F, DayCount.ACT_ACT_ICMA, DayCount.ACT_360, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ISDA]
    dc_w = [0.35, 0.30, 0.15, 0.08, 0.07, 0.05]
    cals = ["INDIA", "WEEKENDS", "US"]
    bonds, quotes = [], []
    i = 0
    while len(bonds) < n_bonds:
        i += 1
        age_m = int(rng.integers(0, 96))
        life_m = int(rng.integers(max(13, age_m + 7), 12 * 30))
        issue = add_months(AS_OF, -age_m)
        mat = add_months(issue, life_m)
        if mat <= add_months(AS_OF, 3):
            continue
        kind = rng.random()
        dc = dcs[int(rng.choice(len(dcs), p=dc_w))]
        freq = int(rng.choice([1, 2, 4, 12], p=[0.25, 0.45, 0.2, 0.1]))
        cpn = float(np.round(rng.uniform(0.05, 0.13), 4))
        kw: dict = dict(calendar=str(rng.choice(cals)), eom=bool(rng.random() < 0.15))
        if kind < 0.05:
            freq, cpn, dc = 0, 0.0, [DayCount.ACT_365F, DayCount.THIRTY_360_US][int(rng.integers(0, 2))]
        b = Bond(f"IN{i:06d}", issue, mat, cpn, freq, dc, **kw)
        try:
            flows = generate_cashflows(b)
            if 0.05 <= kind < 0.10 and len(flows) >= 6:  # amortising
                ends = [f.accrual_end for f in flows[:-1]]
                picks = sorted(rng.choice(len(ends), size=2, replace=False).tolist())
                b = Bond(b.bond_id, issue, mat, cpn, freq, dc, amortization=tuple((ends[k], 0.2) for k in picks), **kw)
            elif 0.10 <= kind < 0.13 and len(flows) >= 6:  # step-up
                b = Bond(b.bond_id, issue, mat, cpn, freq, dc, step_ups=((flows[len(flows) // 2].accrual_start, cpn + 0.01),), **kw)
            p = prepare(b, AS_OF)
        except MaturedBondError:
            continue
        spread = float(np.exp(rng.normal(math.log(0.015), 0.7)))
        dirty = price_on_curve(p, curve, spread)
        clean = dirty - p.accrued
        if not 20 < clean < 400:
            continue
        bonds.append(b)
        if rng.random() < 0.5:
            quotes.append({"bond_id": b.bond_id, "clean_price": round(float(clean), 4)})
        else:
            quotes.append({"bond_id": b.bond_id, "yield": round(solve_yield(p, clean), 6)})

    prices = rng.uniform(92.0, 108.0, 80)
    qty = 500.0 * (prices / 100.0) ** (-TRUE_ELASTICITY) * np.exp(rng.normal(0, 0.08, prices.size))
    order_book = [{"price": round(float(a), 4), "quantity": round(float(q), 2)} for a, q in zip(prices, qty)]

    bad_b = [
        {"bond_id": "BAD_MAT", "issue_date": "2025-01-01", "maturity": "2024-01-01", "coupon_rate": 0.07, "frequency": 2, "daycount": "30/360"},
        {"bond_id": "BAD_DC", "issue_date": "2025-01-01", "maturity": "2030-01-01", "coupon_rate": 0.07, "frequency": 2, "daycount": "ACT/999"},
        {"bond_id": "BAD_FREQ", "issue_date": "2025-01-01", "maturity": "2030-01-01", "coupon_rate": 0.07, "frequency": 5, "daycount": "30/360"},
        {"bond_id": "BAD_DATE", "issue_date": "2025-02-30", "maturity": "2030-01-01", "coupon_rate": 0.07, "frequency": 2, "daycount": "30/360"},
        {"bond_id": "BAD_CPN", "issue_date": "2025-01-01", "maturity": "2030-01-01", "coupon_rate": -0.01, "frequency": 2, "daycount": "30/360"},
    ]
    bad_q = [
        {"bond_id": bonds[0].bond_id, "clean_price": -5.0},
        {"bond_id": "NO_SUCH_BOND", "clean_price": 99.0},
        {"bond_id": bonds[1].bond_id, "clean_price": 99.0, "yield": 0.07},
    ]
    return {
        "_meta": {"seed": seed, "note": "synthetic; generated by scripts/gen_sample_data.py", "true_ns": TRUE_NS, "true_elasticity": TRUE_ELASTICITY},
        "as_of": AS_OF.isoformat(),
        "curve_instruments": curve_instruments,
        "bonds": [bond_to_json(b) for b in bonds] + bad_b,
        "quotes": quotes + bad_q,
        "order_book": order_book,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data/sample/market.json"))
    a = ap.parse_args()
    data = make(a.n, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")
    print(f"wrote {a.out}: {len(data['bonds'])} bonds, {len(data['quotes'])} quotes")


if __name__ == "__main__":
    main()
