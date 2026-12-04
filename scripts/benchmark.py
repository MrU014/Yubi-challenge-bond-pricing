"""Reproducible benchmark: throughput, latency percentiles, and a QuantLib baseline.

Run:  python scripts/benchmark.py [--rows 100000] [--repeats 7]
Writes docs/benchmarks.json.  Uses the shipped sample market file (3000 bonds with
mixed conventions, 1-30y, monthly..annual) tiled to ``--rows`` for the kernels.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yubi_bond.batch import BondBatch, clean_batch, risk_batch, solve_yield_batch  # noqa: E402
from yubi_bond.engine import prepare_many  # noqa: E402
from yubi_bond.io import load_market_data  # noqa: E402
from yubi_bond.pricing import clean_price, prepare  # noqa: E402
from yubi_bond.solver import solve_yield  # noqa: E402


def timed(fn, repeats):
    xs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t0)
    return xs


def summarize(rows, xs):
    rate = [rows / x for x in xs]
    return {"median_per_sec": statistics.median(rate), "min_per_sec": min(rate), "max_per_sec": max(rate),
            "cv_pct": 100 * statistics.pstdev(rate) / statistics.mean(rate)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=100_000)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--data", default=str(ROOT / "data/sample/market.json"))
    a = ap.parse_args()

    md = load_market_data(a.data)
    bonds = list(md.bonds.values())
    settle = md.as_of
    res: dict = {"env": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
                         "cpu": next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"),
                         "cores": os.cpu_count(), "threads_used_by_kernels": 1,
                         "bonds_in_sample": len(bonds), "rows_benchmarked": a.rows, "repeats": a.repeats}}

    # cash-flow preparation (schedule + day counts) -- the Python-bound stage
    from yubi_bond.bond import generate_cashflows
    def cold(workers):
        generate_cashflows.cache_clear()
        return prepare_many(bonds, settle, workers=workers)
    res["prepare_bonds_per_sec"] = {f"workers={w}": summarize(len(bonds), timed(lambda w=w: cold(w), max(3, a.repeats // 2))) for w in (1, 4, 8)}
    prepared, _ = prepare_many(bonds, settle, workers=8)

    batch = BondBatch.from_prepared(prepared)
    reps = max(1, a.rows // len(batch))
    big = batch.tile(reps)
    rows = len(big)
    ys = np.tile(np.linspace(0.02, 0.14, len(batch)), reps)
    prices = clean_batch(big, ys)
    res["kernel_bonds_per_sec"] = {
        "price": summarize(rows, timed(lambda: clean_batch(big, ys), a.repeats)),
        "yield_solve": summarize(rows, timed(lambda: solve_yield_batch(big, prices), a.repeats)),
        "price_plus_full_risk": summarize(rows, timed(lambda: risk_batch(big, ys), a.repeats)),
    }
    res["mean_flows_per_bond"] = float(big.nflow.mean())

    # single-bond latency percentiles (scalar path, includes numpy call overhead)
    lat = {"price": [], "solve_yield": []}
    for p in prepared[:2000]:
        t0 = time.perf_counter_ns(); c = clean_price(p, 0.08); lat["price"].append((time.perf_counter_ns() - t0) / 1e3)
        t0 = time.perf_counter_ns(); solve_yield(p, c); lat["solve_yield"].append((time.perf_counter_ns() - t0) / 1e3)
    res["single_bond_latency_us"] = {k: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "p99": float(np.percentile(v, 99)), "max": float(max(v))} for k, v in lat.items()}

    # baseline: QuantLib FixedRateBond.bondYield + cleanPrice on regular unadjusted bonds
    try:
        import QuantLib as ql
        from yubi_bond.daycount import DayCount
        from yubi_bond.bond import Bond
        qdc = {DayCount.ACT_360: ql.Actual360(), DayCount.ACT_365F: ql.Actual365Fixed(), DayCount.THIRTY_360_US: ql.Thirty360(ql.Thirty360.USA),
               DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European), DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
               DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA)}
        fq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}
        ql.Settings.instance().evaluationDate = ql.Date(settle.day, settle.month, settle.year)
        sample = [(b, p) for b, p in zip((md.bonds[x.bond_id] for x in prepared), prepared) if b.frequency][:1500]
        t_build = time.perf_counter()
        qbs = []
        for b, p in sample:
            sch = ql.Schedule(ql.Date(b.issue_date.day, b.issue_date.month, b.issue_date.year), ql.Date(b.maturity.day, b.maturity.month, b.maturity.year),
                              ql.Period(fq[b.frequency]), ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, b.eom)
            qbs.append(ql.FixedRateBond(0, 100.0, sch, [b.coupon_rate], qdc[b.daycount]))
        build = time.perf_counter() - t_build
        t0 = time.perf_counter()
        for (b, p), qb in zip(sample, qbs):
            qb.bondYield(ql.BondPrice(100.0, ql.BondPrice.Clean), qdc[b.daycount], ql.Compounded, fq[b.frequency], ql.Date(settle.day, settle.month, settle.year))
        t_ql = time.perf_counter() - t0
        t0 = time.perf_counter()
        for b, p in sample:
            solve_yield(p, 100.0)
        t_my = time.perf_counter() - t0
        res["baseline_quantlib"] = {"bonds": len(sample), "quantlib_yield_solves_per_sec": len(sample) / t_ql,
                                    "ours_scalar_yield_solves_per_sec": len(sample) / t_my,
                                    "quantlib_build_bonds_per_sec": len(sample) / build,
                                    "vectorised_speedup_vs_quantlib_solve": res["kernel_bonds_per_sec"]["yield_solve"]["median_per_sec"] / (len(sample) / t_ql)}
    except ImportError:
        res["baseline_quantlib"] = "QuantLib not installed"

    out = ROOT / "docs" / "benchmarks.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
