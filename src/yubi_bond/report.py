"""End-to-end demo: load sample market data, price, audit invariants, write reports."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from datetime import date
from pathlib import Path

import numpy as np

from .batch import BondBatch, clean_batch, dirty_batch, risk_batch, solve_yield_batch
from .curve import bootstrap, price_on_curve, z_spread
from .elasticity import fit_demand, optimal_issue_price, yield_semi_elasticity
from .engine import prepare_many, price_book
from .io import load_market_data
from .pricing import clean_price, prepare
from .reference import reference_price
from .solver import solve_yield


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _bench(batch: BondBatch, target_rows: int = 200_000) -> dict:
    reps = max(1, target_rows // len(batch))
    big = batch.tile(reps)
    y = np.tile(np.linspace(0.02, 0.14, len(batch)), reps)
    n = len(big)
    t0 = time.perf_counter()
    c = clean_batch(big, y)
    t_price = time.perf_counter() - t0
    t0 = time.perf_counter()
    yy, st = solve_yield_batch(big, c)
    t_solve = time.perf_counter() - t0
    t0 = time.perf_counter()
    risk_batch(big, y)
    t_risk = time.perf_counter() - t0
    return {
        "rows": n,
        "price_per_sec": n / t_price,
        "yield_solve_per_sec": n / t_solve,
        "risk_per_sec": n / t_risk,
        "solve_max_abs_err": float(np.nanmax(np.abs(yy - y))),
    }


def run_demo(data_path: str, out_dir: str, settle: date | None = None, workers: int | None = None, bench: bool = True) -> dict:
    t_start = time.perf_counter()
    md = load_market_data(data_path)
    settle = settle or md.as_of
    workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    meta = json.loads(Path(data_path).read_text()).get("_meta", {})

    t0 = time.perf_counter()
    prepared, prep_rejects = prepare_many(list(md.bonds.values()), settle, workers=workers)
    t_prep = time.perf_counter() - t0

    t0 = time.perf_counter()
    book = price_book(prepared, md.quotes)
    t_price = time.perf_counter() - t0
    ok = book.status == 0

    rows = []
    for i, bid in enumerate(book.ids):
        rows.append(
            {
                "bond_id": bid,
                "status": int(book.status[i]),
                "yield": float(book.yld[i]),
                "clean": float(book.clean[i]),
                "dirty": float(book.dirty[i]),
                "accrued": float(book.accrued[i]),
                "macaulay": float(book.macaulay[i]),
                "modified": float(book.modified[i]),
                "convexity": float(book.convexity[i]),
                "dv01": float(book.dv01[i]),
            }
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    # ---------- invariant audit on this run ----------
    checks: list[dict] = []

    def check(name: str, value: float, limit: float, unit: str = "") -> None:
        checks.append({"name": name, "value": value, "limit": limit, "unit": unit, "pass": bool(value <= limit)})

    by_id = {p.bond_id: p for p in prepared}
    items = [by_id[b] for b in book.ids]
    batch = BondBatch.from_prepared(items)
    good = np.flatnonzero(ok)
    # round trip: reprice at solved yield and compare with the input quote
    rt = []
    for i in good:
        q = md.quotes[book.ids[i]]
        rt.append(abs(book.clean[i] - q.clean_price) if q.clean_price is not None else abs(clean_price(items[i], q.yld) - book.clean[i]))
    check("round-trip |reprice - quote| (price per 100)", max(rt), 5e-9)
    # batch vs scalar kernels
    rng = np.random.default_rng(0)
    pick = rng.choice(good, size=min(300, good.size), replace=False)
    d_scalar = max(abs(clean_price(items[i], book.yld[i]) - book.clean[i]) for i in pick)
    check("batch vs scalar kernel |dP|", d_scalar, 1e-10)
    ys = np.array([solve_yield(items[i], book.clean[i]) for i in pick])
    check("batch vs scalar solver |dy|", float(np.max(np.abs(ys - book.yld[pick]))), 1e-12)
    # Decimal reference parity
    sub = list(md.bonds.values())
    ref_pick = rng.choice(good, size=min(150, good.size), replace=False)
    worst = 0.0
    for i in ref_pick:
        b = md.bonds[book.ids[i]]
        d, a = reference_price(b, settle, float(book.yld[i]))
        worst = max(worst, abs(float(d) - book.dirty[i]), abs(float(a) - book.accrued[i]))
    check("float engine vs 60-digit Decimal reference |dP|", worst, 1e-9)
    # monotonicity: price strictly decreasing in yield
    grid = np.linspace(-0.01, 0.30, 40)
    viol = 0
    for i in pick[:100]:
        prices = [clean_price(items[i], float(g)) for g in grid]
        viol += int(np.any(np.diff(prices) >= 0))
    check("price strictly decreasing in yield (violations)", float(viol), 0.0)
    # risk sanity
    check("negative modified duration count", float(np.sum(book.modified[good] <= 0)), 0.0)
    check("accrued > one full coupon count", float(sum(1 for i in good if items[i].accrued > items[i].flows[0].coupon + 1e-12)), 0.0)

    # ---------- curve ----------
    curve_info = {}
    if md.curve_instruments:
        inst = []
        for b, c in md.curve_instruments:
            p = prepare(b, settle)
            inst.append((p, c + p.accrued))
        curve = bootstrap(settle, inst)
        reprice = max(abs(price_on_curve(p, curve) - d) for p, d in inst)
        check("curve bootstrap reprices inputs |dP|", reprice, 1e-8)
        curve_info = {"pillars": int(curve.times.size - 1), "reprice_err": reprice}
        if "true_ns" in meta:
            ns = meta["true_ns"]

            def ns_zero(t):
                x = t / ns["tau"]
                f1 = (1 - math.exp(-x)) / x
                return ns["b0"] + ns["b1"] * f1 + ns["b2"] * (f1 - math.exp(-x))

            err = max(abs(curve.zero_rate(float(t)) - ns_zero(float(t))) for t in curve.times[1:])
            curve_info["max_zero_err_vs_truth_bp"] = err * 1e4
        zs = []
        for i in pick[:200]:
            zs.append(z_spread(items[i], curve, book.dirty[i]))
        curve_info["z_spread_bp_median"] = float(np.median(zs) * 1e4)
        curve_info["z_spread_bp_p05_p95"] = [float(np.percentile(zs, 5) * 1e4), float(np.percentile(zs, 95) * 1e4)]
        zchk = max(abs(price_on_curve(items[i], curve, z) - book.dirty[i]) for i, z in zip(pick[:200], zs))
        check("z-spread reprices dirty |dP|", zchk, 1e-8)

    # ---------- elasticity ----------
    el_info = {}
    if md.order_book:
        dem = fit_demand([p for p, _ in md.order_book], [q for _, q in md.order_book])
        plan = optimal_issue_price(dem, supply=450.0, p_min=96.0, p_max=104.0)
        mod_dur = float(np.median(book.modified[good]))
        el_info = {
            "elasticity": dem.elasticity,
            "ci95": list(dem.ci95),
            "r2": dem.r2,
            "n": dem.n,
            "yield_semi_elasticity_per_bp": yield_semi_elasticity(dem, mod_dur) * 1e-4,
            "plan": {"price": plan.price, "quantity": plan.quantity_sold, "proceeds": plan.proceeds, "binding": plan.binding},
        }
        if "true_elasticity" in meta:
            el_info["true_elasticity"] = meta["true_elasticity"]
            el_info["ci_covers_truth"] = bool(dem.ci95[0] <= meta["true_elasticity"] <= dem.ci95[1])

    # ---------- determinism ----------
    digest = _sha([[r["bond_id"], repr(r["yield"]), repr(r["clean"]), repr(r["dv01"])] for r in rows])
    book2 = price_book(prepared, md.quotes)
    rows2 = [[b, repr(float(book2.yld[i])), repr(float(book2.clean[i])), repr(float(book2.dv01[i]))] for i, b in enumerate(book2.ids)]
    digest2 = _sha(rows2)
    checks.append({"name": "determinism: two runs bit-identical (sha256)", "value": 0.0 if digest == digest2 else 1.0, "limit": 0.0, "unit": "", "pass": digest == digest2})

    bench_info = _bench(batch) if bench else {}
    report = {
        "as_of": md.as_of.isoformat(),
        "settle": settle.isoformat(),
        "bonds_loaded": len(md.bonds),
        "bonds_priced": int(ok.sum()),
        "solver_failures": int((~ok).sum()),
        "rejected_records": [{"ref": r, "reason": s} for r, s in md.rejected] + [{"ref": b, "reason": s} for b, s in prep_rejects],
        "timing_sec": {"prepare": t_prep, "vector_price_solve_risk": t_price, "total": time.perf_counter() - t_start},
        "workers": workers,
        "checks": checks,
        "all_checks_pass": all(c["pass"] for c in checks),
        "curve": curve_info,
        "elasticity": el_info,
        "bench": bench_info,
        "results_sha256": digest,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def print_report(r: dict) -> None:
    print(f"as_of {r['as_of']}  settle {r['settle']}  workers {r['workers']}")
    print(f"bonds loaded {r['bonds_loaded']}  priced {r['bonds_priced']}  solver failures {r['solver_failures']}")
    print(f"rejected records: {len(r['rejected_records'])}")
    for x in r["rejected_records"][:12]:
        print(f"  - {x['ref']}: {x['reason']}")
    t = r["timing_sec"]
    print(f"timing: prepare {t['prepare']:.2f}s  vector price+solve+risk {t['vector_price_solve_risk']:.3f}s  total {t['total']:.1f}s")
    print("invariant audit:")
    for c in r["checks"]:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['name']}: {c['value']:.3g} (limit {c['limit']:.3g})")
    if r["curve"]:
        print("curve:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["curve"].items()}))
    if r["elasticity"]:
        e = r["elasticity"]
        print(f"elasticity: {e['elasticity']:.3f}  CI95 [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]  R2 {e['r2']:.3f}"
              + (f"  truth {e['true_elasticity']} covered={e['ci_covers_truth']}" if "true_elasticity" in e else ""))
        print(f"  issue plan: price {e['plan']['price']:.3f} qty {e['plan']['quantity']:.1f} proceeds {e['plan']['proceeds']:.1f} ({e['plan']['binding']})")
    if r["bench"]:
        b = r["bench"]
        print(f"kernel throughput ({b['rows']} bonds): price {b['price_per_sec']:,.0f}/s  yield-solve {b['yield_solve_per_sec']:,.0f}/s  risk {b['risk_per_sec']:,.0f}/s")
    print(f"results sha256 {r['results_sha256'][:16]}...  ALL CHECKS PASS: {r['all_checks_pass']}")
