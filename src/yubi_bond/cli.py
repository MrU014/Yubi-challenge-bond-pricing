"""Command line: ``python -m yubi_bond demo|price``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from .bond import Bond
from .daycount import parse_daycount
from .pricing import prepare, risk
from .report import print_report, run_demo
from .solver import solve_yield


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yubi_bond", description="Bond pricing engine")
    sub = ap.add_subparsers(dest="cmd")

    d = sub.add_parser("demo", help="price the sample market file, audit invariants, write reports")
    d.add_argument("--data", default="data/sample/market.json")
    d.add_argument("--out", default="out")
    d.add_argument("--settle", type=date.fromisoformat, default=None)
    d.add_argument("--workers", type=int, default=None)
    d.add_argument("--no-bench", action="store_true")

    p = sub.add_parser("price", help="price a single bond from the command line")
    p.add_argument("--issue", type=date.fromisoformat, required=True)
    p.add_argument("--maturity", type=date.fromisoformat, required=True)
    p.add_argument("--coupon", type=float, required=True, help="annual rate, e.g. 0.0725")
    p.add_argument("--freq", type=int, default=2)
    p.add_argument("--daycount", default="30/360")
    p.add_argument("--calendar", default="WEEKENDS")
    p.add_argument("--convention", default="MODIFIED_FOLLOWING")
    p.add_argument("--settle", type=date.fromisoformat, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--yield", dest="yld", type=float)
    g.add_argument("--clean", type=float)

    a = ap.parse_args(argv)
    if a.cmd == "price":
        b = Bond("CLI", a.issue, a.maturity, a.coupon, a.freq, parse_daycount(a.daycount), convention=a.convention, calendar=a.calendar)
        prep = prepare(b, a.settle)
        y = a.yld if a.yld is not None else solve_yield(prep, a.clean)
        print(json.dumps(risk(prep, y).__dict__ | {"yield": y}, indent=2))
        return 0
    rep = run_demo(a.data, a.out, settle=getattr(a, "settle", None), workers=getattr(a, "workers", None), bench=not getattr(a, "no_bench", False))
    print_report(rep)
    return 0 if rep["all_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
