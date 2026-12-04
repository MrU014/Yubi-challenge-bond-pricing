# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

A deterministic bond pricing engine. Give it a bond's term sheet (coupon, dates, day-count rule, holiday calendar) and either a **price** or a **yield**. It returns the other one, plus accrued interest and risk numbers (duration, convexity, DV01). It also builds a discount curve, computes z-spreads, and estimates price elasticity of demand from an order book.

## Run it (one command)

```bash
make run                                   # local: makes a venv, installs pinned deps, prices the sample data (~10 s)
# or
docker build -t yubi-bond . && docker run --rm yubi-bond
```

You get a printed report and two files in `out/`: `results.csv` (one row per bond) and `report.json` (checks, timings, benchmarks).
Exit code is `0` only if every invariant check passes.

Other commands: `make test` (68 tests), `make bench` (writes `docs/benchmarks.json`), `make sample` (regenerates the seeded sample data).
Price one bond by hand:

```bash
PYTHONPATH=src python -m yubi_bond price --issue 2024-01-15 --maturity 2034-01-15 \
  --coupon 0.07 --settle 2026-12-04 --clean 100 --calendar NULL
```

## How it flows

```
market.json ──► io.py (validate each record, reject bad ones, keep going)
            ──► bond.py + schedule.py + calendars.py + daycount.py   (term sheet → dated cash flows)
            ──► pricing.py (one bond)  /  batch.py (many bonds at once with numpy)
            ──► solver.py (price → yield, safeguarded Newton)
            ──► curve.py (bootstrap curve, z-spread)   elasticity.py (demand curve, best issue price)
            ──► report.py (self-audit of invariants, CSV/JSON output)
```

| File | Plain-English job |
|---|---|
| `dates.py` | add months to a date safely (28 Feb, 31st, leap years) |
| `daycount.py` | "how many years between two dates" under 6 market rules, as exact fractions |
| `calendars.py` | which days are business days; move a date by Following / Modified Following / Preceding |
| `schedule.py` | build the list of coupon periods from maturity backwards (short/long stubs, end-of-month) |
| `bond.py` | the term sheet (validated) and its cash flows (coupons, amortization, step-ups) |
| `pricing.py` | price from yield, accrued interest, duration, convexity, DV01 |
| `solver.py` | yield from price (Newton's method with a safety net) |
| `batch.py` | same maths for thousands of bonds at once |
| `curve.py` | discount curve from bond prices; z-spread |
| `elasticity.py` | how demand reacts to price; best issue price |
| `reference.py` | slow 60-digit `Decimal` pricer used only to check the fast one |

## The maths in one paragraph

A bond is a list of future payments. Its price is each payment divided by `(1 + y/f)^(f·t)`, summed up, where `y` is the yield, `f` the coupons per year and `t` the years until that payment. Clean price = that sum minus accrued interest. Going from price to yield means finding the `y` that makes the sum match, which the solver does with Newton's method (and bisection if Newton steps out of bounds).

## Tests

`tests/` checks: day counts, calendars and schedules against QuantLib; prices, accrued, duration, convexity against QuantLib; the float engine against the 60-digit Decimal pricer; property tests (round trip, par bond = 100, price falls as yield rises, bit-identical results however you batch); bad-input handling; elasticity confidence intervals by Monte-Carlo; and the whole demo end to end. See `SUBMISSION.md` and `docs/EXPLAIN.md`.

## Honest limits

- Indian lunar holidays (Diwali, Holi, Eid) cannot be computed by rule. The `INDIA` calendar has only the fixed national days; pass others through `holidays`.
- Sample data is synthetic (seeded). Real market feeds were not available.
- Cash-flow *preparation* (dates, day counts) is the slow stage, about 2–4k bonds/s. The pricing kernels do 80k–320k bonds/s per core.
