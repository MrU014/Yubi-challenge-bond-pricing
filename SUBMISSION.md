# Problem 1 – High-Precision Bond Pricing Engine

- **Candidate Name:** Anas Badat
- **Institution & Roll Identifier:** VIT Chennai | 23BCE1530
- **GitHub Repository Link:** https://github.com/MrU014/Yubi-challenge-bond-pricing
- **Target Commit Hash:** 2bd013c6bb231513792f452885c922566dc581ef (code commit; a docs-only commit adds this line)

## 1. Problem Definition
Build a deterministic, fast engine that turns term sheets (coupon, dates, day-count, calendar, amortization, step-ups) and market data into cash flows, prices and yields, with risk numbers, a discount curve, and a demand-elasticity estimate.

## 2. Solution Approach
**User flow:** (1) load a market file; bad records are rejected with a reason, the rest continue; (2) each bond becomes dated cash flows; (3) a quote (price or yield) is converted to the other, with accrued, duration, convexity, DV01; (4) a curve is bootstrapped and z-spreads computed; (5) an order book gives an elasticity and a best issue price; (6) the run audits itself and exits non-zero if any invariant fails.

**Trade-offs:** exact `Fraction` day counts (no input rounding) vs speed; one numpy batch kernel vs per-bond flexibility; synthetic data with known ground truth (no real feed available).

## 3. User Interface
CLI: `python -m yubi_bond demo | price`; writes `out/results.csv`, `out/report.json`.

## 4. Architecture & Technical Approach
**Formulation.** Dirty price `P(y) = Σ CF_i·(1+y/f)^(−f·t_i)`; clean = dirty − accrued. `t_i` accumulates exact day-count fractions between payment dates (ACT/360, ACT/365F, 30/360 US, 30E/360, ACT/ACT ISDA and ICMA). Duration, convexity and DV01 are analytic derivatives. Yield solve: Newton with a bracket and bisection fallback (price is strictly decreasing and convex in `y`, so the root is unique). Curve: log-linear discount factors, bootstrapped by bisection. Elasticity: `Q = A·P^(−ε)` by log-log OLS with a t-based 95% interval; `dlnQ/dy = ε·D_mod` links it to yield.

**Choices.** Schedules are built backward from maturity. Batches are `(flows × bonds)` numpy arrays in chunks sorted by flow count (a 30-year monthly bond has 360 flows; dense padding ran out of memory). Sums use `cumsum` (fixed order). numpy is the only runtime dependency; QuantLib is test-only.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed (all tested):** price→yield→price round trip ≤ 1e-9; par bond (coupon = yield, on a coupon date) = 100; price strictly decreasing in yield; duration and convexity positive; 0 ≤ accrued ≤ one coupon; principal sums to 100 (plus redemption premium); curve reprices its inputs; z-spread reprices the bond; a bond's result is **bit-identical** alone, in any batch, any order, any chunk size; two runs give the same SHA-256.
**Parity:** day counts, schedules, US calendar, prices, accrued, duration, convexity match QuantLib; the float engine matches a 60-digit Decimal pricer.
**Edge cases:** leap day, end-of-month, settlement on a coupon date, matured bond, negative yields, y near −f, zero-coupon, stubs, amortizing, step-ups, holiday-adjusted payments, NaN/negative prices, duplicate/unknown IDs, malformed dates. Kernels are single-threaded and pure; preparation uses an order-preserving process pool.

## 6. Benchmarks
i5-11300H, Python 3.12.3, numpy 2.5.5, one thread in kernels; 100k bonds tiled from 3,000 mixed bonds (mean 41 flows); 7 repeats, median. Raw: `docs/benchmarks.json`; ±30% run-to-run.
- Price: ~290–320k bonds/s. Yield solve: ~80–90k/s. Price + all risk: ~250k/s.
- Single bond: price p50 11 µs, p99 43 µs; yield solve p50 141 µs, p99 205 µs.
- Baseline QuantLib `bondYield`: ~8.9k/s → vectorised solver ≈ 9× faster. Scalar solver is ~0.8× QuantLib (no vector advantage).
- Accuracy on sample: round trip 2.4e-12; vs Decimal 8e-13; vs QuantLib ≤ 7e-12 (1,500 random bonds).
- Curve recovers true zero rates within 0.14 bp; elasticity 2.38, CI95 [2.02, 2.75] contains the true 2.4 (synthetic).
- Whole demo (3,000 bonds): ~7 s.

## 7. Trade-Offs & Scalability
Bottleneck is **cash-flow preparation** (dates and day counts in Python): ~1.8k bonds/s per core, ~3.5k with 8 processes, 100× slower than the kernels. At 10× data it dominates. Fix: cache schedules by structure, port `schedule.py` to Rust/numba, shard the work. Replacing `Fraction` with integers gave no gain, so I reverted it. Not covered: floating-rate/callable bonds, real lunar holidays, real feeds, bit-identity across CPUs.

## 8. AI Assistance Audit Log
**Tool:** Claude (Claude Code, Sonnet 5.5) wrote most code and tests; I directed it and reviewed.
**Flaws found and fixed:**
1. *Wrong discount time for 30/360 mid-period settlement* (AI measured from settlement; QuantLib from period start). 6 of 600 random bonds differed by up to 0.03. Fix: `dcf(start, pay) − dcf(start, settle)`; now ≤ 7e-12.
2. *`0 × inf = NaN`* at extreme yields broke the solver bracket; property test found it. Fix: cap the exponent at 700.
3. *Results changed in the last digit with batch size* (numpy `sum` re-associates). Property test found it. Fix: `cumsum`.
4. *US calendar missed the 31-Dec observed holiday* (QuantLib comparison).
5. *ICMA first-stub reference period* differed from QuantLib by a day (month-length clamping); found by a property hunt. Fix: reference = first regular date − one tenor; regression test.
