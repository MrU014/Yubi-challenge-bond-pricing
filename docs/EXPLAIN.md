# Explain-it-simply cheat sheet (for the live defense)

## 30-second pitch
"It turns a bond term sheet into dated cash flows, then prices them. Price and yield convert both ways. I check every number three ways: against QuantLib, against a slow 60-digit Decimal version, and with property tests that must hold for any bond. Same input always gives the same output."

## Words you will be asked about
- **Clean vs dirty price**: dirty = what you actually pay = clean + accrued interest. Clean is the quoted price.
- **Accrued interest**: coupon earned since the last coupon date but not yet paid.
- **Yield (YTM)**: the single discount rate that makes the cash flows worth the price.
- **Day-count**: the rule for "how many years between two dates". 30/360 treats every month as 30 days; ACT/365 counts real days over 365; ACT/ACT counts real days over the real year length.
- **Business-day convention**: if a payment lands on a holiday, move it (Following = next business day; Modified Following = next, unless that changes month, then previous).
- **Stub**: a first or last coupon period that is shorter or longer than normal.
- **EOM**: if maturity is month-end, all coupon dates are month-end.
- **Duration**: roughly how long you wait for your money, and how much price moves per 1% yield move. **Convexity** = curvature of that. **DV01** = price change per 1 basis point.
- **Z-spread**: extra yield over the government curve that reproduces a bond's price.
- **Elasticity**: if price rises 1%, demand falls by ε%.

## Why each design choice (and the one-line answer)
| Question | Answer |
|---|---|
| Why Newton + bisection? | Newton is fast; price is strictly decreasing in yield, so a bracket always exists and bisection is a safe fallback. Never fails to converge. |
| Why `Fraction` for day counts? | Day counts are integer ratios. Exact fractions mean no rounding in the inputs, so differences against the Decimal check are pure float error (~1e-13). |
| Why numpy batches? | One formula for thousands of bonds, done in C. About 9× faster than QuantLib's one-at-a-time solver in my benchmark. |
| Why `cumsum` instead of `sum`? | `sum` may add numbers in a different order depending on array size, changing the last digit. `cumsum` always adds in the same order, so a bond's result never depends on its neighbours. Tested. |
| Why chunks sorted by length? | A 30-year monthly bond has 360 flows. Padding every bond to 360 used >10 GB and crashed. Sorting and chunking fixed it. |
| Why reject bad records instead of failing? | One bad row in a feed must not stop the other 3000. Each is rejected with a reason. |
| Why Decimal reference? | Independent slow implementation; if fast and slow agree to 1e-9, the formula is implemented right. |
| Elasticity model? | `Q = A·P^(-ε)`, fitted by log-log regression with a confidence interval. Simple and explainable; limit: assumes constant elasticity. |

## "What if they change the rules?" (likely live asks)
- **New day-count**: add a branch in `daycount.py` and one test comparing to QuantLib.
- **Different yield compounding**: change `Bond.yield_frequency`; formula is the same with a different `f`.
- **Floating-rate / callable**: new cash-flow generator in `bond.py`; the pricing kernels are unchanged because they only see amounts and times.
- **10× more bonds**: pricing kernels scale (add processes). Bottleneck is date/schedule preparation in Python (~3k bonds/s): cache schedules by structure, or port `schedule.py` to Rust/numba.
- **Bit-identical across machines?** Not promised. Same machine and same pinned build: yes. Across CPUs the `exp` library may differ in the last digit.

## Bugs found during building (good stories)
1. First coupon timing for 30/360 was off when settling mid-period. QuantLib comparison caught it; fixed by measuring from the period start.
2. `0 × infinity = NaN` at extreme yields. Property tests caught it; fixed by capping the exponent.
3. Results changed in the last digit depending on batch size. Property test caught it; fixed with `cumsum`.
4. US calendar missed "31 Dec observed when 1 Jan is Saturday". QuantLib comparison caught it.
5. Benchmark crashed with out-of-memory. Fixed with sorted chunking.
5b. ICMA first short coupon period used a reference date one day different from QuantLib. Property-test hunt found it; fixed and a regression test added.
6. An "optimization" (integers instead of fractions) gave no speedup. I measured, then reverted it.
