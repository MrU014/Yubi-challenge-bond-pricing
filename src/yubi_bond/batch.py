"""Vectorised batch kernels: price / yield / risk for many bonds at once.

Layout and determinism
----------------------
Cash flows are stored *flow-major* as dense ``(N, B)`` matrices (``N`` flows by
``B`` bonds); padding has zero amount, so it contributes exactly ``+0.0``.  Sums
run over axis 0, which NumPy performs as strictly sequential row accumulation
(no pairwise re-association), so a bond's result is **bit-identical regardless of
what else is in the batch, how it is chunked, or how much padding it carries**.
Rows are processed in chunks sorted by flow count to bound memory (a 30y monthly
bond has 360 flows) and to avoid padding waste.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .numerics import seqsum
from .pricing import Prepared

STATUS_OK = 0
STATUS_PRICE_TOO_LOW = 1  # no yield <= Y_MAX reproduces the price
STATUS_PRICE_TOO_HIGH = 2  # price above value at y -> -f
STATUS_BAD_INPUT = 3  # NaN / non-positive price
STATUS_NO_CONVERGENCE = 4

Y_MAX = 100.0
EXP_CAP = 700.0  # exp(700) ~ 1e304: keeps 0 * huge finite (never 0 * inf = NaN)
DEFAULT_CHUNK = 2048


@dataclass(frozen=True)
class BondBatch:
    ids: tuple[str, ...]
    freq: np.ndarray  # (B,) yield compounding frequency
    cf: np.ndarray  # (N, B) cash-flow amounts
    t: np.ndarray  # (N, B) cumulative discount times (years)
    accrued: np.ndarray  # (B,)
    nflow: np.ndarray  # (B,) number of real (non-padding) flows

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def from_prepared(cls, items: Sequence[Prepared]) -> "BondBatch":
        b = len(items)
        n = max((x.cf.size for x in items), default=0)
        cf = np.zeros((n, b))
        t = np.zeros((n, b))
        for i, x in enumerate(items):
            k = x.cf.size
            cf[:k, i] = x.cf
            t[:k, i] = x.t
        return cls(
            ids=tuple(x.bond_id for x in items),
            freq=np.array([x.freq for x in items], dtype=np.float64),
            cf=cf,
            t=t,
            accrued=np.array([x.accrued for x in items], dtype=np.float64),
            nflow=np.array([x.cf.size for x in items], dtype=np.int64),
        )

    def take(self, idx: np.ndarray) -> "BondBatch":
        idx = np.asarray(idx)
        n = int(self.nflow[idx].max()) if idx.size else 0
        return BondBatch(
            tuple(self.ids[i] for i in idx),
            self.freq[idx],
            np.ascontiguousarray(self.cf[:n, idx]),
            np.ascontiguousarray(self.t[:n, idx]),
            self.accrued[idx],
            self.nflow[idx],
        )

    def tile(self, reps: int) -> "BondBatch":
        return BondBatch(
            self.ids * reps,
            np.tile(self.freq, reps),
            np.tile(self.cf, (1, reps)),
            np.tile(self.t, (1, reps)),
            np.tile(self.accrued, reps),
            np.tile(self.nflow, reps),
        )


def _chunks(batch: BondBatch, chunk: int):
    order = np.argsort(batch.nflow, kind="stable")
    for s in range(0, order.size, chunk):
        yield order[s : s + chunk]


# ----------------------------------------------------------------- core kernels
def _dirty(cf, t, f, y):
    with np.errstate(over="ignore", invalid="ignore"):
        return seqsum(cf * np.exp(np.minimum(-(f * t) * np.log1p(y / f), EXP_CAP)))


def _price_d1(cf, t, f, y):
    n = f * t
    base = 1.0 + y / f
    with np.errstate(over="ignore", invalid="ignore"):
        pv = cf * np.exp(np.minimum(-n * np.log(base), EXP_CAP))
        price = seqsum(pv)
        d1 = -seqsum(n * pv) / (f * base)
    return price, d1


def _solve_core(sub: BondBatch, clean: np.ndarray, guess: float, tol: float, max_iter: int):
    nb = len(sub)
    f = sub.freq
    status = np.full(nb, STATUS_OK, dtype=np.int8)
    y_out = np.full(nb, np.nan)
    bad = ~(np.isfinite(clean) & (clean > 0))
    status[bad] = STATUS_BAD_INPUT
    target = clean + sub.accrued
    lo = -f * (1.0 - 1e-9)
    hi = np.full(nb, Y_MAX)
    p_hi = _dirty(sub.cf, sub.t, f, hi)
    p_lo = _dirty(sub.cf, sub.t, f, lo)
    low = ~(p_hi <= target)
    high = ~(p_lo >= target)
    status[~bad & low] = STATUS_PRICE_TOO_LOW
    status[~bad & ~low & high] = STATUS_PRICE_TOO_HIGH
    active = np.flatnonzero(status == STATUS_OK)
    y = np.clip(np.full(nb, guess), lo + 1e-6, hi)
    for _ in range(max_iter):
        if active.size == 0:
            break
        a = active
        ya = y[a]
        price, d1 = _price_d1(sub.cf[:, a], sub.t[:, a], f[a], ya)
        diff = price - target[a]
        lo_a = np.where(diff > 0, ya, lo[a])
        hi_a = np.where(diff < 0, ya, hi[a])
        lo[a], hi[a] = lo_a, hi_a
        with np.errstate(divide="ignore", invalid="ignore"):
            y_new = ya - diff / d1
        bad_step = ~(np.isfinite(y_new) & (y_new > lo_a) & (y_new < hi_a))
        y_new = np.where(bad_step, 0.5 * (lo_a + hi_a), y_new)
        exact = diff == 0.0
        done = exact | (np.abs(y_new - ya) <= tol * np.maximum(1.0, np.abs(ya)))
        y_new = np.where(exact, ya, y_new)
        y[a] = y_new
        fin = a[done]
        y_out[fin] = y[fin]
        active = a[~done]
    status[active] = STATUS_NO_CONVERGENCE
    return y_out, status


# ------------------------------------------------------------------ public API
def dirty_batch(batch: BondBatch, y: np.ndarray, chunk: int = DEFAULT_CHUNK) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    out = np.empty(len(batch))
    for idx in _chunks(batch, chunk):
        s = batch.take(idx)
        out[idx] = _dirty(s.cf, s.t, s.freq, y[idx])
    return out


def clean_batch(batch: BondBatch, y: np.ndarray, chunk: int = DEFAULT_CHUNK) -> np.ndarray:
    return dirty_batch(batch, y, chunk) - batch.accrued


def solve_yield_batch(
    batch: BondBatch,
    clean: np.ndarray,
    guess: float = 0.05,
    tol: float = 1e-14,
    max_iter: int = 200,
    chunk: int = DEFAULT_CHUNK,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised safeguarded Newton.  Returns ``(yield, status)``; failed rows are NaN."""
    clean = np.asarray(clean, dtype=np.float64)
    y_out = np.full(len(batch), np.nan)
    status = np.zeros(len(batch), dtype=np.int8)
    for idx in _chunks(batch, chunk):
        y_c, s_c = _solve_core(batch.take(idx), clean[idx], guess, tol, max_iter)
        y_out[idx] = y_c
        status[idx] = s_c
    return y_out, status


@dataclass(frozen=True)
class RiskBatch:
    dirty: np.ndarray
    clean: np.ndarray
    macaulay: np.ndarray
    modified: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray


def risk_batch(batch: BondBatch, y: np.ndarray, chunk: int = DEFAULT_CHUNK) -> RiskBatch:
    y = np.asarray(y, dtype=np.float64)
    nb = len(batch)
    names = ("dirty", "macaulay", "modified", "convexity", "dv01")
    res = {k: np.empty(nb) for k in names}
    for idx in _chunks(batch, chunk):
        s = batch.take(idx)
        f = s.freq
        yy = y[idx]
        n = f * s.t
        base = 1.0 + yy / f
        with np.errstate(over="ignore", invalid="ignore"):
            pv = s.cf * np.exp(np.minimum(-n * np.log(base), EXP_CAP))
            price = seqsum(pv)
            d1 = -seqsum(n * pv) / (f * base)
            d2 = seqsum(n * (n + 1.0) * pv) / (f**2 * base**2)
        mod = -d1 / price
        res["dirty"][idx] = price
        res["modified"][idx] = mod
        res["macaulay"][idx] = mod * base
        res["convexity"][idx] = d2 / price
        res["dv01"][idx] = -d1 * 1e-4
    return RiskBatch(res["dirty"], res["dirty"] - batch.accrued, res["macaulay"], res["modified"], res["convexity"], res["dv01"])


def map_rows(batch: BondBatch, fn: Callable[[BondBatch], np.ndarray], chunk: int = DEFAULT_CHUNK) -> np.ndarray:
    out = np.empty(len(batch))
    for idx in _chunks(batch, chunk):
        out[idx] = fn(batch.take(idx))
    return out
