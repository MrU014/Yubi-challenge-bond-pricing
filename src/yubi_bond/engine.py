"""High-level helpers: parallel preparation and portfolio pricing."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .batch import STATUS_OK, BondBatch, risk_batch, solve_yield_batch, clean_batch
from .bond import Bond
from .io import Quote
from .pricing import MaturedBondError, Prepared, PricingError, prepare


def _prepare_one(args: tuple[Bond, date]) -> Prepared | str:
    bond, settle = args
    try:
        return prepare(bond, settle)
    except (MaturedBondError, PricingError, ValueError) as exc:
        return str(exc)


def prepare_many(
    bonds: Sequence[Bond], settle: date, workers: int = 1, chunksize: int = 128
) -> tuple[list[Prepared], list[tuple[str, str]]]:
    """Prepare cash flows for many bonds; order is preserved (deterministic).

    Returns ``(prepared, rejected)`` where ``rejected`` holds ``(bond_id, reason)``.
    """
    jobs = [(b, settle) for b in bonds]
    if workers > 1 and len(jobs) >= 4 * chunksize:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_prepare_one, jobs, chunksize=chunksize))
    else:
        results = [_prepare_one(j) for j in jobs]
    ok: list[Prepared] = []
    bad: list[tuple[str, str]] = []
    for b, r in zip(bonds, results):
        if isinstance(r, str):
            bad.append((b.bond_id, r))
        else:
            ok.append(r)
    return ok, bad


@dataclass(frozen=True)
class PricedBook:
    ids: tuple[str, ...]
    yld: np.ndarray
    clean: np.ndarray
    dirty: np.ndarray
    accrued: np.ndarray
    macaulay: np.ndarray
    modified: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray
    status: np.ndarray  # 0 ok, else see batch.STATUS_*


def price_book(prepared: Sequence[Prepared], quotes: dict[str, Quote]) -> PricedBook:
    """Price/solve a whole book from quotes (clean price or yield) in one vectorised pass."""
    items = [p for p in prepared if p.bond_id in quotes]
    batch = BondBatch.from_prepared(items)
    n = len(items)
    y = np.full(n, np.nan)
    clean_in = np.full(n, np.nan)
    have_y = np.zeros(n, dtype=bool)
    for i, p in enumerate(items):
        q = quotes[p.bond_id]
        if q.yld is not None:
            y[i] = q.yld
            have_y[i] = True
        else:
            clean_in[i] = q.clean_price
    status = np.zeros(n, dtype=np.int8)
    if (~have_y).any():
        sub = np.flatnonzero(~have_y)
        ys, st = solve_yield_batch(batch.take(sub), clean_in[sub])
        y[sub] = ys
        status[sub] = st
    good = status == STATUS_OK
    rb_y = np.where(good & np.isfinite(y), y, 0.0)
    rb = risk_batch(batch, rb_y)
    nan = np.full(n, np.nan)

    def mask(a: np.ndarray) -> np.ndarray:
        return np.where(good, a, nan)

    return PricedBook(
        ids=batch.ids,
        yld=mask(y),
        clean=mask(rb.clean),
        dirty=mask(rb.dirty),
        accrued=batch.accrued,
        macaulay=mask(rb.macaulay),
        modified=mask(rb.modified),
        convexity=mask(rb.convexity),
        dv01=mask(rb.dv01),
        status=status,
    )


__all__ = ["prepare_many", "price_book", "PricedBook", "clean_batch"]
