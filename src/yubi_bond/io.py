"""Market-data / term-sheet loading with strict, per-record validation.

A malformed record never poisons the batch: it is rejected with a reason and
loading continues (``LoadResult.rejected``).  Nothing is silently coerced.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from .bond import Bond, TermSheetError
from .daycount import parse_daycount

_BOND_KEYS = {
    "bond_id", "issue_date", "maturity", "coupon_rate", "frequency", "daycount", "convention",
    "calendar", "holidays", "eom", "adjust_accrual", "stub", "rule", "redemption", "amortization", "step_ups",
}
_REQUIRED = {"bond_id", "issue_date", "maturity", "coupon_rate", "frequency", "daycount"}


class DataError(ValueError):
    pass


def _date(v: Any, field_name: str) -> date:
    if not isinstance(v, str):
        raise DataError(f"{field_name}: expected ISO date string, got {type(v).__name__}")
    try:
        return date.fromisoformat(v)
    except ValueError as exc:
        raise DataError(f"{field_name}: invalid date {v!r}") from exc


def _daycount(v: Any):
    try:
        return parse_daycount(v)
    except ValueError as exc:
        raise DataError(str(exc)) from exc


def _num(v: Any, field_name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise DataError(f"{field_name}: expected number, got {v!r}")
    if not math.isfinite(v):
        raise DataError(f"{field_name}: must be finite")
    return float(v)


def parse_bond(rec: dict[str, Any]) -> Bond:
    if not isinstance(rec, dict):
        raise DataError("bond record must be an object")
    unknown = set(rec) - _BOND_KEYS
    if unknown:
        raise DataError(f"unknown fields {sorted(unknown)}")
    missing = _REQUIRED - set(rec)
    if missing:
        raise DataError(f"missing fields {sorted(missing)}")
    if not isinstance(rec["frequency"], int) or isinstance(rec["frequency"], bool):
        raise DataError("frequency must be an integer")
    kw: dict[str, Any] = dict(
        bond_id=str(rec["bond_id"]),
        issue_date=_date(rec["issue_date"], "issue_date"),
        maturity=_date(rec["maturity"], "maturity"),
        coupon_rate=_num(rec["coupon_rate"], "coupon_rate"),
        frequency=rec["frequency"],
        daycount=_daycount(rec["daycount"]),
    )
    for k in ("convention", "calendar", "stub", "rule"):
        if k in rec:
            kw[k] = rec[k]
    for k in ("eom", "adjust_accrual"):
        if k in rec:
            if not isinstance(rec[k], bool):
                raise DataError(f"{k} must be boolean")
            kw[k] = rec[k]
    if "redemption" in rec:
        kw["redemption"] = _num(rec["redemption"], "redemption")
    if "holidays" in rec:
        kw["holidays"] = tuple(_date(d, "holidays") for d in rec["holidays"])
    if "amortization" in rec:
        kw["amortization"] = tuple((_date(d, "amortization.date"), _num(x, "amortization.fraction")) for d, x in rec["amortization"])
    if "step_ups" in rec:
        kw["step_ups"] = tuple((_date(d, "step_ups.date"), _num(x, "step_ups.rate")) for d, x in rec["step_ups"])
    try:
        return Bond(**kw)
    except (TermSheetError, TypeError, ValueError) as exc:
        raise DataError(str(exc)) from exc


@dataclass(frozen=True)
class Quote:
    bond_id: str
    clean_price: float | None = None
    yld: float | None = None


def parse_quote(rec: dict[str, Any]) -> Quote:
    if not isinstance(rec, dict) or "bond_id" not in rec:
        raise DataError("quote needs bond_id")
    unknown = set(rec) - {"bond_id", "clean_price", "yield"}
    if unknown:
        raise DataError(f"unknown quote fields {sorted(unknown)}")
    has_p, has_y = "clean_price" in rec, "yield" in rec
    if has_p == has_y:
        raise DataError(f"{rec['bond_id']}: give exactly one of clean_price / yield")
    if has_p:
        p = _num(rec["clean_price"], "clean_price")
        if not 0 < p < 1000:
            raise DataError(f"{rec['bond_id']}: clean_price {p} outside (0, 1000)")
        return Quote(str(rec["bond_id"]), clean_price=p)
    y = _num(rec["yield"], "yield")
    if not -1 < y < 10:
        raise DataError(f"{rec['bond_id']}: yield {y} outside (-1, 10)")
    return Quote(str(rec["bond_id"]), yld=y)


@dataclass
class MarketData:
    as_of: date
    bonds: dict[str, Bond] = field(default_factory=dict)
    quotes: dict[str, Quote] = field(default_factory=dict)
    curve_instruments: list[tuple[Bond, float]] = field(default_factory=list)  # (bond, clean price)
    order_book: list[tuple[float, float]] = field(default_factory=list)  # (price, quantity)
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (record ref, reason)


def load_market_data(path: str | Path) -> MarketData:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise DataError("top level must be an object")
    md = MarketData(as_of=_date(raw.get("as_of"), "as_of"))
    for i, rec in enumerate(raw.get("bonds", [])):
        ref = f"bonds[{i}]"
        try:
            b = parse_bond(rec)
            if b.bond_id in md.bonds:
                raise DataError(f"duplicate bond_id {b.bond_id}")
            md.bonds[b.bond_id] = b
        except (DataError, ValueError) as exc:
            md.rejected.append((ref, str(exc)))
    for i, rec in enumerate(raw.get("quotes", [])):
        ref = f"quotes[{i}]"
        try:
            q = parse_quote(rec)
            if q.bond_id not in md.bonds:
                raise DataError(f"quote for unknown bond {q.bond_id}")
            if q.bond_id in md.quotes:
                raise DataError(f"duplicate quote for {q.bond_id}")
            md.quotes[q.bond_id] = q
        except (DataError, ValueError) as exc:
            md.rejected.append((ref, str(exc)))
    for i, rec in enumerate(raw.get("curve_instruments", [])):
        ref = f"curve_instruments[{i}]"
        try:
            b = parse_bond(rec["bond"])
            md.curve_instruments.append((b, _num(rec["clean_price"], "clean_price")))
        except (DataError, KeyError, ValueError) as exc:
            md.rejected.append((ref, str(exc)))
    for i, rec in enumerate(raw.get("order_book", [])):
        try:
            md.order_book.append((_num(rec["price"], "price"), _num(rec["quantity"], "quantity")))
        except (DataError, KeyError, TypeError) as exc:
            md.rejected.append((f"order_book[{i}]", str(exc)))
    return md
