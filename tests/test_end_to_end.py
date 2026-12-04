"""End-to-end: the one-command demo on the shipped sample data."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sample" / "market.json"


def _run(out):
    return subprocess.run(
        [sys.executable, "-m", "yubi_bond", "demo", "--data", str(DATA), "--out", str(out), "--no-bench"],
        cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=170,
    )


def test_demo_passes_all_invariants_and_is_deterministic_across_processes(tmp_path):
    r1, r2 = _run(tmp_path / "a"), _run(tmp_path / "b")
    assert r1.returncode == 0, r1.stdout + r1.stderr
    a = json.loads((tmp_path / "a" / "report.json").read_text())
    b = json.loads((tmp_path / "b" / "report.json").read_text())
    assert a["all_checks_pass"] and a["solver_failures"] == 0 and a["bonds_priced"] >= 3000
    assert a["results_sha256"] == b["results_sha256"]
    assert (tmp_path / "a" / "results.csv").read_bytes() == (tmp_path / "b" / "results.csv").read_bytes()
    assert len(a["rejected_records"]) == 8  # the deliberately malformed sample records, none crash the run


def test_sample_generator_is_seeded(tmp_path):
    out = tmp_path / "m.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_sample_data.py"), "--n", "3000", "--out", str(out)], check=True,
                   cwd=ROOT, capture_output=True, timeout=120)
    assert out.read_bytes() == DATA.read_bytes()


def test_cli_single_bond(tmp_path):
    r = subprocess.run([sys.executable, "-m", "yubi_bond", "price", "--issue", "2024-01-15", "--maturity", "2034-01-15",
                        "--coupon", "0.07", "--settle", "2026-12-04", "--clean", "100", "--calendar", "NULL"],
                       cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert 0.06 < out["yield"] < 0.08 and out["dv01"] > 0
