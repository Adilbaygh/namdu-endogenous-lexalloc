"""Fast unit tests:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lexalloc.instances import benchmark, random_instance, stage3_counterexample  # noqa: E402
from lexalloc.model import build_layout, reconstruct_flows, terminal_withdrawals  # noqa: E402
from lexalloc.solve import (dual_guarantee, fixed_share_lambda, fixed_share_layout,  # noqa: E402
                            solve_hierarchy)


@pytest.mark.parametrize("case,exp", [("endogenous", 1.0), ("time", 0.6), ("season", 0.7),
                                      ("both", 0.6)])
def test_table1(case, exp):
    inst = benchmark(case)
    assert abs(solve_hierarchy(inst, "full")["lambda"] - exp) < 1e-9
    assert abs(solve_hierarchy(inst, "rowgen")["lambda"] - exp) < 1e-9


def test_fixed_share_closed_form():
    inst = benchmark("fixed")
    assert abs(fixed_share_lambda(inst, build_layout(inst))[0] - 0.4) < 1e-12


def test_row_counts_match_manuscript():
    for n, rows in ((20, 238), (80, 958), (200, 2398)):
        assert build_layout(random_instance(n, 101)).R.shape[0] == rows


def test_rowgen_equals_full():
    inst = random_instance(20, 271)
    a, b = solve_hierarchy(inst, "full"), solve_hierarchy(inst, "rowgen")
    for key in ("lambda", "S", "Omega"):
        assert abs(a[key] - b[key]) < 1e-7


def test_dual_equals_primal():
    inst = random_instance(20, 202)
    lay = build_layout(inst)
    lam = solve_hierarchy(inst, "full", stages=1, lay=lay)["lambda"]
    assert abs(dual_guarantee(lay)[0] - lam) < 1e-8


def test_traversal_matches_resource_rows():
    inst = random_instance(20, 101)
    lay = build_layout(inst)
    z = np.random.default_rng(0).uniform(0, 0.3, lay.R.shape[1])
    B, _ = reconstruct_flows(inst, terminal_withdrawals(inst, lay, z))
    e = lay.kind == "edge"
    assert np.allclose(lay.R[e] @ z, B[lay.row_k[e], lay.row_id[e]])


def test_stage3_counterexample():
    r = solve_hierarchy(stage3_counterexample(), "full")
    assert abs(r["lambda"] - 0.3) < 1e-9 and abs(r["Omega"]) < 1e-9


def test_fixed_share_hierarchy_matches_closed_form():
    inst = random_instance(20, 101)
    lay = build_layout(inst)
    lam_a, _ = fixed_share_lambda(inst, lay)
    lay_fs, Q = fixed_share_layout(inst, lay)
    fs = solve_hierarchy(inst, "full", lay=lay_fs)
    en = solve_hierarchy(inst, "full", lay=lay)
    assert abs(fs["lambda"] - lam_a) < 1e-8
    assert fs["lambda"] <= en["lambda"] + 1e-9
    z = Q @ fs["z3"]
    assert (lay.R @ z - lay.c).max() < 1e-7
