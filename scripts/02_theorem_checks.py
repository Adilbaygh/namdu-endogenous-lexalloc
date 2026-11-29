"""Numerical checks of Theorems 1-3, the monotonicity statements, the assignment-multiplicity
example (14) and the stage-3 counterexample (Section 'Computational verification')."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from _common import SEEDS, check, write_json

from lexalloc.instances import (multiplicity_instance, random_instance,
                                stage3_counterexample)
from lexalloc.model import (build_layout, deliveries, reconstruct_flows, terminal_withdrawals,
                            variation, seasonal_satisfaction, min_ratio)
from lexalloc.solve import (dual_guarantee, fixed_share_lambda, max_violation, plan_summary,
                            solve_hierarchy)

TOL = 1e-7
results = {}
ok_all = True


def balance_matrix_solve(inst, N, k):
    """Solve (4) as a linear system M B = y (independent of the traversal)."""
    nV = inst.nV
    rows, cols, vals = [], [], []
    for v in range(1, nV):
        rows.append(v - 1); cols.append(v - 1); vals.append(inst.eta[k, v])
        for c in range(1, nV):
            if inst.parent[c] == v:
                rows.append(v - 1); cols.append(c - 1); vals.append(-1.0)
    M = sp.csr_matrix((vals, (rows, cols)), shape=(nV - 1, nV - 1))
    y = np.zeros(nV - 1)
    for ti, v in enumerate(inst.terminals):
        y[v - 1] += N[k, ti]
    return spsolve(M.tocsc(), y)


# ---------------- Theorem 1 -------------------------------------------------------
err_t1, err_scale = 0.0, 0.0
for n in (20, 80):
    for s in SEEDS:
        inst = random_instance(n, s)
        lay = build_layout(inst)
        res = solve_hierarchy(inst, "full", stages=1, lay=lay)
        z = res["z1"]
        N = terminal_withdrawals(inst, lay, z)
        B, Bs = reconstruct_flows(inst, N)
        # (a) traversal == linear-system solution of (4)
        for k in range(inst.m):
            err_t1 = max(err_t1, np.abs(balance_matrix_solve(inst, N, k) - B[k, 1:]).max())
        # (b) traversal == path-coefficient representation (6) used in R
        edge = lay.kind == "edge"
        load = lay.R[edge] @ z
        ref = B[lay.row_k[edge], lay.row_id[edge]]
        err_t1 = max(err_t1, np.abs(load - ref).max())
        # (c) minimum delivery vector x = lambda* d is attained by link scaling
        x = lay.P @ z
        scale = np.where(x > 0, res["lambda"] * lay.dvec / np.maximum(x, 1e-300), 0.0)
        rec_of_var = lay.P.tocsc().indices        # each var belongs to exactly one record
        z_sc = z * scale[rec_of_var]
        err_scale = max(err_scale, max_violation(inst, lay, z_sc, res["lambda"]),
                        np.abs(lay.P @ z_sc - res["lambda"] * lay.dvec).max())
ok_all &= check("Theorem 1: unique tree flows, traversal = (4) = (6)", err_t1 < TOL, f"max err {err_t1:.2e}")
ok_all &= check("Theorem 1 remark: x = lambda* d attainable by scaling", err_scale < TOL, f"max err {err_scale:.2e}")
results["theorem1"] = dict(max_flow_error=err_t1, scaling_error=err_scale)

# ---------------- Theorem 2 (dual certificate) ---------------------------------------
gap = 0.0
rows = []
for n in (20, 80):
    for s in SEEDS:
        inst = random_instance(n, s)
        lay = build_layout(inst)
        lam = solve_hierarchy(inst, "full", stages=1, lay=lay)["lambda"]
        dval, p = dual_guarantee(lay)
        gap = max(gap, abs(lam - dval))
        kinds = sorted(set(lay.kind[p > 1e-9]))
        rows.append(dict(n=n, seed=s, primal=lam, dual=dval, active_resource_kinds=kinds))
ok_all &= check("Theorem 2: primal (8) = dual (11)", gap < TOL, f"max gap {gap:.2e}")
results["theorem2"] = dict(max_gap=gap, instances=rows)

# ---------------- Monotonicity / concavity ------------------------------------------
inst0 = random_instance(20, SEEDS[0])
lay0 = build_layout(inst0)
svals = np.linspace(0.5, 1.5, 11)
lams = []
for sc in svals:
    lay = build_layout(inst0)
    lay.c = lay.c * sc
    lams.append(solve_hierarchy(inst0, "full", stages=1, lay=lay)["lambda"])
lams = np.array(lams)
mono = np.all(np.diff(lams) >= -TOL)
conc = np.all(np.diff(lams, 2) <= TOL)
ok_all &= check("Capacity scaling: lambda nondecreasing", mono, np.array2string(lams, precision=4))
ok_all &= check("Capacity scaling: lambda concave", conc)

inst_e = random_instance(20, SEEDS[0])
base = solve_hierarchy(inst_e, "full", stages=1)["lambda"]
inst_e.eta[:, 1:] = inst_e.eta[:, 1:] + 0.5 * (1 - inst_e.eta[:, 1:])
inst_e.gamma = inst_e.gamma + 0.5 * (1 - inst_e.gamma)
better = solve_hierarchy(inst_e, "full", stages=1)["lambda"]
ok_all &= check("Higher efficiencies: lambda does not decrease", better >= base - TOL, f"{base:.6f} -> {better:.6f}")

inst_l = random_instance(20, SEEDS[0])
base_l = solve_hierarchy(inst_l, "full", stages=1)["lambda"]
used = {(t, f) for t, f in inst_l.links}
new_t = next(t for t in range(inst_l.nT) if (t, 0) not in used)
inst_l.links = inst_l.links + [(new_t, 0)]
for name in ("gamma", "q", "zbar"):
    arr = getattr(inst_l, name)
    setattr(inst_l, name, np.hstack([arr, arr[:, :1]]))
added = solve_hierarchy(inst_l, "full", stages=1)["lambda"]
ok_all &= check("Added service link: lambda does not decrease", added >= base_l - TOL, f"{base_l:.6f} -> {added:.6f}")
results["monotonicity"] = dict(scales=svals.tolist(), lambdas=lams.tolist(), eff=(base, better), link=(base_l, added))

# ---------------- Theorem 3 (fixed shares) -------------------------------------------
rng = np.random.default_rng(7)
worst, recov = 0.0, 0.0
for n in (20, 80):
    for s in SEEDS:
        inst = random_instance(n, s)
        lay = build_layout(inst)
        res = solve_hierarchy(inst, "full", stages=1, lay=lay)
        lam = res["lambda"]
        links_f = np.array([f for _, f in inst.links])
        for _ in range(10):
            alpha = rng.uniform(0, 1, (inst.m, inst.nL))
            tot = np.zeros((inst.m, inst.nF))
            for l, f in enumerate(links_f):
                tot[:, f] += alpha[:, l]
            alpha = alpha / tot[:, links_f]
            la, _ = fixed_share_lambda(inst, lay, alpha)
            worst = max(worst, la - lam)
        # shares recovered from the endogenous optimum attain lambda*
        z = res["z1"]
        x = deliveries(inst, lay, z)
        alpha = np.zeros((inst.m, inst.nL))
        alpha[lay.var_k, lay.var_l] = z / x[lay.var_k, links_f[lay.var_l]]
        la_star, _ = fixed_share_lambda(inst, lay, alpha)
        recov = max(recov, abs(la_star - lam))
ok_all &= check("Theorem 3: lambda_alpha <= lambda* (60 random share vectors)", worst <= TOL, f"max(lambda_alpha - lambda*) {worst:.2e}")
ok_all &= check("Theorem 3: optimal shares recover lambda*", recov < 1e-6, f"max diff {recov:.2e}")
results["theorem3"] = dict(max_excess=worst, recovery_gap=recov)

# ---------------- Assignment multiplicity (14) ---------------------------------------
inst = multiplicity_instance()
lay = build_layout(inst)
summ = []
for a in (0.0, 0.25, 0.5, 0.75, 1.0):
    z = np.array([a, 1 - a, 1 - a, a])                 # var order = link order here
    N = terminal_withdrawals(inst, lay, z)
    sm = plan_summary(inst, lay, z)
    time_use = (lay.R[lay.kind == "time"] @ z).tolist()
    summ.append(dict(a=a, N=N.ravel().tolist(), time=time_use, **sm))
spread = max(np.ptp([s_["source"] for s_ in summ]), np.ptp([s_["S"] for s_ in summ]),
             np.ptp([s_["min_ratio"] for s_ in summ]), np.ptp([np.sum(s_["time"]) for s_ in summ]))
ok_all &= check("Eq. (14): identical criteria, source and time use for all a", spread < 1e-12, f"spread {spread:.1e}")
results["multiplicity"] = summ

# ---------------- Stage-3 counterexample ---------------------------------------------
inst = stage3_counterexample()
lay = build_layout(inst)
res = solve_hierarchy(inst, "full", lay=lay)
alt = np.array([1.0, 0.4, 0.3, 0.4, 1.0, 0.3])         # (k, link) order
const = np.array([0.7, 0.7, 0.3, 0.7, 0.7, 0.3])
sa, sc_ = plan_summary(inst, lay, alt), plan_summary(inst, lay, const)
ok = (abs(res["lambda"] - 0.3) < TOL and abs(sa["S"] - res["S"]) < TOL and abs(sc_["S"] - res["S"]) < TOL
      and abs(sa["variation"] - 1.2) < TOL and abs(res["Omega"]) < TOL
      and max_violation(inst, lay, alt, 0.3) < TOL and max_violation(inst, lay, const, 0.3) < TOL)
ok_all &= check("Stage-3 counterexample: alternating plan Omega=1.2, hierarchy Omega*=0", ok,
                f"lambda*={res['lambda']:.4f}, S*={res['S']:.4f}, Omega*={res['Omega']:.2e}")
results["stage3_counterexample"] = dict(lambda_=res["lambda"], S=res["S"], Omega=res["Omega"],
                                        alternating=sa, constant=sc_)

results["all_ok"] = bool(ok_all)
write_json("theorem_checks.json", results)
print("Theorem checks:", "ALL OK" if ok_all else "SOME FAILED")
raise SystemExit(0 if ok_all else 1)
