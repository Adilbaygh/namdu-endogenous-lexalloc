"""Three-stage hierarchy (eqs. (8)-(10)): full LP and resource-row generation (Theorem 4).

All LPs are solved with SciPy's HiGHS interface (``scipy.optimize.linprog``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .model import (Instance, Layout, build_layout, deliveries, reconstruct_flows,
                    terminal_withdrawals, variation, seasonal_satisfaction, min_ratio)

FEAS_TOL = 1e-9          # HiGHS primal/dual feasibility tolerance (manuscript: one billionth)
ROW_TOL = 1e-9           # capacity-scaled threshold for inserting an omitted row
INITIAL_KINDS = ("link", "terminal", "time")   # retained from the start (demand rows always)
POOL_KINDS = ("source", "edge", "season")      # omitted pool


@dataclass
class SolveLog:
    calls: int = 0
    retries: int = 0
    relaxations: int = 0
    added_rows: int = 0
    iterations: list = field(default_factory=list)
    events: list = field(default_factory=list)   # one entry per solver call (R11)


def _linprog(cost, A_ub, b_ub, A_eq=None, b_eq=None, bounds=None, log: SolveLog = None,
             tag=None):
    opts = dict(primal_feasibility_tolerance=FEAS_TOL, dual_feasibility_tolerance=FEAS_TOL,
                presolve=True)
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                  method="highs", options=opts)
    log.calls += 1
    log.events.append(dict(tag=tag, presolve=True, status=int(res.status), message=res.message))
    if res.status != 0:                       # retry without presolve, record it
        opts["presolve"] = False
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                      method="highs", options=opts)
        log.calls += 1
        log.retries += 1
        log.events.append(dict(tag=tag, presolve=False, status=int(res.status), message=res.message))
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    return res


def _stage_lp(lay: Layout, rows, stage, lam=None, S=None, w_rec=None):
    """Assemble stage `stage` LP restricted to resource rows `rows` (boolean mask)."""
    R = lay.R[rows]
    c = lay.c[rows]
    P, d = lay.P, lay.dvec
    nz, nr = P.shape[1], P.shape[0]
    if stage == 1:                                       # eq. (8): vars [z, lambda]
        A = sp.vstack([sp.hstack([R, sp.csr_matrix((R.shape[0], 1))]),
                       sp.hstack([P, sp.csr_matrix((nr, 1))]),
                       sp.hstack([-P, sp.csr_matrix(d.reshape(-1, 1))])]).tocsr()
        b = np.concatenate([c, d, np.zeros(nr)])
        cost = np.zeros(nz + 1); cost[-1] = -1.0
        bounds = [(0, None)] * nz + [(0, 1)]
        return cost, A, b, None, None, bounds
    Dw = float(w_rec @ d)
    if stage == 2:                                       # eq. (9): vars [z]
        A = sp.vstack([R, P, -P]).tocsr()
        b = np.concatenate([c, d, -lam * d])
        cost = -(P.T @ w_rec) / Dw
        return np.asarray(cost).ravel(), A, b, None, None, [(0, None)] * nz
    # stage 3, eq. (10): vars [z, u_j]
    nJ = len(lay.J)
    Dinv = sp.diags(1.0 / d)
    Rr = (Dinv @ P).tocsr()                              # r = x / d
    rows_j = [j for j, _ in lay.J]
    rows_p = [p for _, p in lay.J]
    Diff = (Rr[rows_j] - Rr[rows_p]) if nJ else sp.csr_matrix((0, nz))
    I = sp.identity(nJ, format="csr")
    Z = lambda a, b_: sp.csr_matrix((a, b_))
    A = sp.vstack([sp.hstack([R, Z(R.shape[0], nJ)]),
                   sp.hstack([P, Z(nr, nJ)]),
                   sp.hstack([-P, Z(nr, nJ)]),
                   sp.hstack([Diff, -I]),
                   sp.hstack([-Diff, -I])]).tocsr()
    b = np.concatenate([c, d, -lam * d, np.zeros(2 * nJ)])
    A_eq = sp.hstack([sp.csr_matrix((P.T @ w_rec).reshape(1, -1)), Z(1, nJ)]).tocsr()
    b_eq = np.array([S * Dw])
    cost = np.concatenate([np.zeros(nz), np.ones(nJ)])
    return cost, A, b, A_eq, b_eq, [(0, None)] * (nz + nJ)


def _omitted_violations(inst, lay, z, rows):
    """Reverse-traversal check of the omitted pool (source, reach, seasonal rows)."""
    N = terminal_withdrawals(inst, lay, z)
    B, Bs = reconstruct_flows(inst, N)
    load = np.empty(len(lay.c))
    for i, (kd, k, rid) in enumerate(zip(lay.kind, lay.row_k, lay.row_id)):
        if kd == "edge":
            load[i] = B[k, rid]
        elif kd == "source":
            load[i] = Bs[k]
        elif kd == "season":
            load[i] = Bs.sum()
        else:
            load[i] = np.nan
    pool = np.isin(lay.kind, POOL_KINDS) & ~rows
    viol = pool & (load - lay.c > ROW_TOL * np.maximum(1.0, np.abs(lay.c)))
    return viol


def solve_hierarchy(inst: Instance, method="full", stages=3, lay: Layout = None):
    """Run the three-stage hierarchy.  method in {"full", "rowgen"}."""
    t0 = time.perf_counter()
    if lay is None:
        lay = build_layout(inst)
    log = SolveLog()
    w_rec = inst.w[lay.rec_f].astype(float)
    if method == "full":
        rows = np.ones(len(lay.c), bool)
    else:
        rows = np.isin(lay.kind, INITIAL_KINDS)
    nz = lay.P.shape[1]
    out = {}
    lam = S = None
    for stage in range(1, stages + 1):
        while True:
            cost, A, b, Aeq, beq, bnd = _stage_lp(lay, rows, stage, lam, S, w_rec)
            tag = dict(stage=stage, rows=int(rows.sum()), relaxed=False)
            try:
                res = _linprog(cost, A, b, Aeq, beq, bnd, log, tag)
            except RuntimeError:
                if stage == 1:
                    raise
                # floating-point safeguard: relax preserved optima by the feasibility tolerance
                # (absolute: lambda* - 1e-9 in the floor rows, S* - 1e-9 in the equality row)
                log.relaxations += 1
                cost, A, b, Aeq, beq, bnd = _stage_lp(
                    lay, rows, stage, lam - FEAS_TOL, None if S is None else S - FEAS_TOL, w_rec)
                res = _linprog(cost, A, b, Aeq, beq, bnd, log, dict(tag, relaxed=True))
            z = res.x[:nz]
            if method == "full":
                break
            viol = _omitted_violations(inst, lay, z, rows)
            log.iterations.append((stage, int(viol.sum())))
            if not viol.any():
                break
            rows = rows | viol
            log.added_rows += int(viol.sum())
        if stage == 1:
            lam = float(res.x[-1]); out["lambda"] = lam; out["z1"] = z.copy()
        elif stage == 2:
            S = float(-res.fun); out["S"] = S; out["z2"] = z.copy()
        else:
            out["Omega"] = float(res.fun); out["z3"] = z.copy()
    out["z"] = z
    out["time"] = time.perf_counter() - t0
    out["calls"] = log.calls
    out["retries"] = log.retries
    out["relaxations"] = log.relaxations
    out["events"] = log.events
    out["rows_kept"] = int(rows.sum())          # physical resource rows only
    out["rows_total"] = len(lay.c)
    out["n_vars"] = nz
    out["log"] = log
    out["layout"] = lay
    return out


def max_violation(inst: Instance, lay: Layout, z, lam=None):
    """Largest physical, demand or floor violation (absolute)."""
    full = lay.R @ z - lay.c
    dem = lay.P @ z - lay.dvec
    v = max(0.0, full.max(initial=0.0), dem.max(initial=0.0), (-z).max(initial=0.0))
    if lam is not None:
        v = max(v, (lam * lay.dvec - lay.P @ z).max(initial=0.0))
    # independent physical check by traversal
    N = terminal_withdrawals(inst, lay, z)
    B, Bs = reconstruct_flows(inst, N)
    v = max(v, (B[:, 1:] - inst.C[:, 1:]).max(), (Bs - inst.W).max())
    if inst.Wseason is not None:
        v = max(v, Bs.sum() - inst.Wseason)
    return float(v)


def violations(inst: Instance, lay: Layout, z, lam=None, S=None):
    """Separate residuals (R11): resource, demand, floor, seasonal-satisfaction deviation."""
    res_rows = lay.R @ z - lay.c
    scaled = res_rows / np.maximum(1.0, np.abs(lay.c))
    out = dict(resource=float(max(0.0, res_rows.max(initial=0.0))),
               resource_scaled=float(max(0.0, scaled.max(initial=0.0))),
               demand=float(max(0.0, (lay.P @ z - lay.dvec).max(initial=0.0))),
               negativity=float(max(0.0, (-z).max(initial=0.0))))
    if lam is not None:
        r = (lay.P @ z) / lay.dvec
        out["floor"] = float(max(0.0, lam - r.min()))
        out["min_ratio_minus_lambda"] = float(r.min() - lam)
    if S is not None:
        w = inst.w[lay.rec_f]
        out["S_deviation"] = float(abs((w @ (lay.P @ z)) / (w @ lay.dvec) - S))
    return out


def plan_summary(inst: Instance, lay: Layout, z):
    x = deliveries(inst, lay, z)
    N = terminal_withdrawals(inst, lay, z)
    _, Bs = reconstruct_flows(inst, N)
    return dict(min_ratio=min_ratio(inst, x), net=float(x.sum()), source=float(Bs.sum()),
                variation=variation(inst, x), S=seasonal_satisfaction(inst, x))


# ----------------------------------------------------------------------------
# Fixed shares (Theorem 3) and other comparison plans
# ----------------------------------------------------------------------------
def fixed_share_lambda(inst: Instance, lay: Layout, alpha=None):
    """Closed form (13): lambda_alpha = min{1, min_{L_j>0} c_j / L_j}, L = R Q_alpha d.

    alpha: array (m, nL) of net shares summing to one per user; default equal shares.
    Returns lambda_alpha and the link vector z_alpha = Q_alpha d (full demand).
    """
    links_f = np.array([f for _, f in inst.links], int)
    if alpha is None:
        alpha = equal_shares(inst)
    z_full = alpha[lay.var_k, lay.var_l] * inst.d[lay.var_k, links_f[lay.var_l]]
    L = lay.R @ z_full
    pos = L > 0
    lam = min(1.0, float((lay.c[pos] / L[pos]).min())) if pos.any() else 1.0
    return lam, z_full


def equal_shares(inst: Instance):
    links_f = np.array([f for _, f in inst.links], int)
    cnt = np.zeros((inst.m, inst.nF))
    for k in range(inst.m):
        for l, f in enumerate(links_f):
            if inst.q[k, l] > 0 and inst.zbar[k, l] > 0:
                cnt[k, f] += 1
    alpha = np.zeros((inst.m, inst.nL))
    for k in range(inst.m):
        for l, f in enumerate(links_f):
            if inst.q[k, l] > 0 and inst.zbar[k, l] > 0:
                alpha[k, l] = 1.0 / cnt[k, f]
    return alpha


def fixed_share_layout(inst: Instance, lay: Layout, alpha=None):
    """Restricted model z = Q_alpha x (Theorem 3): decision variables are the record deliveries x.

    R_alpha = R Q_alpha keeps every physical row (local efficiencies, service time, seasonal
    quota); P = I.  Returns (layout_alpha, Q) so that link volumes are z = Q x.
    """
    import copy
    links_f = np.array([f for _, f in inst.links], int)
    if alpha is None:
        alpha = equal_shares(inst)
    rec_index = {(k, f): i for i, (k, f) in enumerate(zip(lay.rec_k, lay.rec_f))}
    rows = [rec_index[(k, links_f[l])] for k, l in zip(lay.var_k, lay.var_l)]
    Q = sp.csr_matrix((alpha[lay.var_k, lay.var_l], (np.arange(len(rows)), rows)),
                      shape=(len(rows), len(lay.dvec)))
    la = copy.copy(lay)
    la.R = (lay.R @ Q).tocsr()
    la.P = sp.identity(len(lay.dvec), format="csr")
    return la, Q


def max_net_volume(inst: Instance, lay: Layout):
    """Maximise total net delivery over Z (no floor)."""
    log = SolveLog()
    nz = lay.P.shape[1]
    A = sp.vstack([lay.R, lay.P]).tocsr()
    b = np.concatenate([lay.c, lay.dvec])
    cost = -np.asarray(lay.P.sum(axis=0)).ravel()
    res = _linprog(cost, A, b, bounds=[(0, None)] * nz, log=log)
    return res.x


def dual_guarantee(lay: Layout):
    """Dual LP (11): min c^T p + theta  s.t. R^T p >= P^T v, d^T v + theta >= 1, p,v,theta >= 0."""
    log = SolveLog()
    nr, nrec = lay.R.shape[0], lay.P.shape[0]
    A1 = sp.hstack([-lay.R.T, lay.P.T, sp.csr_matrix((lay.R.shape[1], 1))])
    A2 = sp.hstack([sp.csr_matrix((1, nr)), sp.csr_matrix(-lay.dvec.reshape(1, -1)),
                    sp.csr_matrix([[-1.0]])])
    A = sp.vstack([A1, A2]).tocsr()
    b = np.concatenate([np.zeros(lay.R.shape[1]), [-1.0]])
    cost = np.concatenate([lay.c, np.zeros(nrec), [1.0]])
    res = _linprog(cost, A, b, bounds=[(0, None)] * (nr + nrec + 1), log=log)
    p = res.x[:nr]
    return float(res.fun), p
