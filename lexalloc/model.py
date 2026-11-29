"""Lossy irrigation tree + many-to-many service graph (manuscript, eqs. (1)-(7)).

Notation follows the manuscript:
    k      period (0..m-1 in code, 1..m in the paper)
    v      tree node, 0 is the source s; edge e_v is the unique edge entering v
    t      terminal (index into ``terminals``)
    f      user
    l      service link (t, f) in A
    z      net volume on a link reaching the user's accounting point
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

INF = np.inf


@dataclass
class Instance:
    m: int                         # number of periods |K|
    parent: np.ndarray             # parent[v], parent[0] = -1 (source)
    eta: np.ndarray                # (m, nV) efficiency of edge entering v, 0 < eta <= 1
    C: np.ndarray                  # (m, nV) gross capacity of edge entering v
    terminals: np.ndarray          # node id of each terminal (nT,)
    Nbar: np.ndarray               # (m, nT) gross terminal capacity, eq. (2)
    Delta: np.ndarray              # (m, nT) available service time, eq. (3)
    d: np.ndarray                  # (m, nF) demand at the user's accounting point
    w: np.ndarray                  # (nF,) seasonal weights w_f > 0
    links: List[Tuple[int, int]]   # (t, f), t = terminal index
    gamma: np.ndarray              # (m, nL) local (post-terminal) efficiency
    zbar: np.ndarray               # (m, nL) NET link capacity, eq. (2)
    q: np.ndarray                  # (m, nL) service discharge q_ktf, eq. (3)
    W: np.ndarray                  # (m,) source limit per period, eq. (5)
    Wseason: Optional[float] = None  # seasonal quota, eq. (5); None = omitted
    name: str = "instance"

    @property
    def nV(self):
        return len(self.parent)

    @property
    def nT(self):
        return len(self.terminals)

    @property
    def nF(self):
        return self.d.shape[1]

    @property
    def nL(self):
        return len(self.links)

    def validate(self):
        assert self.parent[0] == -1
        assert np.all(self.eta[:, 1:] > 0) and np.all(self.eta[:, 1:] <= 1 + 1e-12)
        assert np.all(self.gamma > 0) and np.all(self.gamma <= 1 + 1e-12)
        assert np.all(self.d >= 0)
        assert np.all(self.w > 0)
        for f in range(self.nF):
            if self.d[:, f].max() > 0:
                assert any(ff == f for _, ff in self.links), f"user {f} has no terminal"


# ----------------------------------------------------------------------------
# Tree utilities
# ----------------------------------------------------------------------------
def children_lists(parent):
    ch = [[] for _ in parent]
    for v, p in enumerate(parent):
        if p >= 0:
            ch[p].append(v)
    return ch


def postorder(parent):
    """Non-source nodes ordered from leaves toward the source (proof of Thm 1)."""
    ch = children_lists(parent)
    order, stack = [], [(0, False)]
    while stack:
        v, done = stack.pop()
        if done:
            if v != 0:
                order.append(v)
            continue
        stack.append((v, True))
        for c in ch[v]:
            stack.append((c, False))
    return order


def path_coefficients(inst: Instance, k: int):
    """a_{ket} and beta_{kt} of eq. (6).

    Returns list over terminals of (edges_on_path, coefs) and beta (nT,).
    a_{ket} = prod of 1/eta over edges from e down to (and including) the edge into t.
    """
    out, beta = [], np.zeros(inst.nT)
    for ti, v in enumerate(inst.terminals):
        edges, coefs, coef, u = [], [], 1.0, v
        while u != 0:
            coef /= inst.eta[k, u]
            edges.append(u)
            coefs.append(coef)
            u = inst.parent[u]
        out.append((np.array(edges, int), np.array(coefs)))
        beta[ti] = coef
    return out, beta


# ----------------------------------------------------------------------------
# Decision variables and resource rows R z <= c   (eq. (7))
# ----------------------------------------------------------------------------
@dataclass
class Layout:
    var_k: np.ndarray       # period of each z variable
    var_l: np.ndarray       # link of each z variable
    rec_k: np.ndarray       # active records I = {(k,f): d_kf > 0}
    rec_f: np.ndarray
    P: sp.csr_matrix        # x = P z  (records x vars)
    dvec: np.ndarray        # demands of active records
    R: sp.csr_matrix        # resource matrix (rows x vars), all coefficients >= 0
    c: np.ndarray           # resource bounds
    kind: np.ndarray        # row kind: source/edge/terminal/time/link/season
    row_k: np.ndarray       # period of row (-1 for season)
    row_id: np.ndarray      # node / terminal / link id of row
    J: List[Tuple[int, int]] = field(default_factory=list)  # consecutive record pairs


def build_layout(inst: Instance, drop_infinite=True) -> Layout:
    m = inst.m
    links_t = np.array([t for t, _ in inst.links], int)
    links_f = np.array([f for _, f in inst.links], int)

    # variables: links of positive-demand users with q>0 and zbar>0
    vk, vl = [], []
    for k in range(m):
        for l in range(inst.nL):
            if inst.d[k, links_f[l]] > 0 and inst.q[k, l] > 0 and inst.zbar[k, l] > 0:
                vk.append(k)
                vl.append(l)
    vk, vl = np.array(vk, int), np.array(vl, int)
    nz = len(vk)

    rec = [(k, f) for k in range(m) for f in range(inst.nF) if inst.d[k, f] > 0]
    rec_k = np.array([r[0] for r in rec], int)
    rec_f = np.array([r[1] for r in rec], int)
    rec_index = {r: i for i, r in enumerate(rec)}
    P = sp.csr_matrix(
        (np.ones(nz), ([rec_index[(vk[j], links_f[vl[j]])] for j in range(nz)], np.arange(nz))),
        shape=(len(rec), nz))
    dvec = inst.d[rec_k, rec_f].astype(float)

    rows, cols, vals, c, kind, row_k, row_id = [], [], [], [], [], [], []
    r = 0

    def add_row(entries, rhs, kd, k, rid):
        nonlocal r
        if drop_infinite and not np.isfinite(rhs):
            return
        for j, a in entries:
            rows.append(r); cols.append(j); vals.append(a)
        c.append(rhs); kind.append(kd); row_k.append(k); row_id.append(rid)
        r += 1

    season_entries = []
    for k in range(m):
        idx = np.where(vk == k)[0]
        paths, beta = path_coefficients(inst, k)
        g = inst.gamma[k, vl[idx]]
        t_of = links_t[vl[idx]]
        # source row, eqs. (5)-(6): B^s_k = sum_t beta_kt N_kt
        ent = [(j, beta[t] / gg) for j, t, gg in zip(idx, t_of, g)]
        add_row(ent, inst.W[k], "source", k, 0)
        season_entries += ent
        # edge rows: B_ke = sum_t a_ket N_kt <= C_ke
        edge_ent = {}
        for j, t, gg in zip(idx, t_of, g):
            for e, a in zip(*paths[t]):
                edge_ent.setdefault(e, []).append((j, a / gg))
        for v in range(1, inst.nV):
            if v in edge_ent:
                add_row(edge_ent[v], inst.C[k, v], "edge", k, v)
        # terminal gross rows N_kt <= Nbar_kt, eq. (1)-(2)
        for t in range(inst.nT):
            sel = idx[t_of == t]
            if len(sel):
                add_row([(j, 1.0 / inst.gamma[k, vl[j]]) for j in sel], inst.Nbar[k, t], "terminal", k, t)
        # service-time rows, eq. (3)
        for t in range(inst.nT):
            sel = idx[t_of == t]
            if len(sel):
                add_row([(j, 1.0 / (inst.gamma[k, vl[j]] * inst.q[k, vl[j]])) for j in sel],
                        inst.Delta[k, t], "time", k, t)
        # net link rows, eq. (2)
        for j in idx:
            add_row([(j, 1.0)], inst.zbar[k, vl[j]], "link", k, vl[j])
    if inst.Wseason is not None:
        add_row(season_entries, inst.Wseason, "season", -1, 0)

    R = sp.csr_matrix((vals, (rows, cols)), shape=(r, nz))
    R.sum_duplicates()

    # J: consecutive records with both demands positive (eq. (10))
    J = []
    for f in range(inst.nF):
        for k in range(1, m):
            if (k, f) in rec_index and (k - 1, f) in rec_index:
                J.append((rec_index[(k, f)], rec_index[(k - 1, f)]))

    return Layout(vk, vl, rec_k, rec_f, P, dvec, R, np.array(c, float),
                  np.array(kind), np.array(row_k, int), np.array(row_id, int), J)


# ----------------------------------------------------------------------------
# Physical reconstruction (reverse traversal, eq. (4))
# ----------------------------------------------------------------------------
def terminal_withdrawals(inst: Instance, lay: Layout, z):
    """N_kt = sum_f z_ktf / gamma_ktf, eq. (1)."""
    N = np.zeros((inst.m, inst.nT))
    links_t = np.array([t for t, _ in inst.links], int)
    np.add.at(N, (lay.var_k, links_t[lay.var_l]), z / inst.gamma[lay.var_k, lay.var_l])
    return N


def reconstruct_flows(inst: Instance, N):
    """Solve balance (4) by a leaves-to-source traversal.

    eta_{e_v} B_{e_v} - sum_{children} B = y_v   =>   B_{e_v} = (y_v + sum_children B) / eta_{e_v}
    Returns B (m, nV) and source volume Bs (m,).
    """
    order = postorder(inst.parent)
    ch = children_lists(inst.parent)
    B = np.zeros((inst.m, inst.nV))
    y = np.zeros((inst.m, inst.nV))
    for ti, v in enumerate(inst.terminals):
        y[:, v] += N[:, ti]
    for v in order:
        s = y[:, v] + (B[:, ch[v]].sum(axis=1) if ch[v] else 0.0)
        B[:, v] = s / inst.eta[:, v]
    Bs = B[:, ch[0]].sum(axis=1)
    return B, Bs


def deliveries(inst: Instance, lay: Layout, z):
    x = np.zeros((inst.m, inst.nF))
    x[lay.rec_k, lay.rec_f] = lay.P @ z
    return x


def variation(inst: Instance, x):
    """Omega = sum_{(k,f) in J} |r_kf - r_{k-1,f}| (eq. (10))."""
    tot = 0.0
    for f in range(inst.nF):
        for k in range(1, inst.m):
            if inst.d[k, f] > 0 and inst.d[k - 1, f] > 0:
                tot += abs(x[k, f] / inst.d[k, f] - x[k - 1, f] / inst.d[k - 1, f])
    return tot


def seasonal_satisfaction(inst: Instance, x):
    return float((inst.w * x).sum() / (inst.w * inst.d).sum())


def min_ratio(inst: Instance, x):
    mask = inst.d > 0
    return float((x[mask] / inst.d[mask]).min())
