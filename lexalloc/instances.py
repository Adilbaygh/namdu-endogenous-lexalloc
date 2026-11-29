"""Instances used in the manuscript: analytical benchmark (Table 1), random binary trees
(Tables 2-3), the stage-3 counterexample and the assignment-multiplicity family (14)."""
from __future__ import annotations

import numpy as np

from .model import INF, Instance, build_layout


def _star(m, n_term, eta_edges):
    """Source with n_term terminals directly below it."""
    parent = np.array([-1] + [0] * n_term)
    eta = np.ones((m, n_term + 1))
    eta[:, 1:] = eta_edges
    return parent, eta, np.arange(1, n_term + 1)


def benchmark(case: str) -> Instance:
    """Two-terminal, two-user analytical benchmark (Table 1).

    case: 'fixed' / 'endogenous'  -> base resources
          'time'                   -> + terminal 2 service discharge 0.8, one time unit
          'season'                 -> two identical periods, seasonal quota 3.5 (no time limit)
          'both'                   -> two periods, time limit AND seasonal quota (R12)
    """
    m = 2 if case in ("season", "both") else 1
    parent, eta, term = _star(m, 2, 0.8)
    links = [(0, 0), (0, 1), (1, 0), (1, 1)]          # all four service links
    gamma = np.tile([0.8, 0.8, 1.0, 1.0], (m, 1))      # local efficiency per terminal
    q = np.ones((m, 4))
    Delta = np.full((m, 2), INF)
    if case in ("time", "both"):
        q[:, 2:] = 0.8
        Delta[:, 1] = 1.0
    return Instance(
        m=m, parent=parent, eta=eta, C=np.full((m, 3), INF), terminals=term,
        Nbar=np.tile([0.5, 1.6], (m, 1)), Delta=Delta,
        d=np.ones((m, 2)), w=np.ones(2), links=links, gamma=gamma,
        zbar=np.full((m, 4), INF), q=q, W=np.full(m, 2.625),
        Wseason=3.5 if case in ("season", "both") else None, name=f"benchmark-{case}")


def stage3_counterexample() -> Instance:
    """Two periods, three unit demands, gross source limit 2, local efficiencies (1,1,0.5),
    third-user net cap 0.3. Shows that stage 3 is not redundant in general."""
    m = 2
    parent, eta, term = _star(m, 3, 1.0)
    links = [(0, 0), (1, 1), (2, 2)]
    zbar = np.tile([INF, INF, 0.3], (m, 1))
    return Instance(
        m=m, parent=parent, eta=eta, C=np.full((m, 4), INF), terminals=term,
        Nbar=np.full((m, 3), INF), Delta=np.full((m, 3), INF), d=np.ones((m, 3)),
        w=np.ones(3), links=links, gamma=np.tile([1.0, 1.0, 0.5], (m, 1)), zbar=zbar,
        q=np.ones((m, 3)), W=np.full(m, 2.0), name="stage3-counterexample")


def multiplicity_instance(g1=0.9, g2=0.8) -> Instance:
    """Two terminals x two users, equal local efficiency on each terminal's links (eq. (14))."""
    m = 1
    parent, eta, term = _star(m, 2, 0.95)
    links = [(0, 0), (0, 1), (1, 0), (1, 1)]
    return Instance(
        m=m, parent=parent, eta=eta, C=np.full((m, 3), INF), terminals=term,
        Nbar=np.full((m, 2), INF), Delta=np.full((m, 2), INF), d=np.ones((m, 2)),
        w=np.ones(2), links=links, gamma=np.array([[g1, g1, g2, g2]]),
        zbar=np.full((m, 4), INF), q=np.array([[1.0, 1.0, 0.7, 0.7]]),
        W=np.full(m, INF), name="multiplicity")


def random_instance(n_users: int, seed: int, m: int = 3, season_frac: float = 0.78) -> Instance:
    """Binary-tree generator of Section 'Computational verification'.

    * full binary tree, source = root, terminals = leaves, |T| = n_users / 2
    * every user has two distinct randomly selected authorised terminals
      (the first terminals cover all terminals, so no terminal is idle)
    * d ~ U[0.5, 2], eta ~ U[0.9, 1], gamma ~ U[0.7, 1], q ~ U[0.5, 1.5]
    * limits = random multiples of equal-share reference loads
      (U[0.6, 1.3] for source/edge/terminal/time rows, U[0.8, 1.6] for net link rows)
    * seasonal quota = season_frac x reference seasonal gross consumption
    """
    rng = np.random.default_rng(seed)
    nT = n_users // 2
    nV = 2 * nT - 1                                 # heap: node i -> children 2i+1, 2i+2
    parent = np.array([-1] + [(v - 1) // 2 for v in range(1, nV)])
    terminals = np.arange(nT - 1, nV)               # leaves
    eta = rng.uniform(0.9, 1.0, (m, nV)); eta[:, 0] = 1.0
    # every terminal serves at least one user: first terminals form a covering permutation
    first = rng.permutation(np.resize(np.arange(nT), n_users))
    links = []
    for f in range(n_users):
        a = int(first[f])
        b = int(rng.choice([t for t in range(nT) if t != a]))
        links += [(a, f), (b, f)]
    nL = len(links)
    d = rng.uniform(0.5, 2.0, (m, n_users))
    gamma = rng.uniform(0.7, 1.0, (m, nL))
    q = rng.uniform(0.5, 1.5, (m, nL))
    inst = Instance(
        m=m, parent=parent, eta=eta, C=np.ones((m, nV)), terminals=terminals,
        Nbar=np.ones((m, nT)), Delta=np.ones((m, nT)), d=d, w=np.ones(n_users),
        links=links, gamma=gamma, zbar=np.ones((m, nL)), q=q, W=np.ones(m),
        Wseason=1.0, name=f"random-n{n_users}-s{seed}")

    # reference loads under equal net shares at full demand
    lay = build_layout(inst)
    links_f = np.array([f for _, f in links])
    z_ref = 0.5 * d[lay.var_k, links_f[lay.var_l]]
    L = lay.R @ z_ref
    for i, (kd, k, rid) in enumerate(zip(lay.kind, lay.row_k, lay.row_id)):
        ref = L[i] if L[i] > 0 else 1.0
        mult = rng.uniform(0.8, 1.6) if kd == "link" else rng.uniform(0.6, 1.3)
        if kd == "source":
            inst.W[k] = mult * ref
        elif kd == "edge":
            inst.C[k, rid] = mult * ref
        elif kd == "terminal":
            inst.Nbar[k, rid] = mult * ref
        elif kd == "time":
            inst.Delta[k, rid] = mult * ref
        elif kd == "link":
            inst.zbar[k, rid] = mult * ref
        elif kd == "season":
            inst.Wseason = season_frac * ref
    inst.validate()
    return inst
