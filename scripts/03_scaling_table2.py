"""Table 2 - full LP versus resource-row generation (Theorem 4).

Every (users, seed, method) combination runs in a fresh Python process so that the peak
resident set is not shared between methods.  Elapsed time excludes instance generation and
includes constraint assembly, repeated solves and omitted-row checks.

Usage:  python scripts/03_scaling_table2.py            (all sizes and seeds)
        python scripts/03_scaling_table2.py --repeat 3 (repeat each timing 3 times)
"""
import argparse
import json
import statistics
import subprocess
import sys
import time

import numpy as np

from _common import RESULTS, SEEDS, SIZES, environment, peak_rss_mib, write_csv, write_json


def worker(n, seed, method):
    from lexalloc.instances import random_instance
    from lexalloc.model import build_layout
    from lexalloc.solve import max_violation, solve_hierarchy, violations
    inst = random_instance(n, seed)                  # generation: not timed
    t0 = time.perf_counter()
    res = solve_hierarchy(inst, method)              # assembly + solves + row checks
    elapsed = time.perf_counter() - t0
    lay = res["layout"]
    v = violations(inst, lay, res["z"], res["lambda"], res["S"])
    out = dict(n=n, seed=seed, method=method, time=elapsed, peak_mib=peak_rss_mib(),
               rows_kept=res["rows_kept"], rows_total=res["rows_total"], n_vars=res["n_vars"],
               calls=res["calls"], retries=res["retries"], relaxations=res["relaxations"],
               lam=res["lambda"], S=res["S"], Omega=res["Omega"],
               max_violation=max_violation(inst, lay, res["z"], res["lambda"]),
               viol_resource=v["resource"], viol_resource_scaled=v["resource_scaled"],
               viol_demand=v["demand"], viol_floor=v["floor"],
               min_ratio_minus_lambda=v["min_ratio_minus_lambda"], S_deviation=v["S_deviation"])
    log = [dict(e, n=n, seed=seed, method=method) for e in res["events"]]
    out["solver_log"] = log
    print("RESULT " + json.dumps(out))


def run_one(n, seed, method):
    cmd = [sys.executable, __file__, "--worker", str(n), str(seed), method]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")][-1]
    return json.loads(line[7:])


def main(repeat):
    raw = []
    for n in SIZES:
        for s in SEEDS:
            for method in ("full", "rowgen"):
                runs = [run_one(n, s, method) for _ in range(repeat)]
                r = runs[0]
                r["time"] = statistics.median(x["time"] for x in runs)
                r["peak_mib"] = statistics.median(x["peak_mib"] for x in runs)
                raw.append(r)
                print(f"n={n:4d} seed={s} {method:7s} time={r['time']:.4f}s peak={r['peak_mib']:.1f}MiB "
                      f"rows={r['rows_kept']}/{r['rows_total']} calls={r['calls']} retries={r['retries']} "
                      f"relax={r['relaxations']} lambda={r['lam']:.6f}")
    solver_log = [e for r in raw for e in r.pop("solver_log")]
    write_json("solver_log.json", solver_log)
    write_csv("table2_raw.csv", [[r[k] for k in raw[0]] for r in raw], list(raw[0]))

    # objective discrepancy full vs rowgen and violations
    disc, viol = 0.0, 0.0
    dl = dS = dO = 0.0
    for n in SIZES:
        for s in SEEDS:
            a = next(r for r in raw if r["n"] == n and r["seed"] == s and r["method"] == "full")
            b = next(r for r in raw if r["n"] == n and r["seed"] == s and r["method"] == "rowgen")
            dl = max(dl, abs(a["lam"] - b["lam"]))
            dS = max(dS, abs(a["S"] - b["S"]))
            dO = max(dO, abs(a["Omega"] - b["Omega"]))
            viol = max(viol, a["max_violation"], b["max_violation"])
    disc = max(dl, dS, dO)
    worst = {k: max(r[k] for r in raw) for k in ("viol_resource", "viol_resource_scaled",
                                                  "viol_demand", "viol_floor", "S_deviation")}
    worst_where = {k: next((r["n"], r["seed"], r["method"]) for r in raw if r[k] == worst[k])
                   for k in worst}

    table, reduction = [], []
    for n in SIZES:
        kf = statistics.median(r["rows_kept"] for r in raw if r["n"] == n and r["method"] == "full")
        kr = statistics.median(r["rows_kept"] for r in raw if r["n"] == n and r["method"] == "rowgen")
        reduction.append([n, int(kf), int(kr), f"{100 * (kf - kr) / kf:.2f}"])
    write_csv("table2_row_reduction.csv", reduction,
              ["users", "full_physical_rows", "retained_physical_rows_median", "reduction_percent"])
    for n in SIZES:
        for method, label in (("full", "Full LP"), ("rowgen", "Row generation")):
            sel = [r for r in raw if r["n"] == n and r["method"] == method]
            table.append([n, label,
                          f"{statistics.median(r['time'] for r in sel):.4f}",
                          f"{statistics.median(r['peak_mib'] for r in sel):.1f}",
                          int(statistics.median(r['rows_kept'] for r in sel)),
                          int(statistics.median(r['calls'] for r in sel)),
                          sel[0]["n_vars"], sel[0]["rows_total"]])
    write_csv("table2_scaling.csv", table,
              ["users", "method", "time_s_median", "peak_MiB_median", "rows_kept_median",
               "solver_calls_median", "net_variables", "physical_rows_total"])
    retries = [(r["n"], r["seed"], r["method"], r["retries"], r["relaxations"]) for r in raw
               if r["retries"] or r["relaxations"]]
    summary = dict(max_objective_discrepancy=disc, max_disc_lambda=dl, max_disc_S=dS,
                   max_disc_Omega=dO, worst_residuals=worst, worst_residuals_where=worst_where,
                   row_reduction=reduction, max_violation=viol, retries=retries,
                   repeat=repeat, environment=environment(), table=table)
    write_json("table2_summary.json", summary)
    print(f"max |full - rowgen| objective discrepancy = {disc:.2e}")
    print(f"  |d lambda| = {dl:.2e}, |d S| = {dS:.2e}, |d Omega| = {dO:.2e}")
    print(f"max physical/demand/floor violation     = {viol:.2e}")
    for k in worst:
        print(f"  worst {k:22s} = {worst[k]:.2e} at {worst_where[k]}")
    print("row reduction (users, full, retained, %):", reduction)
    print("retries / relaxations:", retries or "none")
    ok = disc < 1e-7 and viol < 1e-7
    print("Table 2:", "ALL OK" if ok else "CHECK TOLERANCES")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=3)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    if a.worker:
        worker(int(a.worker[0]), int(a.worker[1]), a.worker[2])
    else:
        raise SystemExit(0 if main(a.repeat) else 1)
