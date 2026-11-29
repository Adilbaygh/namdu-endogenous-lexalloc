"""Table 1 - analytical benchmark: common satisfaction guarantee.

Expected (derived by hand): 0.4, 1.0, 0.6, 0.7 and, with both the time limit and the
seasonal quota, 0.6 (revision item R12).
"""
from _common import check, write_csv, write_json

from lexalloc.instances import benchmark
from lexalloc.model import build_layout, reconstruct_flows, terminal_withdrawals
from lexalloc.solve import solve_hierarchy, fixed_share_lambda, dual_guarantee

EXPECTED = {"fixed": 0.4, "endogenous": 1.0, "time": 0.6, "season": 0.7, "both": 0.6}
SETTING = {"fixed": (1, "no", "no"), "endogenous": (1, "no", "no"), "time": (1, "yes", "no"),
           "season": (2, "no", "3.5"), "both": (2, "yes", "3.5")}
LABEL = {"fixed": "Equal fixed net shares",
         "endogenous": "Endogenous terminal deliveries",
         "time": "Endogenous deliveries, added time limit",
         "season": "Two periods, seasonal quota, no time limit",
         "both": "Two periods, time limit and seasonal quota"}


def main():
    rows, ok_all, out = [], True, {}
    for case, exp in EXPECTED.items():
        inst = benchmark(case)
        lay = build_layout(inst)
        if case == "fixed":
            lam_lp = fixed_share_lambda(inst, lay)[0]          # closed form (13)
            lam_rg = lam_lp
            dual = float("nan")
        else:
            full = solve_hierarchy(inst, "full", lay=lay)
            rg = solve_hierarchy(inst, "rowgen")
            lam_lp, lam_rg = full["lambda"], rg["lambda"]
            dual = dual_guarantee(lay)[0]                       # Theorem 2
        if case == "fixed":
            src = float("nan")
        else:
            _, Bs = reconstruct_flows(inst, terminal_withdrawals(inst, lay, full["z1"]))
            src = float(Bs.sum())
        err = abs(lam_lp - exp)
        ok = err < 1e-9 and abs(lam_rg - exp) < 1e-9 and (case == "fixed" or abs(dual - exp) < 1e-9)
        ok_all &= check(LABEL[case], ok, f"expected {exp:.4f}, LP {lam_lp:.10f}, rowgen {lam_rg:.10f}, dual {dual:.10f}")
        per, tl, sq = SETTING[case]
        rows.append([LABEL[case], per, tl, sq, f"{exp:.4f}", f"{lam_lp:.10f}", f"{lam_rg:.10f}",
                     f"{dual:.10f}", f"{err:.2e}", f"{src:.4f}"])
        out[case] = dict(expected=exp, lp=lam_lp, rowgen=lam_rg, dual=dual, periods=per,
                         time_limit=tl, seasonal_quota=sq, stage1_source_volume=src)
    write_csv("table1_benchmark.csv", rows,
              ["setting", "periods", "T2_time_limit", "seasonal_quota", "analytical", "full_LP",
               "row_generation", "dual_(11)", "abs_error", "stage1_source_volume"])
    write_json("table1_benchmark.json", out)
    print("Table 1:", "ALL OK" if ok_all else "MISMATCH")
    return ok_all


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
