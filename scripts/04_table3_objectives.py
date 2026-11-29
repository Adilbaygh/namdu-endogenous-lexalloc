"""Table 3 - allocation objectives compared (80 users, seed 271), revision item R15.

Both the fixed-share model (z = Q_alpha x, equal net shares) and the endogenous model are solved
with the SAME three-stage hierarchy, on the same instance, data, weights and tolerances.

Plans:
  Fixed-share floor        uniform plan x = lambda_alpha d (closed form (13))
  Fixed-share stages 1-2   restricted model, stages 1-2
  Fixed-share stages 1-3   restricted model, full hierarchy
  Maximum net volume       endogenous, max sum x without floor
  Endogenous stage 1       solver-selected stage-1 representative (HiGHS)
  Endogenous stages 1-2
  Endogenous stages 1-3
"""
import numpy as np

from _common import write_csv, write_json

from lexalloc.instances import random_instance
from lexalloc.model import build_layout, deliveries
from lexalloc.solve import (equal_shares, fixed_share_lambda, fixed_share_layout, max_net_volume,
                            max_violation, plan_summary, solve_hierarchy)

N_USERS, SEED = 80, 271


def main():
    inst = random_instance(N_USERS, SEED)
    lay = build_layout(inst)
    alpha = equal_shares(inst)
    lam_a, z_full = fixed_share_lambda(inst, lay, alpha)

    lay_fs, Q = fixed_share_layout(inst, lay, alpha)
    fs = solve_hierarchy(inst, "full", lay=lay_fs)          # variables are x; z = Q x
    en = solve_hierarchy(inst, "full", lay=lay)

    plans = {
        "Fixed-share floor": lam_a * z_full,
        "Fixed-share stages 1-2": Q @ fs["z2"],
        "Fixed-share stages 1-3": Q @ fs["z3"],
        "Maximum net volume": max_net_volume(inst, lay),
        "Endogenous stage 1": en["z1"],
        "Endogenous stages 1-2": en["z2"],
        "Endogenous stages 1-3": en["z3"],
    }
    rows, out, ratios = [], {}, {}
    for name, z in plans.items():
        sm = plan_summary(inst, lay, z)
        sm["max_violation"] = max_violation(inst, lay, z)
        out[name] = sm
        x = deliveries(inst, lay, z)
        ratios[name] = (x[inst.d > 0] / inst.d[inst.d > 0]).tolist()
        rows.append([name, f"{sm['min_ratio']:.4f}", f"{sm['S']:.4f}", f"{sm['variation']:.3f}",
                     f"{sm['net']:.3f}", f"{sm['source']:.3f}"])
        print(f"{name:24s} min={sm['min_ratio']:.4f} S={sm['S']:.4f} Omega={sm['variation']:.3f} "
              f"net={sm['net']:.3f} source={sm['source']:.3f} viol={sm['max_violation']:.1e}")
    write_csv("table3_objectives.csv", rows,
              ["plan", "minimum_ratio", "seasonal_satisfaction", "variation", "net_volume",
               "source_volume"])
    checks = dict(
        closed_form_equals_restricted_stage1=abs(lam_a - fs["lambda"]),
        lambda_gain_pp=100 * (en["lambda"] - fs["lambda"]),
        stage3_reduction_endogenous=out["Endogenous stages 1-2"]["variation"]
        - out["Endogenous stages 1-3"]["variation"],
        stage3_reduction_fixed=out["Fixed-share stages 1-2"]["variation"]
        - out["Fixed-share stages 1-3"]["variation"],
    )
    print(f"|lambda_alpha (13) - restricted LP stage 1| = {checks['closed_form_equals_restricted_stage1']:.2e}")
    print(f"lambda gain endogenous - fixed-share = {checks['lambda_gain_pp']:.2f} percentage points")
    print(f"stage-3 reduction: endogenous {checks['stage3_reduction_endogenous']:.4f}, "
          f"fixed-share {checks['stage3_reduction_fixed']:.4f}")
    write_json("table3_objectives.json", dict(
        plans=out, ratios=ratios, checks=checks, weights="w_f = 1 for all users",
        stage1_representative="solver-selected (HiGHS), not canonical",
        lambda_alpha=lam_a, fixed=dict(lam=fs["lambda"], S=fs["S"], Omega=fs["Omega"]),
        lambda_star=en["lambda"], S_star=en["S"], Omega_star=en["Omega"],
        stage3_reduction=checks["stage3_reduction_endogenous"]))
    return True


if __name__ == "__main__":
    main()
