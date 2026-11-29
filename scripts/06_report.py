"""Collect all results into results/REPORT.md (this is the file to send back)."""
import csv
import datetime
import json

from _common import RESULTS, environment


def md_table(path):
    rows = list(csv.reader(open(path, encoding="utf-8")))
    head, body = rows[0], rows[1:]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def main():
    env = environment()
    th = json.loads((RESULTS / "theorem_checks.json").read_text(encoding="utf-8"))
    t2 = json.loads((RESULTS / "table2_summary.json").read_text(encoding="utf-8"))
    t3 = json.loads((RESULTS / "table3_objectives.json").read_text(encoding="utf-8"))
    lines = [
        "# NamDU-01 reproduction report",
        f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}",
        "",
        "## Environment",
        ", ".join(f"{k}: {v}" for k, v in env.items()),
        "",
        "## Table 1 - analytical benchmark",
        md_table(RESULTS / "table1_benchmark.csv"),
        "",
        "## Theorem checks",
        f"- all checks passed: **{th['all_ok']}**",
        f"- Theorem 1 max flow error: {th['theorem1']['max_flow_error']:.2e}; scaling error {th['theorem1']['scaling_error']:.2e}",
        f"- Theorem 2 max primal-dual gap: {th['theorem2']['max_gap']:.2e}",
        f"- Theorem 3 max(lambda_alpha - lambda*): {th['theorem3']['max_excess']:.2e}; recovery gap {th['theorem3']['recovery_gap']:.2e}",
        f"- capacity scaling lambdas: {', '.join(f'{x:.4f}' for x in th['monotonicity']['lambdas'])}",
        f"- higher efficiencies: {th['monotonicity']['eff'][0]:.6f} -> {th['monotonicity']['eff'][1]:.6f}",
        f"- added link: {th['monotonicity']['link'][0]:.6f} -> {th['monotonicity']['link'][1]:.6f}",
        f"- stage-3 counterexample: lambda*={th['stage3_counterexample']['lambda_']:.4f}, "
        f"S*={th['stage3_counterexample']['S']:.4f}, Omega*={th['stage3_counterexample']['Omega']:.2e}, "
        f"alternating Omega={th['stage3_counterexample']['alternating']['variation']:.4f}",
        "",
        "## Table 2 - full LP vs row generation (medians over seeds)",
        md_table(RESULTS / "table2_scaling.csv"),
        "",
        f"- max objective discrepancy: {t2['max_objective_discrepancy']:.2e} "
        f"(lambda {t2['max_disc_lambda']:.2e}, S {t2['max_disc_S']:.2e}, Omega {t2['max_disc_Omega']:.2e})",
        f"- worst residuals: " + "; ".join(f"{k} {v:.2e} at {t2['worst_residuals_where'][k]}"
                                            for k, v in t2['worst_residuals'].items()),
        "- row reduction (users, full, retained median, %): " + str(t2['row_reduction']),
        f"- max physical/demand/floor violation: {t2['max_violation']:.2e}",
        f"- retries/relaxations (n, seed, method, retries, relaxations): {t2['retries'] or 'none'}",
        f"- timing repeats per run: {t2['repeat']}",
        "",
        "## Table 3 - objectives, 80 users, seed 271",
        md_table(RESULTS / "table3_objectives.csv"),
        "",
        f"- lambda_alpha (equal shares) = {t3['lambda_alpha']:.4f}; lambda* = {t3['lambda_star']:.4f}; "
        f"S* = {t3['S_star']:.4f}; Omega* = {t3['Omega_star']:.4f}",
        f"- fixed-share hierarchy: lambda={t3['fixed']['lam']:.4f}, S={t3['fixed']['S']:.4f}, Omega={t3['fixed']['Omega']:.4f}",
        f"- checks: " + ", ".join(f"{k}={v:.4g}" for k, v in t3['checks'].items()),
        f"- weights: {t3['weights']}; stage-1 representative: {t3['stage1_representative']}",
        "",
        "## Stage-3 example (R16)",
        "| plan | period 1 | period 2 | lambda | S | Omega |",
        "|---|---|---|---|---|---|",
        f"| alternating | (1, 0.4, 0.3) | (0.4, 1, 0.3) | 0.3 | {th['stage3_counterexample']['alternating']['S']:.4f} | {th['stage3_counterexample']['alternating']['variation']:.4f} |",
        f"| constant | (0.7, 0.7, 0.3) | (0.7, 0.7, 0.3) | 0.3 | {th['stage3_counterexample']['constant']['S']:.4f} | {th['stage3_counterexample']['constant']['variation']:.4f} |",
        f"| hierarchy (solver) | | | {th['stage3_counterexample']['lambda_']:.4f} | {th['stage3_counterexample']['S']:.4f} | {th['stage3_counterexample']['Omega']:.2e} |",
        "",
        "## Raw Table 2 runs",
        md_table(RESULTS / "table2_raw.csv"),
    ]
    (RESULTS / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written", RESULTS / "REPORT.md")


if __name__ == "__main__":
    main()
