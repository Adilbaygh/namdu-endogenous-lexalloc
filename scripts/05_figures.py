"""Figures for the manuscript (PNG 300 dpi + PDF) from the JSON/CSV results of scripts 02-04."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import FIGURES, RESULTS

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 11, "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGURES / f"{name}.png")


def fig_ratio_profiles():
    data = json.loads((RESULTS / "table3_objectives.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    styles = {"Fixed-share floor": ("#888888", "--"),
              "Fixed-share stages 1-3": ("#9467bd", (0, (5, 1, 1, 1))),
              "Maximum net volume": ("#d62728", ":"),
              "Endogenous stage 1": ("#1f77b4", "-."),
              "Endogenous stages 1-3": ("#2ca02c", "-")}
    for name, (col, ls) in styles.items():
        r = np.sort(np.array(data["ratios"][name]))
        ax.plot(np.linspace(0, 1, len(r)), r, color=col, ls=ls, lw=1.8, label=name)
    ax.set_xlabel("Fraction of active user-period records (sorted)")
    ax.set_ylabel("Satisfaction ratio $r_{kf}$")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "fig2_ratio_profiles")


def fig_capacity_scaling():
    data = json.loads((RESULTS / "theorem_checks.json").read_text(encoding="utf-8"))
    s = data["monotonicity"]["scales"]
    lam = data["monotonicity"]["lambdas"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(s, lam, "o-", color="#1f77b4", lw=1.8)
    ax.set_xlabel("Common capacity multiplier")
    ax.set_ylabel(r"Guarantee $\lambda^{*}$")
    save(fig, "fig3_capacity_scaling")


def fig_scaling():
    rows = list(csv.DictReader(open(RESULTS / "table2_raw.csv", encoding="utf-8")))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for method, col, lab in (("full", "#1f77b4", "Full LP"), ("rowgen", "#ff7f0e", "Row generation")):
        sizes = sorted({int(r["n"]) for r in rows})
        t = [np.median([float(r["time"]) for r in rows if r["method"] == method and int(r["n"]) == n]) for n in sizes]
        k = [np.median([int(r["rows_kept"]) for r in rows if r["method"] == method and int(r["n"]) == n]) for n in sizes]
        axs[0].plot(sizes, t, "o-", color=col, label=lab)
        axs[1].plot(sizes, k, "s-", color=col, label=lab)
    axs[0].set_xlabel("Users"); axs[0].set_ylabel("Median time, s"); axs[0].set_yscale("log")
    axs[1].set_xlabel("Users"); axs[1].set_ylabel("Physical rows kept")
    axs[0].legend(fontsize=9)
    fig.tight_layout()
    save(fig, "fig4_scaling")


if __name__ == "__main__":
    fig_ratio_profiles()
    fig_capacity_scaling()
    fig_scaling()
