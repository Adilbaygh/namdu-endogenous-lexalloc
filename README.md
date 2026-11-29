# Lexicographic water allocation on lossy irrigation trees with endogenous terminal assignments

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24652200.svg)](https://doi.org/10.5281/zenodo.24652200)

Computational package accompanying the manuscript *"Lexicographic Water Allocation on Lossy
Irrigation Trees with Endogenous Terminal Assignments"* (A. A. Kudaybergenov). It implements the
model (1)–(14) of the manuscript, the three-stage lexicographic hierarchy, the fixed-share
restriction, the dual certificate (11) and the resource-row generation algorithm (Theorem 4), and
regenerates every numerical table and figure of the manuscript.

## Contents

| Path | Content |
|---|---|
| `lexalloc/model.py` | Transport tree, service graph, resource matrix `Rz <= c`, leaf-to-root flow reconstruction (eqs. (1)–(7)) |
| `lexalloc/solve.py` | Three-stage hierarchy (8)–(10), resource-row generation, dual program (11), fixed-share formula (13) and restricted model |
| `lexalloc/instances.py` | Analytical benchmark, stage-3 example, multiplicity family (14), seeded random binary-tree generator |
| `scripts/00_export_instances.py` | Writes all input instances to `data/instances/*.json` |
| `scripts/01_table1_benchmark.py` | Table 1 (five analytical scenarios) |
| `scripts/02_theorem_checks.py` | Numerical checks of Theorems 1–3, monotonicity, family (14), stage-3 example (Table 4) |
| `scripts/03_scaling_table2.py` | Table 2, full LP versus row generation, one fresh process per run |
| `scripts/04_table3_objectives.py` | Table 3, fixed-share and endogenous models under the same hierarchy |
| `scripts/05_figures.py` | Figures 2–4 (PNG 300 dpi and PDF) |
| `scripts/06_report.py` | `results/REPORT.md`, a single summary of all results |
| `tests/` | Unit tests (`pytest`) |
| `data/instances/` | Input data of every instance (JSON) |
| `results/` | Outputs of the reported run (CSV, JSON, solver log, figures) |

### Manuscript items and their sources

| Manuscript item | Script | Result file |
|---|---|---|
| Table 1 | `01_table1_benchmark.py` | `results/table1_benchmark.csv` |
| Theorem checks, Table 4 | `02_theorem_checks.py` | `results/theorem_checks.json` |
| Table 2, row reduction | `03_scaling_table2.py` | `results/table2_scaling.csv`, `results/table2_row_reduction.csv`, `results/table2_raw.csv`, `results/solver_log.json` |
| Table 3 | `04_table3_objectives.py` | `results/table3_objectives.csv`, `results/table3_objectives.json` |
| Figure 2 | `05_figures.py` | `results/figures/fig3_capacity_scaling.*` |
| Figure 3 | `05_figures.py` | `results/figures/fig4_scaling.*` |
| Figure 4 | `05_figures.py` | `results/figures/fig2_ratio_profiles.*` |

(Figure file names follow the order in which the figures were first produced; the table above
gives their numbers in the manuscript.)

## Reproduction

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1            # add -Repeat 3 for repeated timings
```

Linux / macOS:

```bash
bash run_all.sh                                                   # add --repeat 3 for repeated timings
```

Both scripts create a virtual environment `.venv`, install `requirements.txt`, run the tests and
scripts `00`–`06`, and write all outputs to `results/`.

## Numerical settings

* LP solver: HiGHS through `scipy.optimize.linprog`; primal and dual feasibility tolerance `1e-9`.
* An omitted row `j` is inserted when its load exceeds `c_j` by more than `1e-9 * max(1, |c_j|)`.
* The stage-1 floor is preserved as inequalities and the stage-2 value as an equality. A failed
  solve is repeated without presolve; if still infeasible, the preserved optima are lowered by an
  absolute `1e-9`. Every solver call, its status and any relaxation are written to
  `results/solver_log.json`.
* All seasonal weights are `w_f = 1`. The stage-1 plan is the representative selected by HiGHS.
* Random instances: seeds 101, 202, 271; 20, 80 and 200 users; three periods (NumPy PCG64).

## Environment of the reported run

Python 3.14.7, NumPy 2.5.5, SciPy 1.18.1 (HiGHS 1.12.0), Matplotlib 3.11.2, 64-bit Windows 10,
12 logical processors, 7.3 GiB RAM. Timings and memory depend on the machine; objective values
and residuals are reproducible within the stated tolerances.

## Scope

The instances are synthetic and test consistency and computational behaviour. They are not an
unbiased sample of operational networks, and the results do not establish hydraulic executability
or field performance.

## Citation

Kudaybergenov A. A. *Lexicographic water allocation on lossy irrigation trees with endogenous terminal assignments: computational package* (version 1.0.0). Zenodo, 2026. https://doi.org/10.5281/zenodo.24652200

Machine-readable metadata: `CITATION.cff` and `.zenodo.json`.
