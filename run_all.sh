#!/usr/bin/env bash
# Full reproduction run (Linux/macOS). Usage: bash run_all.sh [--repeat N]
set -euo pipefail
cd "$(dirname "$0")"
REPEAT=1
if [[ "${1:-}" == "--repeat" ]]; then REPEAT="${2:-1}"; fi
[[ -x .venv/bin/python ]] || python3 -m venv .venv
PY=.venv/bin/python
$PY -m pip install -q --upgrade pip
$PY -m pip install -q -r requirements.txt
mkdir -p results
{
  $PY -m pytest -q tests
  $PY scripts/00_export_instances.py
  $PY scripts/01_table1_benchmark.py
  $PY scripts/02_theorem_checks.py
  $PY scripts/03_scaling_table2.py --repeat "$REPEAT"
  $PY scripts/04_table3_objectives.py
  $PY scripts/05_figures.py
  $PY scripts/06_report.py
} 2>&1 | tee results/run_log.txt
