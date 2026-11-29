"""Shared helpers for the reproduction scripts."""
import csv
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

SEEDS = (101, 202, 271)
SIZES = (20, 80, 200)


def environment():
    import numpy, scipy
    env = dict(python=platform.python_version(), numpy=numpy.__version__,
               scipy=scipy.__version__, os=f"{platform.system()} {platform.release()}",
               machine=platform.machine(), processor=platform.processor(),
               logical_cpus=os.cpu_count())
    try:
        from scipy.optimize._highspy import _core
        env["highs"] = f"{_core.HIGHS_VERSION_MAJOR}.{_core.HIGHS_VERSION_MINOR}.{_core.HIGHS_VERSION_PATCH}"
    except Exception:
        env["highs"] = "unknown"
    try:
        import psutil
        env["ram_GiB"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    return env


def write_csv(name, rows, header):
    path = RESULTS / name
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        wr.writerows(rows)
    return path


def write_json(name, obj):
    path = RESULTS / name
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=float)
    return path


def peak_rss_mib():
    """Process high-water resident set in MiB (Windows: peak working set)."""
    try:
        import psutil
        mi = psutil.Process(os.getpid()).memory_info()
        peak = getattr(mi, "peak_wset", None)
        if peak:
            return peak / 2**20
    except ImportError:
        pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == "darwin" else r / 1024
    except ImportError:
        return float("nan")


def check(label, ok, detail=""):
    status = "OK  " if ok else "FAIL"
    print(f"[{status}] {label} {detail}")
    return bool(ok)
