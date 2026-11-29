"""Export every input instance used in the computations to data/instances/*.json.

The random instances are generated deterministically from their seeds (NumPy PCG64);
the JSON files make the input data inspectable without running the generator.
"""
import json
from pathlib import Path

import numpy as np

from _common import ROOT, SEEDS, SIZES

from lexalloc.instances import (benchmark, multiplicity_instance, random_instance,
                                stage3_counterexample)

OUT = ROOT / "data" / "instances"
OUT.mkdir(parents=True, exist_ok=True)


def to_json(inst):
    def arr(a):
        a = np.asarray(a, dtype=float)
        return [[None if not np.isfinite(v) else round(float(v), 15) for v in row]
                for row in np.atleast_2d(a)]
    return {
        "name": inst.name,
        "periods": inst.m,
        "note": "null = unbounded (infinite) limit; node 0 is the source; "
                "edge v is the edge entering node v; arrays are indexed [period][...]",
        "parent": [int(v) for v in inst.parent],
        "eta_edge_efficiency": arr(inst.eta),
        "C_edge_capacity": arr(inst.C),
        "terminals_node_id": [int(v) for v in inst.terminals],
        "Nbar_terminal_gross_capacity": arr(inst.Nbar),
        "Delta_available_service_time": arr(inst.Delta),
        "d_demand": arr(inst.d),
        "w_seasonal_weight": [float(v) for v in inst.w],
        "links_terminal_user": [[int(t), int(f)] for t, f in inst.links],
        "gamma_local_efficiency": arr(inst.gamma),
        "zbar_net_link_capacity": arr(inst.zbar),
        "q_service_discharge": arr(inst.q),
        "W_source_limit": [None if not np.isfinite(v) else float(v) for v in inst.W],
        "W_season_quota": inst.Wseason,
    }


instances = [benchmark(c) for c in ("fixed", "endogenous", "time", "season", "both")]
instances += [stage3_counterexample(), multiplicity_instance()]
instances += [random_instance(n, s) for n in SIZES for s in SEEDS]
for inst in instances:
    path = OUT / f"{inst.name}.json"
    path.write_text(json.dumps(to_json(inst), indent=1), encoding="utf-8")
print(f"exported {len(instances)} instances to {OUT}")
