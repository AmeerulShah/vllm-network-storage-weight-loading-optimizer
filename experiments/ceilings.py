"""Measure storage ceilings for workloads on an otherwise idle machine and save them.

The ceiling recorded inside each run is measured once, right before that
configuration's runs. This script re-measures every workload with the full probe
(buffered and O_DIRECT, several block sizes and thread counts, best of 3) so that
efficiency is computed against the best the storage can do.
Usage: python experiments/ceilings.py DATA_DIR OUT_JSON workload [workload ...]
"""
import glob
import json
import os
import sys

from vllm_network_storage_weight_loading_optimizer import make
from vllm_network_storage_weight_loading_optimizer.storage import read_ceiling
from vllm_network_storage_weight_loading_optimizer.workloads import get

data, out = sys.argv[1], sys.argv[2]
res = json.load(open(out)) if os.path.exists(out) else {}
for w in sys.argv[3:]:
    d = os.path.join(data, w)
    make.write(get(w), d)
    files = sorted(glob.glob(os.path.join(d, "*.safetensors")))
    best = max((read_ceiling(files) for _ in range(3)), key=lambda c: c["gbps"])
    res[f"local|{w}"] = best
    print(w, best, flush=True)
    json.dump(res, open(out, "w"), indent=1)
