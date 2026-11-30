"""Run `wload doctor` on the two validation scenarios and save its output.

1. Object-store FUSE mount (emulated: 100 ms/request, 500 MB/s, 1 MiB readahead).
2. A container memory limit (real cgroup) too small for copying loaders.
Usage: python experiments/doctor_scenarios.py DATA_DIR OUT_DIR LIMIT_GIB
"""
import os
import subprocess
import sys

from vllm_network_storage_weight_loading_optimizer import storage
from vllm_network_storage_weight_loading_optimizer.memlimit import MemLimit

data, out, limit_gib = sys.argv[1], sys.argv[2], float(sys.argv[3])
mnt = os.path.join(os.path.dirname(os.path.abspath(data)), "wload-mnt")

print("=== Scenario 1: object-store FUSE mount ===", flush=True)
prof = storage.get_profile("objfuse")
with storage.NetFS(storage.find_netfs_binary(), os.path.abspath(data), mnt, prof, mnt + "-stats.json"):
    with open(os.path.join(out, "V3-doctor-objfuse.txt"), "w") as f:
        p = subprocess.run(["wload", "doctor", os.path.join(mnt, "qwen3-0.6b"),
                            "--json", os.path.join(out, "V3-doctor-objfuse.json")],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        f.write(p.stdout)
    print(p.stdout, flush=True)

print(f"=== Scenario 2: container memory limit {limit_gib} GiB ===", flush=True)
with MemLimit(int(limit_gib * 2**30)) as cg:
    p = subprocess.run(["wload", "doctor", os.path.join(data, "qwen3-30b-a3b-L2"),
                        "--json", os.path.join(out, "V3-doctor-memlimit.json")],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, preexec_fn=cg.preexec)
with open(os.path.join(out, "V3-doctor-memlimit.txt"), "w") as f:
    f.write(p.stdout)
print(p.stdout, flush=True)
