"""Both pains at once: object-store mount AND a tight container limit.

Runs `wload doctor` inside a memory cgroup on an emulated object-store
mount, then loads the full model with doctor's pick and with the fastest
unconstrained loader, both under the same limit, to check that doctor chose
the fastest loader that actually survives.

Usage: python experiments/doctor_combined.py DATA_DIR OUT_DIR WORKLOAD LIMIT_GIB
"""
import json
import os
import subprocess
import sys

from vllm_network_storage_weight_loading_optimizer import runner, storage
from vllm_network_storage_weight_loading_optimizer.memlimit import MemLimit

data, out, workload, limit_gib = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
limit = int(limit_gib * 2**30)
mnt = os.path.join(os.path.dirname(os.path.abspath(data)), "wload-mnt")
prof = storage.get_profile("objfuse")
try:
    with open("/sys/module/page_reporting/parameters/page_reporting_order", "w") as f:
        f.write("11")
except OSError:
    pass
res = {"workload": workload, "limit_gib": limit_gib, "profile": "objfuse"}
with storage.NetFS(storage.find_netfs_binary(), os.path.abspath(data), mnt, prof, mnt + "-stats.json"):
    d = os.path.join(mnt, workload)
    jpath = os.path.join(out, "V6-doctor-combined.json")
    with MemLimit(limit) as cg:
        p = subprocess.run(["wload", "doctor", d, "--json", jpath], capture_output=True, text=True,
                           preexec_fn=cg.preexec)
    with open(jpath.replace(".json", ".txt"), "w") as f:
        f.write(p.stdout + p.stderr)
    print(p.stdout, flush=True)
    doc = json.load(open(jpath))
    T = doc["measurement"]["trials"]
    fastest = max((k for k, v in T.items() if "gbps" in v), key=lambda k: T[k]["gbps"])
    res.update({"doctor_pick": doc["best"], "fastest_on_one_shard": fastest})
    checks = []
    # doctor's pick with its exact settings, the fastest loader as a user would run it
    # (default settings), and vLLM's default loader.
    runs = {}
    for name, spec in [(doc["best"], (T[doc["best"]]["loader"], T[doc["best"]]["opts"])),
                       (T[fastest]["loader"], (T[fastest]["loader"], {})), ("safetensors", ("safetensors", {}))]:
        if spec not in runs.values():
            runs[name] = spec
    for name, (loader, opts) in runs.items():
        files = runner.loader_files(loader, d)
        backing = [f.replace(d, os.path.join(os.path.abspath(data), workload)) for f in files]
        runner._prepare_cache(prof, files + backing)
        r = runner._worker(loader, d, opts, 1800, True, mem_limit=limit)
        ok = not r.get("error") and r.get("verify", {}).get("ok", False)
        checks.append({"run": name, "loader": loader, "opts": opts, "ok": ok, "seconds": r.get("seconds"),
                       "error": (r.get("error") or "")[:80],
                       "peak_gib": round(r.get("memlimit", {}).get("peak_bytes", 0) / 2**30, 2)})
        print(checks[-1], flush=True)
    res["full_model_under_limit"] = checks
with open(os.path.join(out, "V6-combined-summary.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
