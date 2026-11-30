"""Is doctor's one-shard recommendation the real winner on the full model?

For each storage profile: run `wload doctor` (it measures one shard), then
benchmark the same candidate loaders on the full multi-shard model, cold, and
compare doctor's pick with the measured winner.

Usage: python experiments/doctor_accuracy.py DATA_DIR OUT_DIR WORKLOAD
"""
import json
import os
import subprocess
import sys

from vllm_network_storage_weight_loading_optimizer import runner, storage
from vllm_network_storage_weight_loading_optimizer.doctor import CANDIDATES

data, out, workload = sys.argv[1], sys.argv[2], sys.argv[3]
mnt = os.path.join(os.path.dirname(os.path.abspath(data)), "wload-mnt")
profiles = sys.argv[4].split(",") if len(sys.argv) > 4 else ["local", "nfs-dc", "net:20ms:500:64:1024", "objfuse"]
bench = os.path.join(out, "V5-accuracy-bench.jsonl")
summary = []


def fpr_off():
    try:
        with open("/sys/module/page_reporting/parameters/page_reporting_order", "w") as f:
            f.write("11")
    except OSError:
        pass


for pname in profiles:
    fpr_off()
    prof = storage.get_profile(pname)
    tag = pname.replace(":", "_")
    jpath = os.path.join(out, f"V5-doctor-{tag}.json")
    cmd_dir = os.path.join(mnt if prof.emulated else os.path.abspath(data), workload)
    print(f"=== {pname}: doctor", flush=True)
    if prof.emulated:
        with storage.NetFS(storage.find_netfs_binary(), os.path.abspath(data), mnt, prof, mnt + "-stats.json"):
            p = subprocess.run(["wload", "doctor", cmd_dir, "--json", jpath], capture_output=True, text=True)
    else:
        p = subprocess.run(["wload", "doctor", cmd_dir, "--json", jpath], capture_output=True, text=True)
    with open(jpath.replace(".json", ".txt"), "w") as f:
        f.write(p.stdout + p.stderr)
    d = json.load(open(jpath))
    best = d["best"]
    print(f"=== {pname}: full-model benchmark", flush=True)
    fpr_off()
    runner.run([workload], CANDIDATES, [pname], 2, data, bench, mnt_root=mnt, ceiling=False, verify=True)
    rows = [json.loads(l) for l in open(bench) if json.loads(l)["profile"]["name"] == pname
            and json.loads(l)["workload"] == workload and not json.loads(l).get("error")]
    med = {}
    for l in CANDIDATES:
        t = sorted(r["seconds"] for r in rows if r["loader"] == l)
        if t:
            med[l] = t[len(t) // 2] if len(t) % 2 else sum(t[len(t) // 2 - 1:len(t) // 2 + 1]) / 2
    true_best = min(med, key=med.get)
    pick = d["measurement"]["trials"][best]["loader"]
    s = {"profile": pname, "doctor_pick": best, "doctor_loader": pick, "true_best": true_best,
         "pick_seconds_full": med.get(pick), "best_seconds_full": med[true_best],
         "ratio": med.get(pick, float("nan")) / med[true_best], "full_medians": med,
         "doctor_shard_gbps": {k: round(v["gbps"], 3) for k, v in d["measurement"]["trials"].items() if "gbps" in v}}
    summary.append(s)
    print(json.dumps(s), flush=True)

with open(os.path.join(out, "V5-accuracy-summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
