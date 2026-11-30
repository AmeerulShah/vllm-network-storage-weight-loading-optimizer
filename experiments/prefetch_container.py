"""Does prefetch need the whole checkpoint in page cache to keep its speed?

Loads the full checkpoint with safetensors-prefetch on N workers under two container
limits: one that holds the checkpoint in page cache and one that does not.

Usage: python experiments/prefetch_container.py DATA_DIR OUT_DIR WORKLOAD PROFILE WORKERS LIMITS_GIB
"""
import json
import os
import sys

from vllm_network_storage_weight_loading_optimizer import runner, storage

data, out, w, pname, workers, limits = sys.argv[1:7]
data = os.path.abspath(data)
mnt = os.path.join(os.path.dirname(data), "wload-mnt")
prof = storage.get_profile(pname)
res = []
with storage.NetFS(storage.find_netfs_binary(), data, mnt, prof, mnt + "-stats.json"):
    d = os.path.join(mnt, w)
    for lim in [float(x) for x in limits.split(",")]:
        for _ in range(2):
            files = runner.loader_files("safetensors-prefetch", d)
            runner._prepare_cache(prof, files + [f.replace(d, os.path.join(data, w)) for f in files])
            r = runner._worker("safetensors-prefetch", d, {}, 1800, True, mem_limit=int(lim * 2**30),
                               workers=int(workers))
            rec = {"limit_gib": lim, "workers": int(workers), "ok": not r.get("error") and r["verify"]["ok"],
                   "seconds": r.get("seconds"), "error": (r.get("error") or "")[:80],
                   "peak_gib": round(r.get("memlimit", {}).get("peak_bytes", 0) / 2**30, 2)}
            res.append(rec)
            print(json.dumps(rec), flush=True)
json.dump({"workload": w, "profile": pname, "runs": res},
          open(os.path.join(out, "CASE-prefetch-container-size.json"), "w"), indent=1)
