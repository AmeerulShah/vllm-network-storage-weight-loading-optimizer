"""Rebuild one user's reported setup, run doctor on it, then apply its advice.

Mounts the checkpoint on an emulated storage profile matching the issue, runs
`wload doctor` inside the user's memory limit (if any), then loads the full
checkpoint under that limit with: the setting the user reported, doctor's pick
with its exact options, and vLLM's default. Every load is checksum-verified.

Usage:
  python experiments/case_study.py NAME DATA_DIR OUT_DIR WORKLOAD PROFILE LIMIT_GIB USER_LOADER [USER_OPTS_JSON]
  LIMIT_GIB may be 0 for no limit. WORKERS=N loads with N processes at once (tensor-parallel
  ranks on one node); DOCTOR_WORKERS overrides what doctor is told (default: WORKERS).
"""
import json
import os
import statistics as st
import subprocess
import sys

from vllm_network_storage_weight_loading_optimizer import runner, storage
from vllm_network_storage_weight_loading_optimizer.memlimit import MemLimit

name, data, out, workload, pname, limit_gib, user_loader = sys.argv[1:8]
user_opts = json.loads(sys.argv[8]) if len(sys.argv) > 8 else {}
limit = int(float(limit_gib) * 2**30) or None
reps = int(os.environ.get("REPS", "2"))
workers = int(os.environ.get("WORKERS", "1"))
doctor_workers = int(os.environ.get("DOCTOR_WORKERS", str(workers)))
data = os.path.abspath(data)
mnt = os.path.join(os.path.dirname(data), "wload-mnt")
prof = storage.get_profile(pname)
try:
    with open("/sys/module/page_reporting/parameters/page_reporting_order", "w") as f:
        f.write("11")
except OSError:
    pass


def doctor(d, jpath):
    cmd = ["wload", "doctor", d, "--json", jpath, "--workers", str(doctor_workers)]
    if limit:
        with MemLimit(limit) as cg:
            return subprocess.run(cmd, capture_output=True, text=True, preexec_fn=cg.preexec)
    return subprocess.run(cmd, capture_output=True, text=True)


def load(d, loader, opts):
    runs = []
    for _ in range(reps):
        files = runner.loader_files(loader, d)
        runner._prepare_cache(prof, files + [f.replace(d, os.path.join(data, workload)) for f in files])
        r = runner._worker(loader, d, opts, 3600, True, mem_limit=limit, workers=workers)
        ok = not r.get("error") and bool(r.get("verify", {}).get("ok"))
        runs.append({"ok": ok, "seconds": r.get("seconds"), "error": (r.get("error") or "")[:80],
                     "peak_gib": round(r.get("memlimit", {}).get("peak_bytes", 0) / 2**30, 2)})
        if not ok:
            break  # an OOM kill or failure will not change on a second try
    good = [r["seconds"] for r in runs if r["ok"]]
    return {"loader": loader, "opts": opts, "ok": len(good) == len(runs), "runs": runs,
            "median_s": st.median(good) if good else None}


def warm_memory():
    """Touch fresh memory once before measuring: right after the host has been idle, the first
    large allocation in a new process can run several times slower (seen as a 122 s vs 15 s
    first run), which would penalize whichever load happens to go first."""
    n = min(int(0.8 * (limit or 2**33)), 4 << 30)
    subprocess.run([sys.executable, "-c", f"b = bytearray({n}); b[::4096] = bytes(len(b[::4096]))"], check=False)


res = {"case": name, "workload": workload, "profile": pname, "limit_gib": float(limit_gib) or None,
       "workers": workers, "doctor_workers": doctor_workers,
       "user_setting": {"loader": user_loader, "opts": user_opts}}
ctx = storage.NetFS(storage.find_netfs_binary(), data, mnt, prof, mnt + "-stats.json") if prof.emulated else None
if ctx:
    ctx.__enter__()
try:
    d = os.path.join(mnt if prof.emulated else data, workload)
    jpath = os.path.join(out, f"CASE-{name}-doctor.json")
    warm_memory()
    p = doctor(d, jpath)
    with open(jpath.replace(".json", ".txt"), "w") as f:
        f.write(p.stdout + p.stderr)
    print(p.stdout + p.stderr, flush=True)
    doc = json.load(open(jpath))
    T = doc["measurement"]["trials"]
    pick = (T[doc["best"]]["loader"], T[doc["best"]]["opts"])
    res["doctor_pick"] = {"name": doc["best"], "loader": pick[0], "opts": pick[1], "fix": doc["fix"]}
    plan = {"user": (user_loader, user_opts), "doctor": pick, "vllm_default": ("safetensors", {})}
    done = {}
    res["loads"] = {}
    for role, (loader, opts) in plan.items():
        key = json.dumps([loader, opts], sort_keys=True)
        if key not in done:
            warm_memory()
            done[key] = load(d, loader, opts)
            print(role, json.dumps(done[key]), flush=True)
        res["loads"][role] = done[key]
finally:
    if ctx:
        ctx.__exit__(None, None, None)
u, dr = res["loads"]["user"], res["loads"]["doctor"]
res["verdict"] = {
    "user_ok": u["ok"], "doctor_ok": dr["ok"],
    "speedup_vs_user": (u["median_s"] / dr["median_s"]) if u["ok"] and dr["ok"] else None,
    "speedup_vs_vllm_default": (res["loads"]["vllm_default"]["median_s"] / dr["median_s"])
    if dr["ok"] and res["loads"]["vllm_default"]["ok"] else None,
}
with open(os.path.join(out, f"CASE-{name}-summary.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res["verdict"]))
