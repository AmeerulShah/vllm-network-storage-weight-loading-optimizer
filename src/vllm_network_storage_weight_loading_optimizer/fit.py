"""Smallest container memory limit each loader can load a checkpoint in.

For each loader, tries limits from small to large (multiples of the checkpoint
size plus a fixed allowance for the Python process) under a real memory cgroup,
cold cache, and records the first limit at which the load completes and
verifies. Page cache read during the load is charged to the cgroup, as in a
Kubernetes pod.
"""
from __future__ import annotations

import json
import time

from . import runner, storage

DEFAULT_MULTIPLES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
PROCESS_ALLOWANCE = 768 << 20  # Python + torch + loader libraries, measured ~0.35-0.6 GiB


def fit(workload, loaders, data_root, out_path, multiples=DEFAULT_MULTIPLES, timeout=600, log=print,
        limits_gib=None):
    w, d = runner.ensure_workload(workload, data_root, sorted({runner.LOADERS[l]["fmt"] for l in loaders}))
    env = runner.environment(data_root)
    prof = storage.get_profile("local")
    results = []
    with open(out_path, "a") as out:
        for loader in loaders:
            files = runner.loader_files(loader, d)
            passed = None
            grid = ([(round((g * 2**30 - PROCESS_ALLOWANCE) / w.nbytes, 3), int(g * 2**30)) for g in limits_gib]
                    if limits_gib else [(m, int(w.nbytes * m) + PROCESS_ALLOWANCE) for m in multiples])
            for m, limit in grid:
                if limit > env["mem_bytes"] * 0.9:
                    break
                cache = runner._prepare_cache(prof, files)
                rec = runner._worker(loader, d, {}, timeout, True, mem_limit=limit)
                ok = not rec.get("error") and rec.get("verify", {}).get("ok", False)
                rec.update({"fpr_order_at_run": runner._fpr_order(), "workload": workload, "workload_summary": w.summary(), "profile": prof.as_dict(),
                            "division": "default", "cache": cache, "env": env, "fit_multiple": m,
                            "fit_limit_bytes": limit, "fit_ok": ok, "run_id": time.strftime("%Y%m%dT%H%M%S")})
                rec.pop("rss_timeline", None)
                out.write(json.dumps(rec) + "\n")
                out.flush()
                peak = rec.get("memlimit", {}).get("peak_bytes", 0) / 2**30
                log(f"[fit] {workload} {loader} limit {limit / 2**30:.2f} GiB ({m}x model + "
                    f"{PROCESS_ALLOWANCE >> 20} MiB): {'OK' if ok else 'FAIL'} "
                    f"{rec.get('seconds', 0):.2f}s peak {peak:.2f} GiB {(rec.get('error') or '')[:60]}")
                if ok:
                    passed = (m, limit, rec.get("seconds"))
                    break
            results.append({"loader": loader, "min_multiple": passed[0] if passed else None,
                            "min_limit_bytes": passed[1] if passed else None,
                            "seconds_at_min": passed[2] if passed else None})
    return results
