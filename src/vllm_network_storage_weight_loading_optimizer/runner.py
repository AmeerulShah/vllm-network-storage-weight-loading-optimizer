"""Run the benchmark matrix: workloads x storage profiles x loaders x reps."""
from __future__ import annotations

import json
import shutil
import os
import platform
import random
import subprocess
import sys
import time
import uuid

from . import make, storage
from .loaders import LOADERS, version_of
from .workloads import get

COLD_MAX_RESIDENT = 0.01
WARM_MIN_RESIDENT = 0.99


def first_touch_gbps(nbytes: int = 1 << 30) -> float:
    """Host calibration: GB/s for allocating and first-touching private memory.

    Copy-based loaders pay this for every byte they load, so it is recorded with
    every run. It varies widely: VMs with memory ballooning or free-page
    reporting can be several times slower than bare metal, and transparent
    huge pages make it much faster.
    """
    import numpy as np
    best = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        a = np.empty(nbytes, dtype=np.uint8)
        a[::4096] = 1
        dt = time.perf_counter() - t0
        del a
        best = max(best, nbytes / dt / 1e9)
    return round(best, 2)


def environment(data_root: str) -> dict:
    def read(p, default=""):
        try:
            with open(p) as f:
                return f.read().strip()
        except OSError:
            return default

    cpu = next((l.split(":", 1)[1].strip() for l in read("/proc/cpuinfo").splitlines()
                if l.startswith("model name")), platform.processor())
    mem = next((int(l.split()[1]) * 1024 for l in read("/proc/meminfo").splitlines()
                if l.startswith("MemTotal")), 0)
    try:
        dev = subprocess.run(["df", "--output=source,fstype", data_root], capture_output=True,
                             text=True).stdout.splitlines()[-1].split()
    except Exception:
        dev = ["?", "?"]
    return {
        "first_touch_gbps": first_touch_gbps(),
        "thp": read("/sys/kernel/mm/transparent_hugepage/enabled"),
        # Free page reporting (virtio-balloon) hands freed guest memory back to the
        # hypervisor; first touch afterwards is far slower. Order > MAX_ORDER = off.
        "free_page_reporting_order": read("/sys/module/page_reporting/parameters/page_reporting_order", "n/a"),
        "host_id": uuid.uuid5(uuid.NAMESPACE_DNS, platform.node()).hex[:8],
        "kernel": platform.release(), "cpu": cpu, "cpus": os.cpu_count(), "mem_bytes": mem,
        "python": platform.python_version(),
        "data_device": dev[0], "data_fstype": dev[1] if len(dev) > 1 else "?",
        "versions": {k: version_of(v["pkg"]) for k, v in LOADERS.items()},
        "torch": version_of("torch"),
    }


def _fpr_order():
    """Free page reporting order at the moment of a run (it can change under a running VM)."""
    try:
        with open("/sys/module/page_reporting/parameters/page_reporting_order") as f:
            return f.read().strip()
    except OSError:
        return "n/a"


def ensure_workload(name, data_root, fmts):
    w = get(name)
    d = os.path.join(data_root, name)
    make.write(w, d)
    for f in fmts:
        if f != "safetensors":
            try:
                make.convert(d, f)
            except Exception as e:  # e.g. Tensorizer without FP8 support
                print(f"  [{name}] cannot build {f}: {type(e).__name__}: {e}", file=sys.stderr)
    return w, d


def _prepare_cache(profile, paths):
    if profile.cold:
        method = storage.drop_cache(paths)
        frac = storage.resident_fraction(paths)
        ok = frac <= COLD_MAX_RESIDENT
    else:
        # Drop everything first so only this checkpoint is cached and memory is
        # otherwise free; a full page cache would charge reclaim to the loader.
        storage.drop_cache(paths)
        storage.warm_cache(paths)
        method, frac = "drop-then-warm", storage.resident_fraction(paths)
        ok = frac >= WARM_MIN_RESIDENT
    return {"method": method, "resident_fraction": round(frac, 4), "ok": ok}


def _worker(loader, d, opts, timeout, verify, mem_limit=None, workers=1, budget=None, watch=None):
    """Run one measured load in a fresh process, optionally under a memory cgroup.

    workers > 1 starts that many loads at once in the same cgroup, as tensor-parallel
    ranks on one node each run the loader: time is the slowest, memory the sum."""
    if workers > 1 or budget:
        return _workers(loader, d, opts, timeout, verify, mem_limit, workers, budget, watch)
    cmd = [sys.executable, "-m", "vllm_network_storage_weight_loading_optimizer.worker", "--loader", loader, "--dir", d,
           "--opts", json.dumps(opts)]
    if not verify:
        cmd.append("--no-verify")
    cg = None
    if mem_limit:
        from .memlimit import MemLimit
        cg = MemLimit(mem_limit).__enter__()
    t0 = time.perf_counter()
    try:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                               preexec_fn=cg.preexec if cg else None)
        except subprocess.TimeoutExpired:
            return {"loader": loader, "error": f"timeout after {timeout}s",
                    **({"memlimit": cg.stats()} if cg else {})}
        mem = cg.stats() if cg else None
        if p.returncode != 0 or not p.stdout.strip():
            tail = (p.stderr or "").strip().splitlines()[-3:]
            killed = p.returncode in (-9, 137) or (mem and mem["oom_killed"])
            reason = "OOM-killed" if killed else f"exit {p.returncode}"
            rec = {"loader": loader, "error": f"{reason}: {' | '.join(tail)}"[:400]}
            if mem:
                rec["memlimit"] = mem
            return rec
        r = json.loads(p.stdout)
        r["process_seconds"] = time.perf_counter() - t0
        if mem:
            r["memlimit"] = mem
        return r
    finally:
        if cg:
            cg.__exit__(None, None, None)


def _rss_anon(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("RssAnon"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _workers(loader, d, opts, timeout, verify, mem_limit, n, budget=None, watch=None):
    """n loads at once in one cgroup. With a budget (seconds), loads still running when it
    runs out are stopped and the result is estimated from how much of the watched files
    reached page cache by then: a loader 20x slower than the best needs no full run."""
    import tempfile
    cmd = [sys.executable, "-m", "vllm_network_storage_weight_loading_optimizer.worker", "--loader", loader, "--dir", d, "--opts", json.dumps(opts)]
    if not verify:
        cmd.append("--no-verify")
    cg = None
    if mem_limit:
        from .memlimit import MemLimit
        cg = MemLimit(mem_limit).__enter__()
    t0 = time.perf_counter()
    tmp = tempfile.mkdtemp(prefix="wload-w-")
    try:
        procs, logs = [], []
        for i in range(n):
            env = {**os.environ, "WLOAD_BASE_FILE": os.path.join(tmp, f"base{i}")}
            # files, not pipes: a chatty loader cannot fill a pipe and stall while we poll
            fo, fe = open(os.path.join(tmp, f"out{i}"), "w+"), open(os.path.join(tmp, f"err{i}"), "w+")
            logs.append((fo, fe))
            procs.append(subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True, env=env,
                                          preexec_fn=cg.preexec if cg else None))
        if budget:
            peak = [0] * n
            while any(p.poll() is None for p in procs):
                el = time.perf_counter() - t0
                for i, p in enumerate(procs):
                    peak[i] = max(peak[i], _rss_anon(p.pid))
                if el > budget:
                    done = storage.resident_fraction(watch or []) * sum(os.path.getsize(f) for f in (watch or []))
                    for p in procs:
                        p.kill()
                    for p in procs:
                        p.wait()
                    base = 0
                    for i in range(n):
                        try:
                            with open(os.path.join(tmp, f"base{i}")) as f:
                                base += int(f.read().strip() or 0)
                        except (OSError, ValueError):
                            pass
                    if done <= 0:
                        return {"loader": loader, "workers": n,
                                "error": f"no measurable progress within {budget:.0f} s"}
                    return {"loader": loader, "workers": n, "partial": True, "seconds": el, "bytes_done": done,
                            "peak_rss_anon": sum(peak), "base_rss_anon": base}
                time.sleep(0.25)
        outs = []
        for p, (fo, fe) in zip(procs, logs):
            try:
                p.wait(timeout=max(1, timeout - (time.perf_counter() - t0)))
            except subprocess.TimeoutExpired:
                for q in procs:
                    q.kill()
                return {"loader": loader, "workers": n, "error": f"timeout after {timeout}s"}
            fo.seek(0)
            fe.seek(0)
            outs.append((p.returncode, fo.read(), fe.read()))
        mem = cg.stats() if cg else None
        bad = [(rc, e) for rc, o, e in outs if rc != 0 or not o.strip()]
        if bad:
            rc, e = bad[0]
            killed = rc in (-9, 137) or (mem and mem["oom_killed"])
            tail = (e or "").strip().splitlines()[-3:]
            rec = {"loader": loader, "workers": n,
                   "error": f"{'OOM-killed' if killed else f'exit {rc}'} ({len(bad)} of {n} workers): "
                            f"{' | '.join(tail)}"[:400]}
            if mem:
                rec["memlimit"] = mem
            return rec
        rs = [json.loads(o) for _, o, _ in outs]
        r = dict(rs[0])
        r.update({"workers": n, "seconds": max(x["seconds"] for x in rs),
                  "peak_rss_anon": sum(x["peak_rss_anon"] for x in rs),
                  "base_rss_anon": sum(x["base_rss_anon"] for x in rs),
                  "per_worker_seconds": [round(x["seconds"], 3) for x in rs],
                  "process_seconds": time.perf_counter() - t0})
        if verify:
            r["verify"] = {"ok": all(x.get("verify", {}).get("ok") for x in rs)}
        if mem:
            r["memlimit"] = mem
        return r
    finally:
        for fo, fe in locals().get("logs", []):
            fo.close()
            fe.close()
        shutil.rmtree(tmp, ignore_errors=True)
        if cg:
            cg.__exit__(None, None, None)


def loader_files(loader, d):
    fmt = LOADERS[loader]["fmt"]
    if fmt == "safetensors":
        return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".safetensors")]
    name = {"torch-bin": "pytorch_model.bin", "tensorizer": "model.tensors"}[fmt]
    p = os.path.join(d, name)
    return [p] if os.path.exists(p) else []


def run(workloads, loaders, profiles, reps, data_root, out_path, mnt_root=None,
        opts=None, seed=0, timeout=900, verify=True, ceiling=True, log=print):
    opts = opts or {}
    rng = random.Random(seed)
    env = environment(data_root)
    run_id = time.strftime("%Y%m%dT%H%M%S")
    fmts = sorted({LOADERS[l]["fmt"] for l in loaders})
    mnt_root = mnt_root or os.path.join(os.path.dirname(os.path.abspath(data_root)), "wload-mnt")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    done = {}  # resume: count successful runs already in the output file
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                if not r.get("error"):
                    k = (r["workload"], r["profile"]["name"], r["loader"],
                         json.dumps(r.get("opts_requested", {}), sort_keys=True))
                    done[k] = done.get(k, 0) + 1
    out = open(out_path, "a")
    prepared = {w: ensure_workload(w, data_root, fmts) for w in workloads}
    netfs_bin = storage.find_netfs_binary()

    for pname in profiles:
        prof = storage.get_profile(pname)
        ctx = None
        if prof.emulated:
            if not netfs_bin:
                log(f"skip {pname}: wload-netfs binary not found (see README)")
                continue
            ctx = storage.NetFS(netfs_bin, os.path.abspath(data_root), mnt_root, prof,
                                os.path.join(mnt_root + "-stats.json"))
            ctx.__enter__()
        try:
            for wname in workloads:
                w, backing_dir = prepared[wname]
                d = os.path.join(mnt_root, wname) if prof.emulated else backing_dir
                need = {l: max(0, reps - done.get((wname, prof.name, l,
                                                 json.dumps(opts.get(l, {}), sort_keys=True)), 0))
                        for l in loaders}
                if not any(need.values()):
                    log(f"[{pname}] {wname}: already complete")
                    continue
                ceil = None
                if ceiling and prof.cold:
                    st = [p for p in loader_files("safetensors", d)]
                    ceil = storage.read_ceiling(st)
                    log(f"[{pname}] {wname}: storage ceiling {ceil['gbps']:.2f} GB/s "
                        f"({ceil['threads']} threads)")
                for rep in range(max(need.values())):
                    order = [l for l in loaders if need[l] > rep]
                    rng.shuffle(order)
                    for loader in order:
                        files = loader_files(loader, d)
                        if not files:
                            rec = {"loader": loader, "error": "format not available for this workload"}
                            cache = None
                        else:
                            backing = [p.replace(d, backing_dir) for p in files]
                            cache = _prepare_cache(prof, files + (backing if prof.emulated else []))
                            if not cache["ok"]:
                                cache = _prepare_cache(prof, files + (backing if prof.emulated else []))
                            s0 = ctx.stats() if ctx else {}
                            lo = {k: v for k, v in opts.get(loader, {}).items()}
                            rec = _worker(loader, d, lo, timeout, verify)
                            if ctx:
                                s1 = ctx.stats()
                                rec["storage_reads"] = s1.get("reads", 0) - s0.get("reads", 0)
                                rec["storage_bytes"] = s1.get("bytes", 0) - s0.get("bytes", 0)
                                rec["emulator_cpu_s"] = s1.get("cpu_s", 0) - s0.get("cpu_s", 0)
                        rec.update({
                            "fpr_order_at_run": _fpr_order(),
                            "run_id": run_id, "rep": rep, "workload": wname,
                            "workload_summary": w.summary(), "profile": prof.as_dict(),
                            "division": "tuned" if opts.get(loader) else "default",
                            "opts_requested": opts.get(loader, {}),
                            "cache": cache, "ceiling": ceil, "env": env,
                            "loader_desc": LOADERS[loader]["desc"],
                        })
                        rec.pop("rss_timeline", None) if rep else None
                        out.write(json.dumps(rec) + "\n")
                        out.flush()
                        gb = rec.get("bytes_expected", 0) / 1e9
                        if rec.get("error"):
                            log(f"[{pname}] {wname} {loader} rep{rep}: ERROR {rec['error'][:120]}")
                        else:
                            v = rec.get("verify", {}).get("ok")
                            log(f"[{pname}] {wname} {loader} rep{rep}: {rec['seconds']:.2f}s "
                                f"{gb / rec['seconds']:.2f} GB/s anon {rec['peak_rss_anon'] / 1e9:.2f} GB "
                                f"verify={v}")
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
    out.close()
