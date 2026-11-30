"""wload doctor: diagnose model loading on *your* checkpoint, storage and host.

    wload doctor /path/to/model-dir

It reads the checkpoint's safetensors headers (no weights are read for this),
inspects the host, measures what the storage can deliver on a sample of the
checkpoint, times each installed loader on one shard with a cold cache, and
then says, in plain words:

  * which loader to use, as the vLLM `--load-format` value,
  * whether the bottleneck is the storage or the loader,
  * how much host RAM each loader will need for the full model, against the
    container or machine limit,
  * host settings that change the answer (free page reporting, huge pages),
  * how long the weights should take, so a much slower server start points at
    something other than storage (compile, CUDA graphs, GPU-side processing).
"""
from __future__ import annotations

import json
import os
import shutil
import statistics as st
import struct
import subprocess
import tempfile
from collections import Counter

from . import runner, storage
from .loaders import LOADERS

# vLLM flags for each loader, checked against the vLLM docs (stable, November 2026):
# --load-format values and --safetensors-load-strategy {lazy, eager, prefetch}.
VLLM_ARGS = {
    "safetensors": ["--load-format", "safetensors", "--safetensors-load-strategy", "lazy"],
    "safetensors-prefetch": ["--load-format", "safetensors", "--safetensors-load-strategy", "prefetch"],
    "runai-streamer": ["--load-format", "runai_streamer"],
    "fastsafetensors": ["--load-format", "fastsafetensors"],
}
VLLM_FLAG = {k: " ".join(v) for k, v in VLLM_ARGS.items()}
SCOPE = ("Covers the weight-loading stage, storage to host memory, where slow network or object storage "
         "and container OOM kills happen.")
CANDIDATES = ["safetensors", "safetensors-prefetch", "runai-streamer", "fastsafetensors"]
BASE = 0.6 * 2**30   # Python + torch + loader libraries
FIT = 0.9            # a loader fits if it needs under 90% of the memory limit
TRIAL_BUDGET = float(os.environ.get("WLOAD_TRIAL_BUDGET", "60"))  # seconds per trial before estimating
TIE = 0.05           # loaders within 5% of the fastest count as equally fast; the leanest wins


def need_bytes(t, model, workers=1):
    """Predicted host RAM to load the whole model with trial t, on all workers together.

    Trials with several workers measure their summed private memory, so anon_multiple
    already covers every worker; each worker adds its own Python/torch baseline."""
    if t.get("opts", {}).get("memory_limit"):  # bounded buffer: independent of model size
        return workers * BASE + max(t["anon_bytes"], workers * t["opts"]["memory_limit"])
    return workers * BASE + t["anon_multiple"] * model


def total_bytes(t, model, workers=1):
    """Host memory to load at the measured speed: private memory, or for prefetch the page
    cache that must hold the whole checkpoint until it is read (cache is charged to a
    container's limit; when it does not fit, prefetch is evicted early and slows down)."""
    need = need_bytes(t, model, workers)
    if t.get("loader") == "safetensors-prefetch":
        return max(need, workers * BASE + model)
    return need


def runai_buffer(info, limit, workers=1):
    """A Run:ai CPU buffer per worker that fits the limit: a quarter of each worker's share,
    at most 8 GiB, at least the largest tensor."""
    mib = 1 << 20
    return int(-(-max(info["max_tensor_bytes"], min(limit // (4 * workers), 8 << 30)) // mib) * mib)


# ------------------------------------------------------------------ inspect


def vllm_support(root=None):
    """What the installed vLLM accepts, read from its source so nothing GPU-side is imported.

    Returns None when vLLM is not installed, else {"version", "formats", "strategies"}."""
    import importlib.util
    import re
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            return None
        root = list(spec.submodule_search_locations)[0]
    text = ""
    for rel in ("config/load.py", "config.py", "model_executor/model_loader/__init__.py", "engine/arg_utils.py"):
        try:
            with open(os.path.join(root, rel)) as f:
                text += f.read()
        except OSError:
            pass
    try:
        from importlib.metadata import version
        ver = version("vllm")
    except Exception:
        ver = "?"
    formats = {f for f in ("safetensors", "runai_streamer", "fastsafetensors") if f'"{f}"' in text}
    m = re.search(r"SafetensorsLoadStrategy[^=]*=\s*Literal\[([^\]]*)\]", text)
    strategies = set(re.findall(r'"(\w+)"', m.group(1))) if m else (
        {"lazy", "eager"} if "safetensors_load_strategy" in text else set())
    return {"version": ver, "formats": formats, "strategies": strategies}


def supported(loader, vs):
    """Can this vLLM run the loader's recommended flags? True when vLLM is not installed here."""
    if vs is None:
        return True
    if loader == "safetensors-prefetch":
        return "prefetch" in vs["strategies"]
    if loader == "runai-streamer":
        return "runai_streamer" in vs["formats"]
    if loader == "fastsafetensors":
        return "fastsafetensors" in vs["formats"]
    return True


def visible_gpus():
    """GPUs this process can see: CUDA_VISIBLE_DEVICES if set, else /dev/nvidiaN devices."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v is not None:
        return len([x for x in v.split(",") if x.strip() and x.strip() != "-1"])
    try:
        return sum(1 for f in os.listdir("/dev") if f.startswith("nvidia") and f[6:].isdigit())
    except OSError:
        return 0


def read_headers(model_dir):
    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    if not files:
        raise SystemExit(f"no .safetensors files in {model_dir}")
    sizes, dtypes, shards = [], Counter(), []
    for f in files:
        p = os.path.join(model_dir, f)
        with open(p, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            hdr = json.loads(h.read(n))
        tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
        for v in tensors.values():
            b, e = v["data_offsets"]
            sizes.append(e - b)
            dtypes[v["dtype"]] += 1
        shards.append({"file": f, "bytes": os.path.getsize(p), "tensors": len(tensors)})
    sizes.sort()
    return {"files": len(files), "bytes": sum(s["bytes"] for s in shards), "tensors": len(sizes),
            "median_tensor_bytes": sizes[len(sizes) // 2], "max_tensor_bytes": sizes[-1], "share_under_1mib": sum(s < (1 << 20) for s in sizes) / len(sizes),
            "dtypes": dict(dtypes), "shards": shards}


def _read(p, default=""):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return default


def container_limit():
    """Memory limit of this process's cgroup (bytes), or None if unlimited."""
    for l in _read("/proc/self/cgroup").splitlines():
        hid, ctrls, path = l.split(":", 2)
        if hid == "0" and ctrls == "":
            v = _read(os.path.join("/sys/fs/cgroup", path.lstrip("/"), "memory.max"))
            if v and v != "max":
                return int(v)
        if "memory" in ctrls.split(","):
            v = _read(os.path.join("/sys/fs/cgroup/memory", path.lstrip("/"), "memory.limit_in_bytes"))
            if v and int(v) < (1 << 60):
                return int(v)
    return None


def inspect_host(model_dir):
    env = runner.environment(model_dir)
    fpr = env.get("free_page_reporting_order", "n/a")
    # Reporting is active when the module is present and the order is a valid buddy order (<= 10).
    try:
        fpr_active = fpr not in ("n/a", "") and int(fpr) <= 10 and os.path.exists("/sys/bus/virtio/drivers/virtio_balloon")
    except ValueError:
        fpr_active = False
    try:
        fstype = subprocess.run(["stat", "-f", "-c", "%T", model_dir], capture_output=True, text=True).stdout.strip()
    except Exception:
        fstype = "?"
    dev = os.stat(model_dir).st_dev
    ra = _read(f"/sys/class/bdi/{os.major(dev)}:{os.minor(dev)}/read_ahead_kb", "?")
    return {**env, "fpr_active": fpr_active, "fs": fstype, "read_ahead_kb": ra, "container_limit": container_limit(),
            "vllm": vllm_support(),
            "mem_available": int(next((l.split()[1] for l in _read("/proc/meminfo").splitlines()
                                       if l.startswith("MemAvailable")), "0")) * 1024}


# ------------------------------------------------------------------ measure


def _trial_dir(model_dir, shard, tmp):
    d = os.path.join(tmp, "shard")
    os.makedirs(d, exist_ok=True)
    os.symlink(os.path.join(os.path.abspath(model_dir), shard["file"]), os.path.join(d, shard["file"]))
    with open(os.path.join(d, "wload-manifest.json"), "w") as f:
        json.dump({"workload": {"bytes": shard["bytes"]}, "tensors": {}}, f)
    return d


def measure(model_dir, info, host, reps=2, sample_bytes=4 << 30, log=print, workers=1):
    shards = sorted(info["shards"], key=lambda s: abs(s["bytes"] - min(sample_bytes, 4 << 30)))
    shard = shards[0]
    files = [os.path.join(model_dir, shard["file"])]
    log(f"  measuring storage on {shard['file']} ({shard['bytes'] / 2**30:.2f} GiB, {shard['tensors']} tensors)")
    ceil = storage.read_ceiling(files, threads=(1, 8), blocks=(16 << 20,), max_bytes=1 << 30)
    trials = {}
    cands = [l for l in CANDIDATES if _available(l) and supported(l, host.get("vllm"))]
    variants = [(l, {}) for l in cands]
    if host["fpr_active"] and "runai-streamer" in cands:
        variants.append(("runai-streamer", {"no_register_buffers": True}))
    # Under a memory limit Run:ai's default buffer (up to 40 GB) holds the whole checkpoint.
    # Also try it with RUNAI_STREAMER_MEMORY_LIMIT set to fit, consuming tensors as vLLM does.
    limit = host["container_limit"] or host["mem_bytes"]
    if "runai-streamer" in cands and workers * (BASE + info["bytes"]) >= FIT * limit:
        variants.append(("runai-streamer", {"stream": True, "memory_limit": runai_buffer(info, limit, workers)}))
    tmp = tempfile.mkdtemp(prefix="wload-doctor-")
    try:
        d = _trial_dir(model_dir, shard, tmp)
        prof = storage.get_profile("local")
        def once(loader, opts):
            cache = runner._prepare_cache(prof, [os.path.join(d, shard["file"])] + files)
            r = runner._worker(loader, d, opts, 1800, False, workers=workers, budget=TRIAL_BUDGET, watch=files)
            if r.get("partial"):  # stopped at the budget: time for the whole shard at the rate so far
                r["seconds"] = r["seconds"] * shard["bytes"] / r["bytes_done"]
                log(f"  {_name(loader, opts):36s} stopped after {TRIAL_BUDGET:.0f} s; rate from the "
                    f"{r['bytes_done'] / 2**30:.2f} GiB read so far")
            r["cache_ok"] = cache["ok"]
            return r

        def record(name, loader, opts, runs):
            ok = [r for r in runs if not r.get("error")]
            if not ok:
                trials[name] = {"error": runs[0]["error"][:160]}
                log(f"  {name:36s} failed: {runs[0]['error'][:80]}")
                return
            s = st.median(r["seconds"] for r in ok)
            extra = st.median(max(0, r["peak_rss_anon"] - r["base_rss_anon"]) for r in ok)
            trials[name] = {"loader": loader, "opts": opts, "seconds": s, "gbps": shard["bytes"] / s / 1e9,
                            "efficiency": shard["bytes"] / s / 1e9 / ceil["gbps"] if ceil["gbps"] else None,
                            "anon_multiple": extra / shard["bytes"], "anon_bytes": extra,
                            "cache_ok": all(r["cache_ok"] for r in ok), "runs": len(ok)}
            t = trials[name]
            mem = (f"extra RAM {extra / 2**30:.2f} GiB (bounded)" if opts.get("memory_limit")
                   else f"extra RAM {t['anon_multiple']:.2f}x")
            log(f"  {name:36s} {t['gbps']:.2f} GB/s ({100 * (t['efficiency'] or 0):.0f}% of storage), {mem}")

        # Pass 1: one cold run each. Pass 2: repeat only the contenders (within 2x of the
        # fastest); a loader that is clearly slower is not worth minutes on slow storage.
        first = {}
        for loader, opts in variants:
            first[_name(loader, opts)] = (loader, opts, [once(loader, opts)])
        rate = {k: shard["bytes"] / v[2][0]["seconds"] for k, v in first.items() if not v[2][0].get("error")}
        top_rate = max(rate.values(), default=0)
        for name, (loader, opts, runs) in first.items():
            if name in rate and rate[name] >= 0.5 * top_rate:
                runs += [once(loader, opts) for _ in range(reps - 1)]
            record(name, loader, opts, runs)
        # Tune the winner's main knob when it is Run:ai and bandwidth is left on the table.
        ok = {k: v for k, v in trials.items() if "error" not in v and not v["opts"].get("memory_limit")}
        if ok:
            top = max(ok, key=lambda k: ok[k]["gbps"])
            t = ok[top]
            if t["loader"] == "runai-streamer" and (t["efficiency"] or 0) < 0.9:
                for c in (32, 64):
                    opts = {**t["opts"], "concurrency": c}
                    r = once("runai-streamer", opts)
                    if r.get("error"):
                        continue
                    name = top + f"[concurrency={c}]"
                    gbps = shard["bytes"] / r["seconds"] / 1e9
                    if gbps < (1 + TIE) * t["gbps"]:  # keep the default unless tuning clearly helps
                        log(f"  {name:36s} {gbps:.2f} GB/s (tuning, no clear gain; keeping the default)")
                        continue
                    trials[name] = {"loader": "runai-streamer", "opts": opts, "seconds": r["seconds"],
                                    "gbps": shard["bytes"] / r["seconds"] / 1e9,
                                    "efficiency": shard["bytes"] / r["seconds"] / 1e9 / ceil["gbps"] if ceil["gbps"] else None,
                                    "anon_multiple": max(0, r["peak_rss_anon"] - r["base_rss_anon"]) / shard["bytes"],
                                    "anon_bytes": max(0, r["peak_rss_anon"] - r["base_rss_anon"]), "cache_ok": r["cache_ok"]}
                    log(f"  {name:36s} {trials[name]['gbps']:.2f} GB/s (tuning)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"shard": shard, "ceiling": ceil, "trials": trials, "workers": workers}


def _name(loader, opts):
    """Display name of a trial, e.g. runai-streamer[memory_limit=768MiB]."""
    def fmt(k, v):
        if v is True:
            return f"[{k}]"
        return f"[{k}={v >> 20}MiB]" if k == "memory_limit" else f"[{k}={v}]"
    return loader + "".join(fmt(k, v) for k, v in opts.items() if k != "stream")


def _available(loader):
    try:
        __import__(LOADERS[loader]["pkg"])
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------- advise


def advise(info, host, m):
    model = info["bytes"]
    ok = {k: v for k, v in m["trials"].items() if "error" not in v}
    limit = host["container_limit"] or host["mem_bytes"]
    limit_name = "container memory limit" if host["container_limit"] else "machine RAM"
    oom = [k for k, v in m["trials"].items() if "error" in v and "OOM" in v["error"]]
    if not ok:
        return ["No loader completed; see the errors above."] + (
            [f"OOM-killed under the {limit / 2**30:.1f} GiB {limit_name}: {', '.join(oom)}."] if oom else []), None
    W = m.get("workers", 1)
    need = {k: need_bytes(v, model, W) for k, v in ok.items()}     # private: what can get OOM-killed
    total = {k: total_bytes(v, model, W) for k, v in ok.items()}   # plus page cache prefetch relies on
    fits = {k for k in ok if total[k] < FIT * limit}
    # Prefetch only helps if the whole checkpoint stays in page cache until it is read,
    # and in a container that cache is charged to the memory limit. A one-shard trial
    # cannot see this, so apply the rule vLLM uses (enable prefetch under 90% of memory).
    cache_budget = min(host.get("mem_available") or limit, limit) - W * BASE
    prefetch_ok = model < FIT * cache_budget
    if not prefetch_ok:
        for k in [k for k in ok if ok[k]["loader"] == "safetensors-prefetch"]:
            fits.discard(k)
    pool = [k for k in ok if k in fits] or list(ok)
    fastest = max(pool, key=lambda k: ok[k]["gbps"])
    # One-shard timings carry a few percent of noise; among loaders that are as fast
    # within that margin, the one needing the least RAM is the better choice.
    saving = max(0.25 * 2**30, 0.1 * need[fastest])  # worth trading a few percent of speed for
    close = [k for k in pool if ok[k]["gbps"] >= (1 - TIE) * ok[fastest]["gbps"]
             and need[fastest] - need[k] >= saving]
    best = min(close, key=lambda k: (need[k], -ok[k]["gbps"])) if close else fastest
    b = ok[best]
    lines = []
    if best == fastest:
        lines.append(f"Use {best}. It is {b['gbps']:.2f} GB/s here; the exact settings are below.")
    else:
        lines.append(f"Use {best}. At {b['gbps']:.2f} GB/s it is within {100 * TIE:.0f}% of the fastest ({fastest}, "
                     f"{ok[fastest]['gbps']:.2f} GB/s) and needs {(need[fastest] - need[best]) / 2**30:.1f} GiB less "
                     f"private RAM, so less OOM risk; the exact settings are below.")
    if b["opts"].get("memory_limit"):
        unb = [k for k in ok if ok[k]["loader"] == "runai-streamer" and not ok[k]["opts"].get("memory_limit")]
        lines.append(f"Run:ai's default buffer (up to 40 GB) would hold the whole {model / 2**30:.1f} GiB checkpoint "
                     f"in RAM{' (' + f'{need[unb[0]] / 2**30:.1f} GiB' + ')' if unb else ''}, over this limit. Capping it "
                     f"with RUNAI_STREAMER_MEMORY_LIMIT={b['opts']['memory_limit']} keeps "
                     f"{'it' if W == 1 else f'all {W} workers'} under {need[best] / 2**30:.1f} GiB at any model size "
                     f"and keeps its speed.")
    full = model / (b["gbps"] * 1e9)
    lines.append(f"Expected weight-load time for the full {model / 2**30:.1f} GiB checkpoint: about {full:.0f} s "
                 f"at {b['gbps']:.2f} GB/s. If your server takes much longer than that to become ready, the extra "
                 f"time is not storage or the loader: look at torch.compile, CUDA graph capture, or GPU-side weight "
                 f"processing (vLLM logs each stage).")
    ceil = m["ceiling"]["gbps"]
    if b["efficiency"] and b["efficiency"] > 1.05:
        lines.append(f"The loaders beat the storage probe ({ceil:.2f} GB/s), so a cache below this OS (hypervisor, "
                     f"storage array) served some reads, or the probe under-measured. The loader ranking holds; "
                     f"the storage-vs-loader verdict is skipped.")
    elif b["efficiency"] and b["efficiency"] >= 0.8:
        lines.append(f"Storage is the bottleneck: the best loader reaches {100 * b['efficiency']:.0f}% of what this "
                     f"storage delivered ({ceil:.2f} GB/s). A different loader will not help much; a faster tier "
                     f"(local NVMe cache, more bandwidth) will.")
    else:
        lines.append(f"The loader is the bottleneck: the best one reaches {100 * (b['efficiency'] or 0):.0f}% of the "
                     f"{ceil:.2f} GB/s this storage delivered.")
    slowest = min(ok, key=lambda k: ok[k]["gbps"])
    if slowest != best:
        lines.append(f"Slowest here: {slowest} ({ok[slowest]['gbps']:.2f} GB/s), {b['gbps'] / ok[slowest]['gbps']:.1f}x "
                     f"slower than {best}.")
    if not prefetch_ok and any(ok[k]["loader"] == "safetensors-prefetch" for k in ok):
        lines.append(f"Prefetch was not recommended: the full checkpoint ({model / 2**30:.1f} GiB) does not fit in "
                     f"90% of the page cache available here ({cache_budget / 2**30:.1f} GiB), so prefetched data "
                     f"would be evicted before it is read (vLLM applies the same rule).")
    for k in oom:
        lines.append(f"Memory: {k} was OOM-killed under the {limit / 2**30:.1f} GiB {limit_name} while loading one "
                     f"shard, so it cannot load the full model here.")
    over = [k for k in ok if k not in fits and (prefetch_ok or ok[k]["loader"] != "safetensors-prefetch")]
    if over:
        lines.append("Memory: " + ", ".join(f"{k} ({total[k] / 2**30:.1f} GiB)" for k in over)
                     + f" would need more than 90% of the {limit / 2**30:.1f} GiB {limit_name} for this model "
                       f"and risk{'s' if len(over) == 1 else ''} an OOM kill mid-load.")
    lines.append(f"Host RAM to load the full model{f' on all {W} workers' if W > 1 else ''}: " + ", ".join(
        f"{k} {total[k] / 2**30:.1f} GiB" + (" incl. page cache" if total[k] > need[k] else "")
        for k in sorted(ok, key=lambda k: total[k]))
        + f" (your {limit_name}: {limit / 2**30:.1f} GiB).")
    if b["loader"] == "runai-streamer" and info.get("tensors", 0) >= 10_000 \
            and info.get("median_tensor_bytes", 1 << 30) < 4 << 20:
        lines.append(f"This checkpoint has {info['tensors']:,} tensors, mostly small (median "
                     f"{info['median_tensor_bytes'] / 2**20:.1f} MiB), as MoE experts are. Run:ai delivers tensors in "
                     f"the order they arrive, and vLLM's MoE weight loading then spends extra time per tensor "
                     f"(2.9x slower than the default on Qwen3-Next-80B, model-streamer#225). If the server takes "
                     f"much longer than the expected time above, use --safetensors-load-strategy prefetch instead.")
    if W == 1 and (b["anon_multiple"] > 0.5 or b["opts"].get("memory_limit")):
        lines.append("If your server starts several loading processes on this node (for example one per GPU with "
                     "tensor parallelism), rerun with --workers N: this loader holds its memory in every process.")
    if any(not v.get("cache_ok", True) for v in ok.values()):
        lines.append("Warning: the page cache could not be confirmed cold before every trial (no permission to "
                     "drop it), so the numbers may be optimistic. Run as root, or on a freshly started node.")
    if host["fpr_active"]:
        lines.append("This VM returns freed memory to its hypervisor (free page reporting), which makes loaders that "
                     "copy into new memory slower. wload measured that cost into the numbers above."
                     + (" For Run:ai Model Streamer, RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS=1 was tested and is "
                        "included above." if any("no_register" in k for k in ok) else ""))
    if "madvise" in host.get("thp", "").split("[")[-1][:8] and b["anon_multiple"] > 0.5:
        lines.append("Transparent huge pages are in 'madvise' mode; the chosen loader copies into new memory, and on "
                     "the reference host setting THP to 'always' cut its page faults ~200x and load time up to 24%.")
    if host["fs"] in ("fuseblk", "fuse") or host["fs"].startswith("fuse"):
        lines.append(f"The checkpoint is on a FUSE mount (readahead {host['read_ahead_kb']} KiB). On object-store FUSE "
                     f"mounts, mmap-based loading is latency-bound; parallel loaders keep many requests in flight.")
    return lines, best


def fix_block(model_dir, info, host, m, best):
    """Ready-to-paste settings for the recommended loader."""
    t = m["trials"][best]
    env = []
    args = list(VLLM_ARGS.get(t["loader"], []))
    vs = host.get("vllm")
    if t["loader"] == "safetensors" and vs is not None and "lazy" not in vs["strategies"]:
        args = ["--load-format", "safetensors"]  # older vLLM: lazy mmap is the only behavior
    extra = {}
    if t["opts"].get("concurrency"):
        extra["concurrency"] = t["opts"]["concurrency"]
    if extra:
        args += ["--model-loader-extra-config", "'" + json.dumps(extra) + "'"]
    if t["opts"].get("no_register_buffers"):
        env.append("export RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS=1")
    if t["opts"].get("memory_limit"):
        env.append(f"export RUNAI_STREAMER_MEMORY_LIMIT={t['opts']['memory_limit']}")
    W = m.get("workers", 1)
    need = total_bytes(t, info["bytes"], W)
    gib = max(1, int(-(-need * 1.15 // 2**30)))  # 15% headroom, rounded up
    out = env + [f"vllm serve {model_dir} " + " ".join(args)]
    k8s_env = [ln.split(" ", 1)[1].split("=", 1) for ln in env]
    out.append("# Kubernetes container spec:")
    out.append("#   args: [" + ", ".join(json.dumps(a.strip("'")) for a in args) + "]")
    if k8s_env:
        out.append("#   env: [" + ", ".join(f'{{name: {k}, value: "{v}"}}' for k, v in k8s_env) + "]")
    out.append(f"#   resources.limits.memory: at least {gib}Gi for loading"
               + (" (keeps the checkpoint in page cache; with less, prefetch slows down)"
                  if t["loader"] == "safetensors-prefetch" else "")
               + ", plus your server's own needs")
    if W > 1 and t["loader"] == "runai-streamer":
        out.append("# Run:ai can also split reads across GPUs: add \"distributed\": true to --model-loader-extra-config.")
    if t["loader"] != "safetensors" and t["anon_multiple"] > 0.5:
        out.append("# Avoid --safetensors-load-strategy eager in tight containers: it reads whole files into RAM.")
    return out


def run(model_dir, reps=2, as_json=None, log=print, workers=None):
    import time
    t_start = time.perf_counter()
    log(f"wload doctor: {model_dir}\n")
    info = read_headers(model_dir)
    host = inspect_host(model_dir)
    log(f"Checkpoint: {info['bytes'] / 2**30:.1f} GiB in {info['files']} files, {info['tensors']:,} tensors "
        f"(median {info['median_tensor_bytes'] / 2**20:.1f} MiB), dtypes {info['dtypes']}")
    gpus = visible_gpus()
    auto = workers is None
    workers = workers or max(1, gpus)
    lim = host["container_limit"]
    log(f"Host: {host['cpus']} CPUs, {host['mem_bytes'] / 2**30:.1f} GiB RAM"
        + (f", container limit {lim / 2**30:.1f} GiB" if lim else "")
        + f", file system {host['fs']}, THP {host.get('thp', '?').split('[')[-1].split(']')[0]}, "
        f"free page reporting {'on' if host['fpr_active'] else 'off'}, first-touch {host['first_touch_gbps']} GB/s"
        + (f"\nvLLM{'' if host['vllm']['version'] == '?' else ' ' + host['vllm']['version']} installed: "
           f"recommending only load options it supports."
           if host.get("vllm") else "")
        + (f"\nWorkers: {workers} processes load the checkpoint at once"
           + (" (one per visible GPU; override with --workers)" if auto else "")
           + ", as tensor-parallel ranks do; times are the slowest, memory the total." if workers > 1 else "") + "\n")
    log("Measuring (cold cache, one shard):")
    m = measure(model_dir, info, host, reps=reps, log=log, workers=workers)
    lines, best = advise(info, host, m)
    log("\nRecommendation:")
    for l in lines:
        log(f"  - {l}")
    fix = fix_block(model_dir, info, host, m, best) if best else []
    if fix:
        log("\nRun this:")
        for l in fix:
            log(f"  {l}")
    log(f"\n{SCOPE}")
    log(f"(doctor took {time.perf_counter() - t_start:.0f} s)")
    if as_json:
        with open(as_json, "w") as f:
            json.dump({"checkpoint": info, "host": host, "measurement": m, "advice": lines, "best": best,
                       "fix": fix, "scope": SCOPE}, f, indent=1)
    return {"checkpoint": info, "host": host, "measurement": m, "advice": lines, "best": best, "fix": fix}
