"""One measured load, in a fresh process. Prints a JSON result on stdout.

Timed region: from the loader call until every tensor is resident and has
been touched once (one byte per 4 KiB page). Checksums are verified after
the timed region.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import resource
import sys
import threading
import time


def _status():
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS", "RssAnon", "RssFile")):
                k, v = line.split(":")
                out[k] = int(v.split()[0]) * 1024
    return out


def _io():
    out = {}
    try:
        with open("/proc/self/io") as f:
            for line in f:
                k, v = line.split(":")
                out[k] = int(v)
    except OSError:
        pass
    return out


class Sampler(threading.Thread):
    def __init__(self, period=0.01):
        super().__init__(daemon=True)
        self.period, self.stop_ev = period, threading.Event()
        self.peak = {"VmRSS": 0, "RssAnon": 0, "RssFile": 0}
        self.timeline = []
        self.t0 = time.perf_counter()

    def run(self):
        while not self.stop_ev.is_set():
            s = _status()
            for k in self.peak:
                self.peak[k] = max(self.peak[k], s.get(k, 0))
            self.timeline.append((round(time.perf_counter() - self.t0, 3), s.get("RssAnon", 0), s.get("RssFile", 0)))
            time.sleep(self.period)


def touch(tensors) -> int:
    import torch
    acc = 0
    for t in tensors.values():
        u = t.reshape(-1).view(torch.uint8)
        acc += int(torch.sum(u[::4096], dtype=torch.int64))
    return acc


def verify(tensors, manifest) -> dict:
    import torch
    import xxhash
    exp = manifest["tensors"]
    bad, missing = [], sorted(set(exp) - set(tensors))
    extra = sorted(set(tensors) - set(exp))
    for k, t in tensors.items():
        if k not in exp:
            continue
        e = exp[k]
        if list(t.shape) != e["shape"]:
            bad.append((k, "shape"))
            continue
        b = t.contiguous().reshape(-1).view(torch.uint8).numpy()
        if xxhash.xxh64(memoryview(b)).hexdigest() != e["xxh64"]:
            bad.append((k, "checksum"))
    return {"ok": not (bad or missing or extra), "bad": bad[:5], "n_bad": len(bad),
            "missing": len(missing), "extra": len(extra)}


def consume_stream(it, manifest) -> dict:
    """Checksum each streamed tensor against the manifest, keeping nothing."""
    import torch
    import xxhash
    exp = manifest["tensors"]
    seen, bad = set(), []
    for k, t in it:
        e = exp.get(k)
        if not exp:  # nothing to verify against (doctor trials): touch like the resident path
            u = t.reshape(-1).view(torch.uint8)
            int(torch.sum(u[::4096], dtype=torch.int64))
        elif e is None or list(t.shape) != e["shape"]:
            bad.append((k, "shape"))
        else:
            b = t.contiguous().reshape(-1).view(torch.uint8).numpy()
            if xxhash.xxh64(memoryview(b)).hexdigest() != e["xxh64"]:
                bad.append((k, "checksum"))
        seen.add(k)
        del t
    missing = len(set(exp) - seen)
    if not exp:
        return {"ok": None, "count": len(seen)}
    return {"ok": not (bad or missing), "bad": bad[:5], "n_bad": len(bad), "missing": missing, "extra": 0,
            "count": len(seen)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--loader", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--opts", default="{}")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args(argv)

    from .loaders import LOADERS, version_of
    spec = LOADERS[a.loader]
    opts = {**spec.get("fixed", {}), **json.loads(a.opts)}

    t_imp = time.perf_counter()
    importlib.import_module(spec["pkg"])
    import torch  # noqa: F401  (imported before timing for every loader)
    import_s = time.perf_counter() - t_imp
    with open(os.path.join(a.dir, "wload-manifest.json")) as f:
        manifest = json.load(f)

    base_file = os.environ.get("WLOAD_BASE_FILE")
    if base_file:  # lets a caller that stops this load early subtract the runtime's own memory
        with open(base_file, "w") as f:
            f.write(str(_status().get("RssAnon", 0)))
    smp = Sampler()
    io0, ru0 = _io(), resource.getrusage(resource.RUSAGE_SELF)
    base = _status()
    smp.start()
    t0 = time.perf_counter()
    err = None
    streamed = None
    try:
        tensors = spec["fn"](a.dir, opts)
        if opts.get("stream"):
            # Streaming consumption, as in a serving engine: each tensor is checked
            # and released before the next arrives (vLLM copies it to the GPU).
            streamed = consume_stream(tensors, manifest)
            tensors = {}
        t_load = time.perf_counter()
        touch(tensors)
    except Exception as e:  # unsupported dtype, missing format, crash in library
        err = f"{type(e).__name__}: {e}"[:400]
        tensors = {}
        t_load = time.perf_counter()
    t1 = time.perf_counter()
    smp.stop_ev.set()
    smp.join()
    io1, ru1 = _io(), resource.getrusage(resource.RUSAGE_SELF)

    res = {
        "loader": a.loader, "loader_version": version_of(spec["pkg"]), "opts": opts,
        "error": err,
        "seconds": t1 - t0, "seconds_loader_call": t_load - t0, "seconds_touch": t1 - t_load,
        "import_seconds": import_s,
        "bytes_expected": manifest["workload"]["bytes"],
        "tensors_loaded": streamed["count"] if streamed else len(tensors),
        "streamed": bool(streamed),
        "cpu_user_s": ru1.ru_utime - ru0.ru_utime, "cpu_sys_s": ru1.ru_stime - ru0.ru_stime,
        "major_faults": ru1.ru_majflt - ru0.ru_majflt, "minor_faults": ru1.ru_minflt - ru0.ru_minflt,
        "read_bytes": io1.get("read_bytes", 0) - io0.get("read_bytes", 0),
        "rchar": io1.get("rchar", 0) - io0.get("rchar", 0),
        "peak_rss": smp.peak["VmRSS"], "peak_rss_anon": smp.peak["RssAnon"],
        "peak_rss_file": smp.peak["RssFile"], "base_rss_anon": base.get("RssAnon", 0),
        "maxrss_kernel": ru1.ru_maxrss * 1024,
        "rss_timeline": smp.timeline[:: max(1, len(smp.timeline) // 200)],
    }
    if streamed is not None:
        res["verify"] = streamed  # always verified inline, inside the timed region
    elif not err and not a.no_verify:
        res["verify"] = verify(tensors, manifest)
    json.dump(res, sys.stdout)


if __name__ == "__main__":
    main()
