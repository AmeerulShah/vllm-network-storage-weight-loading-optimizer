"""wload command line."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__


def _csv(s):
    return [x for x in s.split(",") if x]


def _opts(items):
    out = {}
    for it in items or []:
        loader, kv = it.split(":", 1)
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except ValueError:
            pass
        out.setdefault(loader, {})[k] = v
    return out


def main(argv=None):
    from .loaders import LOADERS
    from .storage import PROFILES
    from .workloads import REGISTRY, get

    ap = argparse.ArgumentParser(prog="wload", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list workloads, loaders and storage profiles")

    m = sub.add_parser("make", help="generate a workload checkpoint")
    m.add_argument("workloads", type=_csv)
    m.add_argument("--data", required=True)
    m.add_argument("--formats", type=_csv, default=["safetensors"],
                   help="also build: torch-bin, tensorizer")

    r = sub.add_parser("run", help="run the benchmark matrix")
    r.add_argument("--workloads", type=_csv, default=["qwen3-0.6b"])
    r.add_argument("--loaders", type=_csv, default=["all"])
    r.add_argument("--profiles", type=_csv, default=["local"])
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--data", required=True, help="directory holding the checkpoints "
                   "(put it on the storage you want to measure)")
    r.add_argument("--out", default="results/results.jsonl")
    r.add_argument("--mnt", default=None, help="mountpoint for emulated profiles")
    r.add_argument("--opt", action="append", help="tuned division knob, e.g. runai-streamer:concurrency=32")
    r.add_argument("--timeout", type=int, default=900)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--no-verify", action="store_true")
    r.add_argument("--no-ceiling", action="store_true")

    dr = sub.add_parser("doctor", help="diagnose loading for your checkpoint, storage and host, and recommend a loader")
    dr.add_argument("model_dir", help="directory with the model's .safetensors files")
    dr.add_argument("--reps", type=int, default=2)
    dr.add_argument("--json", default=None, help="also write the full diagnosis as JSON")
    dr.add_argument("--workers", type=int, default=None,
                    help="processes that load the model at once on this node, e.g. the tensor-parallel size "
                         "(default: one per visible GPU)")

    k = sub.add_parser("k8s", help="print a Kubernetes Job that runs doctor next to your vLLM deployment")
    k.add_argument("--image", required=True, help="the image your vLLM deployment runs, e.g. vllm/vllm-openai:v0.23.0")
    k.add_argument("--pvc", required=True, help="PersistentVolumeClaim holding the model")
    k.add_argument("--model-path", required=True, help="model directory, absolute or relative to --mount-path")
    k.add_argument("--mount-path", default="/models")
    k.add_argument("--memory", required=True, help="the deployment's memory limit, e.g. 64Gi")
    k.add_argument("--workers", type=int, default=1, help="the deployment's tensor-parallel size")
    k.add_argument("--cpu", default="8")
    k.add_argument("--name", default="wload-doctor")
    k.add_argument("--namespace", default=None)
    k.add_argument("--node-selector", action="append", default=[],
                   help="key=value, to run on the same node type as the deployment")

    f = sub.add_parser("fit", help="smallest container memory limit each loader can load a model in")
    f.add_argument("--workload", default="qwen3-0.6b")
    f.add_argument("--loaders", type=_csv, default=["all"])
    f.add_argument("--data", required=True)
    f.add_argument("--out", default="results/fit.jsonl")
    f.add_argument("--limits", type=_csv, default=None, help="explicit limits to try, in GiB, e.g. 1,1.5,2,2.5")

    rp = sub.add_parser("report", help="summarize results into tables, figures and a leaderboard")
    rp.add_argument("results", nargs="+")
    rp.add_argument("--out", default="report")

    a = ap.parse_args(argv)

    if a.cmd == "list":
        print("Workloads:")
        for w in REGISTRY.values():
            s = w.summary()
            print(f"  {w.name:24s} {s['bytes'] / 2**30:6.2f} GiB {s['tensors']:6d} tensors  {w.description}")
        print("\nLoaders:")
        for k, v in LOADERS.items():
            print(f"  {k:22s} {v['desc']}")
        print("\nStorage profiles:")
        for k, v in PROFILES.items():
            print(f"  {k:12s} {v.note}")
        return 0

    if a.cmd == "make":
        from . import make
        for wn in a.workloads:
            d = os.path.join(a.data, wn)
            make.write(get(wn), d)
            for f in a.formats:
                if f != "safetensors":
                    make.convert(d, f)
            print(f"{wn}: {d}")
        return 0

    if a.cmd == "run":
        from . import runner
        loaders = list(LOADERS) if a.loaders == ["all"] else a.loaders
        for l in loaders:
            if l not in LOADERS:
                sys.exit(f"unknown loader {l!r}")
        runner.run(a.workloads, loaders, a.profiles, a.reps, a.data, a.out, mnt_root=a.mnt,
                   opts=_opts(a.opt), seed=a.seed, timeout=a.timeout, verify=not a.no_verify,
                   ceiling=not a.no_ceiling)
        return 0

    if a.cmd == "k8s":
        from . import k8s
        sel = dict(kv.split("=", 1) for kv in a.node_selector)
        print(k8s.render(image=a.image, pvc=a.pvc, model_path=a.model_path, mount_path=a.mount_path,
                         memory=a.memory, workers=a.workers, cpu=a.cpu, name=a.name, namespace=a.namespace,
                         node_selector=sel), end="")
        return
    if a.cmd == "doctor":
        from . import doctor
        doctor.run(a.model_dir, reps=a.reps, as_json=a.json, workers=a.workers)
        return 0

    if a.cmd == "fit":
        from . import fit as fitmod
        loaders = [l for l in LOADERS if LOADERS[l]["fmt"] == "safetensors"] if a.loaders == ["all"] else a.loaders
        res = fitmod.fit(a.workload, loaders, a.data, a.out,
                         limits_gib=[float(x) for x in a.limits] if a.limits else None)
        print("\nSmallest memory limit that loaded and verified (cold cache, page cache charged):")
        for r in sorted(res, key=lambda r: r["min_limit_bytes"] or 1 << 62):
            lim = f"{r['min_limit_bytes'] / 2**30:.2f} GiB ({r['min_multiple']}x model)" if r["min_limit_bytes"] else "did not fit in the tested range"
            print(f"  {r['loader']:22s} {lim}")
        return 0

    if a.cmd == "report":
        from . import report
        report.build(a.results, a.out)
        return 0


if __name__ == "__main__":
    sys.exit(main())
