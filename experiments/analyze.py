"""Compute every number quoted in the README and findings from the result files.

Usage: python experiments/analyze.py results/*.jsonl > results/NUMBERS.md
"""
import statistics as st
import sys
from collections import defaultdict

from vllm_network_storage_weight_loading_optimizer.report import aggregate, load, _wl_key, _lat_ms

import os
paths = [p for p in sys.argv[1:] if not os.path.basename(p)[:2] in ("F-", "G-", "H-")]
extra = {os.path.basename(p)[0]: p for p in sys.argv[1:] if os.path.basename(p)[:2] in ("F-", "G-", "H-")}
rows = load(paths)
aggs = [a for a in aggregate(rows) if a["division"] == "default"]
A = {(a["workload"], a["profile"], a["loader"]): a for a in aggs}
REAL = ["qwen3-0.6b", "llama3.2-1b", "llama3.1-70b-L1", "qwen3-30b-a3b-L2", "deepseek-v3-fp8-L1E48"]
out = []
p = out.append

p("# Generated numbers (do not edit by hand)\n")
p(f"Runs: {len(rows)}; successful: {sum(1 for r in rows if not r.get('error'))}; "
  f"checksum failures: {sum(1 for r in rows if not r.get('error') and not r.get('verify', {}).get('ok', True))}; "
  f"cache-state violations: {sum(1 for r in rows if r.get('cache') and not r['cache'].get('ok', True))}\n")

# 1. Host memory
p("## Extra private host memory (local, real workloads): multiple of model size\n")
p("| loader | median | max | worst workload |\n|---|---:|---:|---|")
mem = defaultdict(list)
for (w, prof, l), a in A.items():
    if prof == "local" and w in REAL and a.get("median_s"):
        mem[l].append((a["anon_multiple"], w, a["extra_anon_bytes"]))
for l, v in sorted(mem.items(), key=lambda kv: st.median(x[0] for x in kv[1])):
    mx = max(v)
    p(f"| {l} | {st.median(x[0] for x in v):.2f}x | {mx[0]:.2f}x | {mx[1]} ({mx[2] / 2**30:.2f} GiB extra) |")

# 2. Speed on real workloads
for prof in ("local", "warm"):
    p(f"\n## Median seconds and efficiency, profile `{prof}`\n")
    lds = sorted({l for (w, pr, l) in A if pr == prof and w in REAL})
    p("| workload | ceiling GB/s | " + " | ".join(lds) + " |\n|---|---:|" + "---:|" * len(lds))
    for w in REAL:
        if (w, prof, "safetensors") not in A:
            continue
        c = A[(w, prof, "safetensors")].get("ceiling_gbps")
        cells = []
        for l in lds:
            a = A.get((w, prof, l))
            if not a or not a.get("median_s"):
                cells.append("fail" if a and a["errors"] else "")
                continue
            e = f" ({100 * a['efficiency']:.0f}%)" if a.get("efficiency") else ""
            cells.append(f"{a['median_s']:.2f}{e}")
        p(f"| {w} | {c:.2f} | " + " | ".join(cells) + " |" if c else f"| {w} | | " + " | ".join(cells) + " |")
    # relative to safetensors
    rel = defaultdict(list)
    for w in REAL:
        base = A.get((w, prof, "safetensors"))
        for l in lds:
            a = A.get((w, prof, l))
            if base and a and a.get("median_s") and base.get("median_s"):
                rel[l].append(a["median_s"] / base["median_s"])
    p("\nTime relative to `safetensors` (median over workloads, range):\n")
    for l, v in sorted(rel.items(), key=lambda kv: st.median(kv[1])):
        p(f"- {l}: {st.median(v):.2f}x (range {min(v):.2f}x to {max(v):.2f}x)")

# 3. Tensor-size sweep: per-tensor cost
p("\n## Tensor-size sweep (1 GiB total)\n")
for prof in ("local", "warm"):
    sw = sorted({w for (w, pr, l) in A if w.startswith("sweep") and pr == prof}, key=_wl_key)
    if not sw:
        continue
    lds = sorted({l for (w, pr, l) in A if w in sw and pr == prof})
    p(f"\nProfile `{prof}`: GB/s by tensor size\n")
    p("| loader | " + " | ".join(w.split('-')[1] for w in sw) + " | per-tensor cost (us, fit) | 64KiB vs best |")
    p("|---|" + "---:|" * (len(sw) + 2))
    for l in lds:
        pts = [(len_n, A[(w, prof, l)]["median_s"]) for w in sw
               for len_n in [(1 << 30) // _wl_key(w)[1]] if A.get((w, prof, l), {}).get("median_s")]
        g = [f"{A[(w, prof, l)]['gbps']:.2f}" if A.get((w, prof, l), {}).get("median_s") else "" for w in sw]
        slope = ""
        if len(pts) >= 3:
            xs, ys = zip(*pts)
            mx, my = st.mean(xs), st.mean(ys)
            b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
            slope = f"{b * 1e6:.1f}"
        gb = [A[(w, prof, l)]["gbps"] for w in sw if A.get((w, prof, l), {}).get("median_s")]
        ratio = f"{gb[0] / max(gb):.2f}x" if gb and sw[0] == "sweep-64KiB" and A.get((sw[0], prof, l), {}).get("median_s") else ""
        p(f"| {l} | " + " | ".join(g) + f" | {slope} | {ratio} |")

# 4. Latency sensitivity
p("\n## Emulated latency sweep (300 MB/s)\n")
net = defaultdict(dict)
for (w, prof, l), a in A.items():
    if prof.startswith("net:") and a.get("median_s"):
        net[(w, l)][_lat_ms(prof.split(":")[1])] = a
if net:
    p("| workload | loader | 0.25 ms | 1 ms | 4 ms | 4 ms / 0.25 ms | CPU-bound at any point |")
    p("|---|---|---:|---:|---:|---:|---|")
    for (w, l), d in sorted(net.items()):
        cells = [f"{d[k]['median_s']:.2f}" if k in d else "" for k in (0.25, 1.0, 4.0)]
        r = f"{d[4.0]['median_s'] / d[0.25]['median_s']:.2f}x" if 4.0 in d and 0.25 in d else ""
        cb = "yes" if any(x["cpu_bound"] for x in d.values()) else "no"
        p(f"| {w} | {l} | " + " | ".join(cells) + f" | {r} | {cb} |")

# 5. Linearity
p("\n## Truncation linearity (local)\n")
fam = {"qwen3-30b-a3b": [1, 2, 3], "llama3.1-70b": [1, 2]}
for f, ks in fam.items():
    for l in sorted({l for (w, pr, l) in A if w.startswith(f + "-L") and pr == "local"}):
        pts = [(k, A[(f"{f}-L{k}", "local", l)]["median_s"]) for k in ks
               if A.get((f"{f}-L{k}", "local", l), {}).get("median_s")]
        if len(pts) < 2:
            continue
        xs, ys = zip(*pts)
        mx, my = st.mean(xs), st.mean(ys)
        b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
        a0 = my - b * mx
        ss = sum((y - (a0 + b * x)) ** 2 for x, y in pts)
        tot = sum((y - my) ** 2 for y in ys) or 1e-12
        p(f"- {f} / {l}: {', '.join(f'L{x}={y:.2f}s' for x, y in pts)}; slope {b:.2f} s/layer, "
          f"intercept {a0:.2f} s, R^2 {1 - ss / tot:.3f}")

# 6. Run:ai I/O strategies (tuned division) and microVM mechanism
def strategy_table(path, title, base):
    if not path or not os.path.exists(path):
        return
    tag = {}
    for a in aggregate(load([path])):
        if a.get("median_s"):
            tag[(a["workload"], a["loader"])] = a
    p(f"\n## {title}\n")
    names = sorted({l for (_, l) in tag})
    wls = sorted({w for (w, _) in tag})
    p("| workload | " + " | ".join(names) + " |\n|---|" + "---:|" * len(names))
    for w in wls:
        p(f"| {w} | " + " | ".join(f"{tag[(w, n)]['median_s']:.2f} s (CPU {tag[(w, n)]['cpu_core_s']:.1f} s)"
                                   if (w, n) in tag else "" for n in names) + " |")
    if base:
        p("\nFor reference, default division on the same host: " + "; ".join(
            f"{w}: runai-streamer {base[(w, 'local', 'runai-streamer')]['median_s']:.2f} s"
            for w in wls if (w, "local", "runai-streamer") in base))


strategy_table(extra.get("F"), "Run:ai Model Streamer I/O strategies (tuned division, cold local, reporting off)", A)
strategy_table(extra.get("H"), "microVM regime (free page reporting on): mechanism check", None)

# 7. Transparent huge pages
if extra.get("G"):
    G = {(a["workload"], a["loader"]): a for a in aggregate(load([extra["G"]])) if a.get("median_s")}
    grows = load([extra["G"]])
    p("\n## Transparent huge pages = always (cold local), vs default `madvise`\n")
    p("| workload | loader | THP madvise (s) | THP always (s) | ratio | minor faults madvise -> always |")
    p("|---|---|---:|---:|---:|---|")
    mf = defaultdict(list)
    for r in rows:
        if r["profile"]["name"] == "local" and not r.get("error"):
            mf[(r["workload"], r["loader"], "base")].append(r["minor_faults"])
    for r in grows:
        if not r.get("error"):
            mf[(r["workload"], r["loader"], "thp")].append(r["minor_faults"])
    for (w, l), g in sorted(G.items()):
        b = A.get((w, "local", l))
        if not b or not b.get("median_s"):
            continue
        p(f"| {w} | {l} | {b['median_s']:.2f} | {g['median_s']:.2f} | {g['median_s'] / b['median_s']:.2f}x | "
          f"{int(st.median(mf[(w, l, 'base')]))} -> {int(st.median(mf[(w, l, 'thp')]))} |")

# 8. Failures
p("\n## Failures\n")
for a in aggs:
    if a["errors"]:
        p(f"- {a['loader']} / {a['workload']} / {a['profile']}: {a['runs'] - a['ok_runs']} of {a['runs']} failed: {a['errors'][0]}")

print("\n".join(out))
