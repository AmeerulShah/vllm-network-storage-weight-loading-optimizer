"""Compare the same matrix on two host memory regimes.

Usage: python experiments/compare_env.py results/A-real-local.jsonl results/env-microvm-fpr/A-real-local.jsonl
Prints, per loader and profile, the median over workloads of (time on regime B / time on regime A).
"""
import statistics as st
import sys
from collections import defaultdict

from vllm_network_storage_weight_loading_optimizer.report import aggregate, load

a_rows, b_rows = load([sys.argv[1]]), load([sys.argv[2]])
A = {(x["workload"], x["profile"], x["loader"]): x for x in aggregate(a_rows) if x.get("median_s")}
B = {(x["workload"], x["profile"], x["loader"]): x for x in aggregate(b_rows) if x.get("median_s")}
ft_a = st.median(r["env"].get("first_touch_gbps", 0) or 0 for r in a_rows)
print("# Host memory regime comparison (generated)\n")
print(f"Regime A: {sys.argv[1]} (free page reporting off; first-touch calibration median {ft_a:.1f} GB/s)")
print(f"Regime B: {sys.argv[2]} (free page reporting on: freed memory is returned to the hypervisor)\n")
for prof in ("local", "warm"):
    ratios, rank_a, rank_b = defaultdict(list), defaultdict(list), defaultdict(list)
    wls = sorted({k[0] for k in A if k[1] == prof} & {k[0] for k in B if k[1] == prof})
    for w in wls:
        lds = [l for (ww, p, l) in A if ww == w and p == prof and (w, prof, l) in B]
        for l in lds:
            ratios[l].append(B[(w, prof, l)]["median_s"] / A[(w, prof, l)]["median_s"])
        for rank, (l, _) in enumerate(sorted(((l, A[(w, prof, l)]["median_s"]) for l in lds), key=lambda t: t[1])):
            rank_a[l].append(rank + 1)
        for rank, (l, _) in enumerate(sorted(((l, B[(w, prof, l)]["median_s"]) for l in lds), key=lambda t: t[1])):
            rank_b[l].append(rank + 1)
    if not ratios:
        continue
    print(f"## Profile `{prof}` ({len(wls)} workloads)\n")
    print("| loader | time B / time A (median, range) | median rank A | median rank B | extra RAM (A) |")
    print("|---|---:|---:|---:|---:|")
    for l, v in sorted(ratios.items(), key=lambda kv: st.median(kv[1])):
        mem = st.median(A[(w, prof, l)]["anon_multiple"] for w in wls if (w, prof, l) in A)
        print(f"| {l} | {st.median(v):.2f}x ({min(v):.2f}-{max(v):.2f}) | {st.median(rank_a[l]):g} | "
              f"{st.median(rank_b[l]):g} | {mem:.2f}x |")
    print()
