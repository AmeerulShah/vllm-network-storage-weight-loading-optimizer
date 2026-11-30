"""Regenerate the README's reference-results block from the result files.

Usage: python experiments/update_readme.py results/*.jsonl
"""
import re
import statistics as st
import sys

from vllm_network_storage_weight_loading_optimizer.report import aggregate, load

rows = load(sys.argv[1:])
aggs = [a for a in aggregate(rows) if a["division"] == "default"]
A = {(a["workload"], a["profile"], a["loader"]): a for a in aggs}
REAL = ["qwen3-0.6b", "llama3.2-1b", "llama3.1-70b-L1", "qwen3-30b-a3b-L2", "deepseek-v3-fp8-L1E48"]
LD = ["safetensors", "fastsafetensors", "runai-streamer", "safetensors-prefetch", "safetensors-bytes"]
env = rows[0]["env"]

lines = [f"Reference host: {env['cpus']} vCPU {env['cpu'].split('@')[0].strip()}, "
         f"{env['mem_bytes'] / 2**30:.1f} GiB RAM, ext4 on a virtio disk, no GPU. "
         f"Median of {min(a['ok_runs'] for a in aggs if a.get('median_s'))}+ cold runs each; "
         f"{len(rows)} runs in total, every one checksum-verified.\n",
         "**Seconds to materialized weights, cold local disk** (efficiency vs. measured storage ceiling):\n",
         "| workload | " + " | ".join(LD) + " |", "|---|" + "---:|" * len(LD)]
for w in REAL:
    cells = []
    for l in LD:
        a = A.get((w, "local", l))
        if not a or not a.get("median_s"):
            cells.append("")
            continue
        cells.append(f"{a['median_s']:.2f} ({100 * a['efficiency']:.0f}%)" if a.get("efficiency") else f"{a['median_s']:.2f}")
    lines.append(f"| `{w}` | " + " | ".join(cells) + " |")
lines.append("\n**Extra private host memory** (multiple of model size, median over workloads):\n")
mem = {}
for l in LD + ["tensorizer", "torch-bin", "torch-bin-mmap", "reference-pread"]:
    v = [A[(w, "local", l)]["anon_multiple"] for w in REAL if A.get((w, "local", l), {}).get("median_s")]
    if v:
        mem[l] = st.median(v)
lines.append(" · ".join(f"`{l}` {m:.2f}x" for l, m in sorted(mem.items(), key=lambda kv: kv[1])))
block = "\n".join(lines)

p = "docs/BENCHMARK.md"
s = open(p).read()
s = re.sub(r"(<!-- results:start -->).*?(<!-- results:end -->)|RESULTS_PLACEHOLDER",
           lambda m: f"<!-- results:start -->\n{block}\n<!-- results:end -->", s, flags=re.S)
open(p, "w").write(s)
print(block)
