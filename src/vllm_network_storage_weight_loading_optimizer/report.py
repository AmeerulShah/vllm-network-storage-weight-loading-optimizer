"""Summarize result files into tables, figures, a leaderboard page and summary.json."""
from __future__ import annotations

import html
import json
import math
import os
import random
import statistics as st
from collections import defaultdict

# Fixed loader -> color mapping (color follows the loader in every figure).
COLORS = {
    "safetensors": "#2a78d6", "safetensors-prefetch": "#eb6834", "safetensors-bytes": "#1baf7a",
    "runai-streamer": "#eda100", "fastsafetensors": "#e87ba4", "reference-pread": "#008300",
    "tensorizer": "#6250d6", "torch-bin": "#e34948", "torch-bin-mmap": "#e34948",
}
HATCH = {"torch-bin-mmap": "//"}
ORDER = list(COLORS)


CEILINGS = {}


def load(paths):
    """Load result files; also pick up a ceilings.json next to them, if present."""
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
        c = os.path.join(os.path.dirname(os.path.abspath(p)), "ceilings.json")
        if os.path.exists(c):
            with open(c) as f:
                CEILINGS.update(json.load(f))
    return rows


def _boot_ci(xs, n=2000, seed=0):
    if len(xs) < 3:
        return (min(xs), max(xs))
    rng = random.Random(seed)
    meds = sorted(st.median(rng.choices(xs, k=len(xs))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def _q(xs, q):
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def aggregate(rows):
    g = defaultdict(list)
    for r in rows:
        name = r["loader"]
        if r.get("division") == "tuned" and r.get("opts_requested"):
            name += "[" + ",".join(f"{k}={v}" for k, v in sorted(r["opts_requested"].items())) + "]"
        g[(r["workload"], r["profile"]["name"], name, r.get("division", "default"))].append(r)
    out = []
    for (wl, prof, loader, div), rs in g.items():
        ok = [r for r in rs if not r.get("error") and r.get("verify", {}).get("ok", True)]
        errs = sorted({r["error"][:160] for r in rs if r.get("error")})
        bad_verify = sum(1 for r in rs if not r.get("error") and not r.get("verify", {}).get("ok", True))
        bad_cache = sum(1 for r in rs if r.get("cache") and not r["cache"].get("ok", True))
        rec = {"workload": wl, "profile": prof, "loader": loader, "division": div,
               "runs": len(rs), "ok_runs": len(ok), "errors": errs, "verify_failures": bad_verify,
               "cache_violations": bad_cache, "loader_version": rs[0].get("loader_version"),
               "bytes": rs[0].get("workload_summary", {}).get("bytes")}
        if ok:
            secs = [r["seconds"] for r in ok]
            med = st.median(secs)
            lo, hi = _boot_ci(secs)
            b = rec["bytes"]
            cpus = ok[0]["env"]["cpus"]
            cpu = st.median([r["cpu_user_s"] + r["cpu_sys_s"] for r in ok])
            emu = st.median([r.get("emulator_cpu_s", 0) for r in ok])
            extra = st.median([max(0, r["peak_rss_anon"] - r["base_rss_anon"]) for r in ok])
            ceil = ok[0].get("ceiling") or {}
            over = CEILINGS.get(f"{prof}|{wl}")
            if over and over.get("gbps", 0) > ceil.get("gbps", 0):
                ceil = over
            rec.update({
                "median_s": med, "iqr_s": [_q(secs, .25), _q(secs, .75)], "ci95_s": [lo, hi],
                "gbps": b / med / 1e9,
                "efficiency": (b / med / 1e9) / ceil["gbps"] if ceil.get("gbps") else None,
                "ceiling_gbps": ceil.get("gbps"),
                "cpu_core_s": cpu, "cpu_core_s_per_gb": cpu / (b / 1e9),
                "emulator_cpu_s": emu,
                "cpu_bound": (cpu + emu) / (med * cpus) > 0.85,
                "extra_anon_bytes": extra, "anon_multiple": extra / b,
                "peak_file_bytes": st.median([r["peak_rss_file"] for r in ok]),
                "major_faults": st.median([r["major_faults"] for r in ok]),
                "read_amplification": (st.median([r.get("storage_bytes") or r["read_bytes"] for r in ok]) / b)
                if prof != "warm" else None,
                "storage_reads": st.median([r.get("storage_reads", 0) for r in ok]) or None,
            })
        out.append(rec)
    return out


def _fmt_s(a):
    if not a.get("median_s"):
        return "fail" if a["errors"] else "n/a"
    s = f"{a['median_s']:.2f}"
    if a.get("cpu_bound") and a["profile"].startswith("net"):
        s += "*"
    return s


def tables(aggs):
    md = []
    by_prof = defaultdict(list)
    for a in aggs:
        by_prof[a["profile"]].append(a)
    for prof, items in by_prof.items():
        wls = sorted({a["workload"] for a in items}, key=_wl_key)
        lds = [l for l in ORDER if any(a["loader"] == l for a in items)]
        idx = {(a["workload"], a["loader"]): a for a in items}
        md.append(f"\n### Profile `{prof}`: median seconds to materialized weights (lower is better)\n")
        md.append("| workload | GiB | " + " | ".join(lds) + " |")
        md.append("|---|---:|" + "---:|" * len(lds))
        for w in wls:
            b = next(a["bytes"] for a in items if a["workload"] == w) / 2**30
            cells = []
            best = min((idx[(w, l)]["median_s"] for l in lds if (w, l) in idx and idx[(w, l)].get("median_s")), default=None)
            for l in lds:
                a = idx.get((w, l))
                if not a:
                    cells.append("")
                    continue
                c = _fmt_s(a)
                if best and a.get("median_s") == best:
                    c = f"**{c}**"
                cells.append(c)
            md.append(f"| {w} | {b:.2f} | " + " | ".join(cells) + " |")
        md.append("\n*Extra host memory (peak anonymous RSS above the process baseline, as a multiple of model size):*\n")
        md.append("| workload | " + " | ".join(lds) + " |")
        md.append("|---|" + "---:|" * len(lds))
        for w in wls:
            cells = []
            for l in lds:
                a = idx.get((w, l))
                cells.append(f"{a['anon_multiple']:.2f}x" if a and a.get("median_s") else "")
            md.append(f"| {w} | " + " | ".join(cells) + " |")
    return "\n".join(md)


def _wl_key(w):
    if w.startswith("sweep-"):
        n = w.split("-")[1]
        mult = {"KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
        for k, v in mult.items():
            if n.endswith(k):
                return (1, int(n[: -len(k)]) * v)
    return (0, w)


# ---------------------------------------------------------------- figures


def figures(aggs, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
                         "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "axes.grid": True, "grid.color": "#e7e6e2", "grid.linewidth": 0.6,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                         "legend.frameon": False})
    made = []
    idx = {(a["workload"], a["profile"], a["loader"]): a for a in aggs if a["division"] == "default"}

    # 1. Relative load time on real workloads, cold local disk and warm cache.
    for prof in ("local", "warm"):
        wls = sorted({a["workload"] for a in aggs if a["profile"] == prof and not a["workload"].startswith("sweep")
                      and a["loader"] != "safetensors" or False}, key=_wl_key)
        # one bar group per workload that has the full loader set (skips linearity slices)
        full = defaultdict(set)
        for a in aggs:
            if a["profile"] == prof:
                full[a["workload"]].add(a["loader"])
        wls = [w for w in wls if len(full[w]) >= 5 and not w.startswith("sweep")]
        lds = [l for l in ORDER if any((w, prof, l) in idx for w in wls)]
        if not wls or "safetensors" not in lds:
            continue
        fig, ax = plt.subplots(figsize=(9, 4.4))
        width = 0.8 / len(lds)
        for j, l in enumerate(lds):
            xs, ys = [], []
            for i, w in enumerate(wls):
                a, base = idx.get((w, prof, l)), idx.get((w, prof, "safetensors"))
                if a and base and a.get("median_s") and base.get("median_s"):
                    xs.append(i + (j - (len(lds) - 1) / 2) * width)
                    ys.append(a["median_s"] / base["median_s"])
            ax.bar(xs, ys, width * 0.9, color=COLORS[l], hatch=HATCH.get(l), label=l, edgecolor="#fcfcfb", linewidth=0.5)
        ax.axhline(1, color="#52514e", lw=0.8)
        ax.set_xticks(range(len(wls)), [w.replace("-L", "\n-L") for w in wls], rotation=0, fontsize=8)
        ax.set_ylabel("load time / safetensors")
        ax.set_title(f"Time to materialized weights, relative to safetensors ({prof})", loc="left", fontsize=11)
        ax.set_axisbelow(True)
        ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        fig.tight_layout()
        p = os.path.join(out, f"fig-relative-{prof}.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p)

    # 2. Throughput vs tensor size (sweep).
    for prof in ("local", "warm"):
        sw = sorted({a["workload"] for a in aggs if a["workload"].startswith("sweep") and a["profile"] == prof}, key=_wl_key)
        if len(sw) < 3:
            continue
        sizes = [_wl_key(w)[1] for w in sw]
        fig, ax = plt.subplots(figsize=(7.5, 4))
        for l in ORDER:
            pts = [(s, idx[(w, prof, l)]["gbps"]) for w, s in zip(sw, sizes)
                   if (w, prof, l) in idx and idx[(w, prof, l)].get("median_s")]
            if len(pts) >= 2:
                ax.plot(*zip(*pts), color=COLORS[l], lw=2, marker="o", ms=5, label=l)
        ceil = [idx[(w, prof, "safetensors")].get("ceiling_gbps") for w in sw if (w, prof, "safetensors") in idx]
        if prof == "local" and ceil and ceil[0]:
            ax.axhline(st.median([c for c in ceil if c]), color="#8a8984", ls="--", lw=1)
            ax.text(sizes[0], st.median([c for c in ceil if c]) * 1.02, "storage ceiling", fontsize=8, color="#52514e")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [w.split("-")[1] for w in sw])
        ax.set_xlabel("tensor size (1 GiB total)")
        ax.set_ylabel("GB/s to materialized weights")
        ax.set_title(f"Throughput vs tensor size ({prof})", loc="left", fontsize=11)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(out, f"fig-sweep-{prof}.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p)

    # 3. Host memory multiple per loader (median over real workloads, local).
    rows = defaultdict(list)
    for a in aggs:
        if a["profile"] == "local" and a.get("median_s") and not a["workload"].startswith("sweep"):
            rows[a["loader"]].append(a["anon_multiple"])
    if rows:
        lds = [l for l in ORDER if l in rows]
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
        vals = [st.median(rows[l]) for l in lds]
        ax.barh(lds, vals, color=[COLORS[l] for l in lds], hatch=None, height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + 0.03, i, f"{v:.2f}x", va="center", fontsize=8, color="#0b0b0b")
        ax.invert_yaxis()
        ax.set_xlabel("extra private host memory / model size (median over workloads)")
        ax.set_title("Host RAM a loader allocates beyond the page cache", loc="left", fontsize=11)
        fig.tight_layout()
        p = os.path.join(out, "fig-memory.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p)

    # 4. Latency sensitivity (emulated network).
    net = defaultdict(dict)
    for a in aggs:
        if a["profile"].startswith("net:") and a.get("median_s"):
            lat = a["profile"].split(":")[1]
            net[a["workload"]].setdefault(a["loader"], []).append((_lat_ms(lat), a["median_s"], a["cpu_bound"]))
    if net:
        wls = sorted(net, key=_wl_key)
        fig, axes = plt.subplots(1, len(wls), figsize=(4 * len(wls), 3.6), sharey=False)
        axes = axes if len(wls) > 1 else [axes]
        for ax, w in zip(axes, wls):
            for l in ORDER:
                if l not in net[w]:
                    continue
                pts = sorted(net[w][l])
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[l], lw=2, marker="o", ms=5, label=l)
                for x, y, cb in pts:
                    if cb:
                        ax.plot([x], [y], marker="o", ms=9, mfc="none", mec="#0b0b0b", mew=1)
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks([0.25, 1, 4], ["0.25", "1", "4"])
            ax.set_ylim(0, None)
            ax.set_xlabel("added latency per request (ms)")
            ax.set_title(w, loc="left", fontsize=10)
        axes[0].set_ylabel("seconds (300 MB/s link, axis from 0)")
        axes[-1].legend(fontsize=7)
        fig.suptitle("Sensitivity to storage latency (emulated; ringed = CPU-bound on this host)", x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        p = os.path.join(out, "fig-latency.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p)
    return made


def _lat_ms(s):
    if s.endswith("us"):
        return float(s[:-2]) / 1000
    if s.endswith("ms"):
        return float(s[:-2])
    if s.endswith("s"):
        return float(s[:-1]) * 1000
    return float(s)


# ------------------------------------------------------------- leaderboard


def leaderboard_html(aggs, env):
    data = [{k: a.get(k) for k in ("workload", "profile", "loader", "division", "median_s", "ci95_s",
                                    "gbps", "efficiency", "anon_multiple", "cpu_core_s_per_gb",
                                    "cpu_bound", "ok_runs", "runs", "errors", "loader_version")}
            for a in aggs]
    return LEADERBOARD.replace("__DATA__", json.dumps(data)).replace("__ENV__", html.escape(json.dumps(env)))


def build(paths, out):
    os.makedirs(out, exist_ok=True)
    rows = load(paths)
    aggs = aggregate(rows)
    env = rows[0]["env"] if rows else {}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"env": env, "results": aggs}, f, indent=1)
    figs = figures(aggs, out)
    md = ["# vllm-network-storage-weight-loading-optimizer results\n",
          f"Host: {env.get('cpu')}, {env.get('cpus')} vCPU, {env.get('mem_bytes', 0) / 2**30:.1f} GiB RAM, "
          f"kernel {env.get('kernel')}, data on {env.get('data_fstype')}. Runs: {len(rows)}.\n",
          "Each cell is the median of repeated cold runs (randomized order); bold is the fastest. "
          "`*` marks emulated-network results where loader plus emulator used more than 85% of the host's CPUs, "
          "so the number reflects this small host's CPU, not the storage.\n"]
    for p in figs:
        md.append(f"![{os.path.basename(p)}]({os.path.basename(p)})\n")
    md.append(tables(aggs))
    errs = [a for a in aggs if a["errors"]]
    if errs:
        md.append("\n### Failures\n")
        for a in errs:
            md.append(f"- `{a['loader']}` on `{a['workload']}` ({a['profile']}): {a['errors'][0]}")
    viol = sum(a["cache_violations"] for a in aggs)
    vf = sum(a["verify_failures"] for a in aggs)
    md.append(f"\nChecksum failures: {vf}. Cache-state violations: {viol}.\n")
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(out, "leaderboard.html"), "w") as f:
        f.write(leaderboard_html(aggs, env))
    print(f"wrote {out}/REPORT.md, leaderboard.html, summary.json and {len(figs)} figures")


LEADERBOARD = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>vllm-network-storage-weight-loading-optimizer leaderboard</title>
<style>
:root{--bg:#fcfcfb;--fg:#0b0b0b;--muted:#52514e;--line:#e7e6e2;--accent:#2a78d6;--chip:#f1f0ec}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#1a1a19;--fg:#f0efec;--muted:#c3c2b7;--line:#33332f;--accent:#3987e5;--chip:#262624}}
:root[data-theme=dark]{--bg:#1a1a19;--fg:#f0efec;--muted:#c3c2b7;--line:#33332f;--accent:#3987e5;--chip:#262624}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px}
h1{font-size:22px;margin:0 0 4px} p{color:var(--muted);margin:4px 0 16px}
.filters{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}
select{background:var(--chip);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 8px}
.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left} th{cursor:pointer;color:var(--muted);font-weight:600}
.bar{display:inline-block;height:8px;border-radius:0 4px 4px 0;background:var(--accent);vertical-align:middle;margin-right:6px}
.flag{color:var(--muted);font-size:12px}
</style></head><body><main>
<h1>vllm-network-storage-weight-loading-optimizer leaderboard</h1>
<p>Seconds until every tensor is resident in host memory and verified, median of repeated cold runs. Lower is better.
Efficiency is achieved throughput over the measured storage ceiling. Memory is extra private RAM as a multiple of model size.</p>
<div class="filters"><label>Workload <select id="wl"></select></label><label>Storage <select id="pr"></select></label></div>
<div class="wrap"><table><thead><tr>
<th data-k="loader">Loader</th><th data-k="median_s">Seconds</th><th data-k="gbps">GB/s</th><th data-k="efficiency">Efficiency</th>
<th data-k="anon_multiple">Extra RAM</th><th data-k="cpu_core_s_per_gb">CPU s/GB</th><th data-k="loader_version">Version</th></tr></thead>
<tbody id="tb"></tbody></table></div>
<p class="flag">* CPU-bound on the reference host (emulated network only). Environment: <code id="env">__ENV__</code></p>
</main><script>
const D=__DATA__;let key="median_s",asc=true;
const uniq=k=>[...new Set(D.map(d=>d[k]))].sort();
const wl=document.getElementById("wl"),pr=document.getElementById("pr");
uniq("workload").forEach(v=>wl.add(new Option(v,v)));uniq("profile").forEach(v=>pr.add(new Option(v,v)));
try{const s=JSON.parse(localStorage.getItem("cl")||"{}");if(s.wl)wl.value=s.wl;if(s.pr)pr.value=s.pr}catch(e){}
function f(x,d=2){return x==null?"":(+x).toFixed(d)}
function draw(){try{localStorage.setItem("cl",JSON.stringify({wl:wl.value,pr:pr.value}))}catch(e){}
 const rows=D.filter(d=>d.workload==wl.value&&d.profile==pr.value);
 rows.sort((a,b)=>{const x=a[key],y=b[key];if(x==null)return 1;if(y==null)return -1;return (x>y?1:x<y?-1:0)*(asc?1:-1)});
 const mx=Math.max(...rows.map(r=>r.median_s||0));
 document.getElementById("tb").innerHTML=rows.map(r=>r.median_s==null?
 `<tr><td>${r.loader}</td><td colspan=6 class=flag>failed: ${(r.errors[0]||"").replace(/</g,"&lt;")}</td></tr>`:
 `<tr><td>${r.loader}</td><td><span class=bar style="width:${60*r.median_s/mx}px"></span>${f(r.median_s)}${r.cpu_bound&&r.profile.startsWith("net")?"*":""}</td><td>${f(r.gbps)}</td><td>${r.efficiency==null?"":Math.round(100*r.efficiency)+"%"}</td><td>${f(r.anon_multiple)}x</td><td>${f(r.cpu_core_s_per_gb)}</td><td>${r.loader_version||""}</td></tr>`).join("")}
document.querySelectorAll("th").forEach(th=>th.onclick=()=>{const k=th.dataset.k;asc=key==k?!asc:true;key=k;draw()});
wl.onchange=pr.onchange=draw;draw();
</script></body></html>"""
