"""Apply the current doctor rules to the saved V5 one-shard measurements.

advise() is a pure function of the measurements, so the pick under the current
rules can be checked against the same full-model benchmark without re-measuring.
Tuned Run:ai variants are kept only if they beat the default by more than the
tie margin, as measure() now requires.

Usage: python experiments/readvise_v5.py results
"""
import json
import os
import sys

from vllm_network_storage_weight_loading_optimizer import doctor

out = sys.argv[1]
summary = json.load(open(os.path.join(out, "V5-accuracy-summary.json")))
rows = []
for s in summary:
    d = json.load(open(os.path.join(out, f"V5-doctor-{s['profile'].replace(':', '_')}.json")))
    T = d["measurement"]["trials"]
    for k in [k for k in T if "[concurrency=" in k]:
        base = k.split("[concurrency=")[0]
        if T[k]["gbps"] < (1 + doctor.TIE) * T[base]["gbps"]:
            del T[k]
    info = {**d["checkpoint"], "max_tensor_bytes": d["checkpoint"].get("max_tensor_bytes", 0)}
    lines, best = doctor.advise(info, d["host"], d["measurement"])
    loader = T[best]["loader"]
    med = s["full_medians"]
    need = {k: doctor.need_bytes(v, info["bytes"]) / 2**30 for k, v in T.items() if "gbps" in v}
    rows.append({"profile": s["profile"], "pick": best, "true_best": s["true_best"],
                 "ratio": med[loader] / min(med.values()), "pick_ram_gib": round(need[best], 1),
                 "fastest_ram_gib": round(need[s["true_best"]], 1), "full_medians": med, "advice_first_line": lines[0]})
    print(json.dumps(rows[-1]))
json.dump(rows, open(os.path.join(out, "V5-readvised.json"), "w"), indent=1)
