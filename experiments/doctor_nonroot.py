"""Doctor as an ordinary user: no root, so the page cache cannot be dropped.

Runs `wload doctor` as USER on a local copy of a model the user owns and
checks that it completes and is honest about whether the cache was cold.

Usage (as root): python experiments/doctor_nonroot.py USER MODEL_DIR OUT_DIR
"""
import json
import os
import shutil
import subprocess
import sys

user, src, out = sys.argv[1:4]
home = os.path.expanduser(f"~{user}")
dst = os.path.join(home, os.path.basename(src.rstrip("/")))
if not os.path.exists(dst):
    shutil.copytree(src, dst)
subprocess.run(["chown", "-R", f"{user}:{user}", dst], check=True)
jpath = os.path.join(home, "doctor.json")
exe = os.path.join(os.path.dirname(sys.executable), "wload")
p = subprocess.run(["su", user, "-c", f"{exe} doctor '{dst}' --json {jpath}"], capture_output=True, text=True)
text = p.stdout + p.stderr
with open(os.path.join(out, "V7-doctor-nonroot.txt"), "w") as f:
    f.write(text)
doc = json.load(open(jpath))
res = {"returncode": p.returncode, "best": doc["best"], "cold_cache_warning": "could not be confirmed cold" in text,
       "cache_ok": {k: v.get("cache_ok") for k, v in doc["measurement"]["trials"].items()}}
# Honest either way: every trial was confirmed cold (fadvise works on readable files), or doctor said it was not.
res["honest"] = all(v for v in res["cache_ok"].values() if v is not None) or res["cold_cache_warning"]
with open(os.path.join(out, "V7-nonroot-summary.json"), "w") as f:
    json.dump(res, f, indent=1)
print(text)
print(json.dumps(res, indent=1))
