"""Run the container command from `wload k8s` the way the Job's pod would.

Renders the Job for a deployment, then runs its exact shell command under the
Job's memory limit with the model on an emulated network mount standing in for
the PersistentVolumeClaim. PACKAGE is what the pod pip-installs (a wheel here,
`wload` from PyPI once published).

Usage: python experiments/k8s_job_rehearsal.py DATA_DIR OUT_DIR WORKLOAD PROFILE MEMORY_GIB WORKERS PACKAGE
"""
import os
import subprocess
import sys

from vllm_network_storage_weight_loading_optimizer import k8s, storage
from vllm_network_storage_weight_loading_optimizer.memlimit import MemLimit

data, out, w, pname, mem_gib, workers, package = sys.argv[1:8]
data = os.path.abspath(data)
mnt = os.path.join(os.path.dirname(data), "wload-mnt")
job = k8s.job_manifest(image="vllm/vllm-openai", pvc="models", model_path=w, mount_path=mnt,
                       memory=f"{mem_gib}Gi", workers=int(workers), package=package)
script = job["spec"]["template"]["spec"]["containers"][0]["command"][2]
with open(os.path.join(out, "CASE-k8s-job.yaml"), "w") as f:
    f.write(k8s.render(image="vllm/vllm-openai", pvc="models", model_path=w, mount_path=mnt,
                       memory=f"{mem_gib}Gi", workers=int(workers), package=package))
env = {**os.environ, "PATH": os.path.dirname(sys.executable) + ":" + os.environ["PATH"]}
with storage.NetFS(storage.find_netfs_binary(), data, mnt, storage.get_profile(pname), mnt + "-stats.json"):
    with MemLimit(int(float(mem_gib) * 2**30)) as cg:
        p = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, env=env,
                           preexec_fn=cg.preexec)
        peak = cg.stats()["peak_bytes"]
text = f"$ {script}\n(exit {p.returncode}, cgroup peak {peak / 2**30:.2f} GiB)\n\n{p.stdout}{p.stderr[-2000:]}"
with open(os.path.join(out, "CASE-k8s-job-log.txt"), "w") as f:
    f.write(text)
print(text)
