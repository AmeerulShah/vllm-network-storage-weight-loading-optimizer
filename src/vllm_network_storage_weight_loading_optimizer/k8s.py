"""Kubernetes Job that runs `wload doctor` where the vLLM server runs.

Same image, same model volume, same memory limit and node type as the deployment,
so doctor measures the storage, memory limit and loader versions the server will
actually use. No GPU is requested: --workers stands in for the tensor-parallel size.
"""
from __future__ import annotations

import json
import shlex


def job_manifest(*, image, pvc, model_path, mount_path="/models", memory="32Gi", workers=1, cpu="8",
                 name="wload-doctor", namespace=None, node_selector=None, package="vllm-network-storage-weight-loading-optimizer"):
    model = model_path if model_path.startswith("/") else f"{mount_path.rstrip('/')}/{model_path}"
    pkg = shlex.quote(package)
    # vLLM images ship pip or uv; install wload without extras so it tests the loader
    # versions already in the image, the ones the server will use.
    script = (f"(python3 -m pip install -q {pkg} || uv pip install -q --system {pkg}) && "
              f"wload doctor {shlex.quote(model)} --workers {int(workers)} --json /tmp/doctor.json")
    meta = {"name": name, **({"namespace": namespace} if namespace else {})}
    pod = {
        "restartPolicy": "Never",
        "containers": [{
            "name": "doctor",
            "image": image,
            "command": ["/bin/sh", "-c", script],
            "resources": {"requests": {"cpu": str(cpu), "memory": memory},
                          "limits": {"cpu": str(cpu), "memory": memory}},
            "volumeMounts": [{"name": "models", "mountPath": mount_path, "readOnly": True}],
        }],
        "volumes": [{"name": "models", "persistentVolumeClaim": {"claimName": pvc, "readOnly": True}}],
    }
    if node_selector:
        pod["nodeSelector"] = dict(node_selector)
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": meta,
            "spec": {"backoffLimit": 0, "ttlSecondsAfterFinished": 86400, "template": {"spec": pod}}}


def to_yaml(obj, indent=0):
    """Small YAML emitter for the manifest (no PyYAML dependency); scalars are JSON-quoted."""
    pad = "  " * indent
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{k}:")
                lines.append(to_yaml(v, indent + 1))
            else:
                lines.append(f"{pad}{k}: {_scalar(v)}")
    else:
        for v in obj:
            if isinstance(v, dict) and v:
                first, *rest = to_yaml(v, indent + 1).splitlines()
                lines.append(f"{pad}- {first.strip()}")
                lines.extend(rest)
            else:
                lines.append(f"{pad}- {_scalar(v)}")
    return "\n".join(lines)


def _scalar(v):
    if isinstance(v, bool) or v is None or isinstance(v, (int, float)):
        return json.dumps(v)
    if isinstance(v, (dict, list)):
        return json.dumps(v)
    return json.dumps(str(v))


def render(**kw):
    m = job_manifest(**kw)
    head = [
        "# wload doctor as a Kubernetes Job: same image, model volume, memory limit and node type",
        "# as your vLLM deployment. Run it, then read the recommendation from its log:",
        f"#   kubectl apply -f wload-doctor.yaml && kubectl wait --for=condition=complete "
        f"--timeout=60m job/{m['metadata']['name']}",
        f"#   kubectl logs job/{m['metadata']['name']}",
    ]
    return "\n".join(head) + "\n" + to_yaml(m) + "\n"
