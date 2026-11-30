"""Run a loader under a container-style memory limit (Linux cgroup).

Kubernetes and Docker enforce memory limits with cgroups, and page cache read
by the pod is charged to it. A loader that needs more than the limit gets the
whole pod OOM-killed mid-load. This module creates a child memory cgroup
(v2 `memory.max` or v1 `memory.limit_in_bytes`), runs the worker inside it,
and reports the peak usage and whether the kernel OOM-killed it.
"""
from __future__ import annotations

import os
import uuid

V2_ROOT = "/sys/fs/cgroup"


def _own_cgroup():
    """(version, absolute dir) of this process's memory cgroup."""
    with open("/proc/self/cgroup") as f:
        lines = f.read().splitlines()
    for l in lines:
        hid, ctrls, path = l.split(":", 2)
        if "memory" in ctrls.split(","):
            return 1, os.path.join(V2_ROOT, "memory", path.lstrip("/"))
    for l in lines:
        if l.startswith("0::"):
            return 2, os.path.join(V2_ROOT, l[3:].lstrip("/"))
    raise OSError("no memory cgroup found")


def parse_size(s) -> int:
    s = str(s).strip().upper()
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}
    if s[-1] in mult:
        return int(float(s[:-1]) * mult[s[-1]])
    return int(s)


class MemLimit:
    def __init__(self, limit_bytes: int):
        self.limit = int(limit_bytes)
        self.version, parent = _own_cgroup()
        self.dir = os.path.join(parent, f"wload-{uuid.uuid4().hex[:8]}")

    def _w(self, name, value):
        with open(os.path.join(self.dir, name), "w") as f:
            f.write(str(value))

    def _r(self, name, default=""):
        try:
            with open(os.path.join(self.dir, name)) as f:
                return f.read()
        except OSError:
            return default

    def __enter__(self):
        os.makedirs(self.dir)
        if self.version == 1:
            self._w("memory.limit_in_bytes", self.limit)
            try:
                self._w("memory.memsw.limit_in_bytes", self.limit)  # no swap escape
            except OSError:
                pass
        else:
            self._w("memory.max", self.limit)
            try:
                self._w("memory.swap.max", 0)
            except OSError:
                pass
        return self

    def preexec(self):
        """Pass as subprocess preexec_fn: moves the child into the cgroup."""
        with open(os.path.join(self.dir, "cgroup.procs"), "w") as f:
            f.write(str(os.getpid()))

    def stats(self) -> dict:
        if self.version == 1:
            peak = int(self._r("memory.max_usage_in_bytes", "0") or 0)
            oom = "oom_kill 1" in self._r("memory.oom_control") or any(
                l.startswith("oom_kill ") and int(l.split()[1]) > 0
                for l in self._r("memory.oom_control").splitlines())
        else:
            peak = int(self._r("memory.peak", "0") or 0)
            oom = any(l.startswith("oom_kill ") and int(l.split()[1]) > 0
                      for l in self._r("memory.events").splitlines())
        return {"limit_bytes": self.limit, "peak_bytes": peak, "oom_killed": oom,
                "cgroup_version": self.version}

    def __exit__(self, *exc):
        try:
            os.rmdir(self.dir)
        except OSError:
            pass
