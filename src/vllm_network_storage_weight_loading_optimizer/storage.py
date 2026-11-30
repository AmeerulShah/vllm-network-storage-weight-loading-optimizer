"""Storage profiles, cache control and the storage ceiling.

Profiles:
  local       the directory as given, page cache dropped before each run
  warm        the directory as given, every file resident in page cache
  nfs-dc      wload-netfs: 250 us per request, 600 MB/s, 16 in flight
  cloud-file  wload-netfs: 2 ms per request, 300 MB/s, 32 in flight
Emulated profiles are illustrative operating points, not models of any
product. Users measure their own storage by pointing `--data` at it with
the `local` profile.
"""
from __future__ import annotations

import ctypes
import json
import mmap
import os
import shutil
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

NFS_READAHEAD_KB = 15 * 1024  # Linux NFS client default: 15 x rsize (1 MiB)


@dataclass(frozen=True)
class Profile:
    name: str
    cold: bool = True
    latency: str | None = None  # Go duration, e.g. "250us"
    bw_mbps: float = 0
    inflight: int = 0
    readahead_kb: int = 15 * 1024  # NFS client default; FUSE object-store mounts use ~1 MiB
    note: str = ""

    @property
    def emulated(self) -> bool:
        return self.latency is not None

    def as_dict(self):
        return {"name": self.name, "cold": self.cold, "latency": self.latency,
                "bw_mbps": self.bw_mbps, "inflight": self.inflight,
                "readahead_kb": self.readahead_kb, "note": self.note}


PROFILES = {
    "local": Profile("local", note="data directory as given, cold page cache"),
    "warm": Profile("warm", cold=False, note="all files resident in page cache"),
    "nfs-dc": Profile("nfs-dc", latency="250us", bw_mbps=600, inflight=16,
                      note="emulated data-center NFS: 250 us/request, 600 MB/s, 16 slots"),
    "cloud-file": Profile("cloud-file", latency="2ms", bw_mbps=300, inflight=32,
                          note="emulated cloud file share: 2 ms/request, 300 MB/s, 32 slots"),
    "objfuse": Profile("objfuse", latency="100ms", bw_mbps=500, inflight=64, readahead_kb=1024,
                       note="emulated object-store FUSE mount (gcsfuse/Mountpoint-style): "
                            "100 ms/request, 500 MB/s, 64 slots, 1 MiB readahead"),
}


def get_profile(name: str) -> Profile:
    """Named profile, or `net:<latency>:<MB/s>[:<inflight>[:<readahead KiB>]]`, e.g. net:1ms:300:32."""
    if name in PROFILES:
        return PROFILES[name]
    if name.startswith("net:"):
        parts = name.split(":")
        lat, bw = parts[1], float(parts[2])
        inflight = int(parts[3]) if len(parts) > 3 else 32
        ra = int(parts[4]) if len(parts) > 4 else 15 * 1024
        return Profile(name, latency=lat, bw_mbps=bw, inflight=inflight, readahead_kb=ra,
                       note=f"emulated network storage: {lat}/request, {bw:g} MB/s, {inflight} slots, "
                            f"{ra} KiB readahead")
    raise SystemExit(f"unknown profile {name!r}")

# ------------------------------------------------------------ page cache

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
POSIX_FADV_DONTNEED = 4


def files_in(d: str) -> list[str]:
    return [os.path.join(d, f) for f in sorted(os.listdir(d))
            if os.path.isfile(os.path.join(d, f)) and not f.endswith(".json")]


def resident_fraction(paths) -> float:
    """Fraction of file pages in page cache, via mincore(2)."""
    tot = res = 0
    page = os.sysconf("SC_PAGE_SIZE")
    _libc.mmap.restype = ctypes.c_void_p
    _libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                           ctypes.c_int, ctypes.c_long]
    _libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    for p in paths:
        size = os.path.getsize(p)
        if size == 0:
            continue
        fd = os.open(p, os.O_RDONLY)
        try:
            addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if addr in (None, ctypes.c_void_p(-1).value):
                raise OSError(ctypes.get_errno(), "mmap failed")
            n = (size + page - 1) // page
            vec = (ctypes.c_ubyte * n)()
            rc = _libc.mincore(addr, size, vec)
            _libc.munmap(addr, size)
            if rc != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            res += int((np.frombuffer(vec, dtype=np.uint8) & 1).sum())
            tot += n
        finally:
            os.close(fd)
    return res / tot if tot else 0.0


def drop_cache(paths) -> str:
    """Evict file pages. Uses drop_caches when root, else fadvise(DONTNEED)."""
    subprocess.run(["sync"], check=False)
    try:
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
        return "drop_caches"
    except OSError:
        for p in paths:
            fd = os.open(p, os.O_RDONLY)
            try:
                _libc.posix_fadvise(fd, ctypes.c_long(0), ctypes.c_long(0), POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        return "fadvise"


def warm_cache(paths):
    for p in paths:
        with open(p, "rb", buffering=0) as f:
            while f.read(64 << 20):
                pass


# ------------------------------------------------------------- emulator


class NetFS:
    """Mount `backing` at `mountpoint` through wload-netfs."""

    def __init__(self, binary, backing, mountpoint, profile: Profile, stats_path):
        self.cmd = [binary, "-latency", profile.latency, "-bw-mbps", str(profile.bw_mbps),
                    "-inflight", str(profile.inflight), "-stats", stats_path, backing, mountpoint]
        self.mountpoint, self.stats_path, self.proc = mountpoint, stats_path, None
        self.readahead_kb = profile.readahead_kb

    def __enter__(self):
        os.makedirs(self.mountpoint, exist_ok=True)
        subprocess.run(["fusermount3", "-u", "-q", self.mountpoint], check=False)
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for _ in range(100):
            if os.path.ismount(self.mountpoint):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("wload-netfs did not mount: " + self.proc.stderr.read().decode()[:500])
        self._set_readahead(self.readahead_kb)
        return self

    def _set_readahead(self, kb):
        dev = os.stat(self.mountpoint).st_dev
        p = f"/sys/class/bdi/{os.major(dev)}:{os.minor(dev)}/read_ahead_kb"
        try:
            with open(p, "w") as f:
                f.write(str(kb))
        except OSError:
            pass  # not root: kernel default readahead applies; recorded in env

    def stats(self) -> dict:
        time.sleep(0.25)  # stats file is rewritten every 200 ms
        try:
            with open(self.stats_path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def __exit__(self, *exc):
        if self.proc:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        subprocess.run(["fusermount3", "-u", "-q", self.mountpoint], check=False)


def find_netfs_binary() -> str | None:
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (os.environ.get("WLOAD_NETFS"), os.path.join(here, "bin", "wload-netfs"),
              shutil.which("wload-netfs")):
        if c and os.path.exists(c):
            return c
    return None


# -------------------------------------------------------------- ceiling


def read_ceiling(paths, threads=(1, 4, 16), blocks=(4 << 20, 16 << 20),
                 modes=("buffered", "direct"), drop=True, max_bytes=None) -> dict:
    """Best raw read throughput over the files, cold cache.

    Like `fio --rw=read --numjobs=N [--direct=1]`: the bytes are split into N
    contiguous segments and each thread reads its segment sequentially into a
    reused, page-aligned buffer. Buffered and O_DIRECT reads are both tried at
    several block sizes and thread counts; the best is the storage ceiling.
    """
    best = {"gbps": 0.0}
    sizes = {p: os.path.getsize(p) for p in paths}
    total = sum(sizes.values())
    for mode in modes:
        flags = os.O_RDONLY | (getattr(os, "O_DIRECT", 0) if mode == "direct" else 0)
        for block in blocks:
            for n in threads:
                if drop:
                    drop_cache(paths)
                try:
                    fds = {p: os.open(p, flags) for p in paths}
                except OSError:
                    break  # O_DIRECT unsupported on this file system
                segs = []
                for p, size in sizes.items():
                    k = max(1, min(n, size // block))
                    step = -(-(-(-size // k)) // block) * block  # segment size, block aligned
                    segs += [(p, off, min(step, size - off)) for off in range(0, size, step)]
                if max_bytes:  # read the start of each segment only: enough to see the rate
                    cap = max(block, max_bytes // len(segs) // block * block)
                    segs = [(p, off, min(length, cap)) for p, off, length in segs]

                def rd(seg):
                    p, off, length = seg
                    buf = mmap.mmap(-1, block)  # page aligned, as O_DIRECT requires
                    mv = memoryview(buf)
                    got = 0
                    try:
                        while got < length:
                            r = os.preadv(fds[p], [mv], off + got)
                            if r <= 0:
                                break
                            got += min(r, length - got)
                    finally:
                        mv.release()
                        buf.close()
                    return got

                t0 = time.perf_counter()
                try:
                    with ThreadPoolExecutor(n) as ex:
                        got = sum(ex.map(rd, segs))
                except OSError:
                    got = 0
                dt = time.perf_counter() - t0
                for fd in fds.values():
                    os.close(fd)
                want = sum(length for _, _, length in segs)
                g = got / dt / 1e9 if got >= want * 0.99 else 0.0
                if g > best["gbps"]:
                    best = {"gbps": g, "threads": n, "block": block, "mode": mode, "bytes": want}
    return best
