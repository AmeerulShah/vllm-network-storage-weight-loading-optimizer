"""Loader adapters.

Each adapter turns a checkpoint directory into ``{name: torch.Tensor}`` on
the CPU with every tensor alive at the same time. Adapters call each
library the way its documentation and the vLLM integration call it, with
default settings (the *default* division). Documented tuning knobs are
passed through ``opts`` (the *tuned* division) and recorded with the run.
"""
from __future__ import annotations

import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor

ST_DTYPES = None  # filled lazily: safetensors dtype string -> torch dtype


def _torch_dtypes():
    global ST_DTYPES
    if ST_DTYPES is None:
        import torch
        ST_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
                     "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8}
    return ST_DTYPES


def st_files(d: str) -> list[str]:
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".safetensors")]


# ---------------------------------------------------------------- adapters


def load_safetensors_mmap(d, opts):
    """safetensors.safe_open + get_tensor: what vLLM's default loader does."""
    from safetensors import safe_open
    out = {}
    for f in st_files(d):
        with safe_open(f, framework="pt", device="cpu") as h:
            for k in h.keys():
                out[k] = h.get_tensor(k)
    return out


def load_safetensors_prefetch(d, opts):
    """vLLM-style prefetch: threads read shards into the page cache, then mmap.

    Mirrors the idea of vLLM's safetensors prefetch for network file systems
    (vllm-project/vllm#68351): sequentially read each shard in a background
    thread so later page faults hit the page cache.
    """
    threads = int(opts.get("threads", 8))
    files = st_files(d)
    block = 16 << 20

    def warm(path):
        buf = bytearray(block)
        mv = memoryview(buf)
        with open(path, "rb", buffering=0) as f:
            while f.readinto(mv):
                pass

    # Split large files into ranges so one big shard still gets parallelism.
    ranges = []
    for p in files:
        size = os.path.getsize(p)
        step = max(block, -(-size // threads))
        for off in range(0, size, step):
            ranges.append((p, off, min(step, size - off)))

    def warm_range(r):
        p, off, n = r
        fd = os.open(p, os.O_RDONLY)
        try:
            pos, end = off, off + n
            while pos < end:
                got = os.pread(fd, min(block, end - pos), pos)
                if not got:
                    break
                pos += len(got)
        finally:
            os.close(fd)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(warm_range, ranges))
    return load_safetensors_mmap(d, opts)


def load_safetensors_bytes(d, opts):
    """Read each file into memory, then safetensors.torch.load(bytes)."""
    from safetensors.torch import load
    out = {}
    for f in st_files(d):
        with open(f, "rb") as h:
            out.update(load(h.read()))
    return out


def load_runai(d, opts):
    """NVIDIA Run:ai Model Streamer (SafetensorsStreamer), owned tensors."""
    from runai_model_streamer import SafetensorsStreamer
    if "concurrency" in opts:
        os.environ["RUNAI_STREAMER_CONCURRENCY"] = str(opts["concurrency"])
    if "fs_strategy" in opts:  # io_uring_direct | libaio_direct | sync_buffered
        os.environ["RUNAI_STREAMER_FS_STRATEGY"] = str(opts["fs_strategy"])
    if opts.get("no_register_buffers"):  # skip io_uring fixed-buffer registration
        os.environ["RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS"] = "1"
    if "memory_limit" in opts:  # bytes of CPU buffer; vLLM passes this env var through
        os.environ["RUNAI_STREAMER_MEMORY_LIMIT"] = str(int(opts["memory_limit"]))
    if opts.get("stream"):
        return _runai_stream(d)
    out = {}
    with SafetensorsStreamer() as s:
        s.stream_files(st_files(d))
        for name, t in s.get_tensors():
            out[name] = t
    return out


def _runai_stream(d):
    """Yield tensors as the streamer delivers them; each is only valid until the next."""
    from runai_model_streamer import SafetensorsStreamer
    with SafetensorsStreamer() as s:
        s.stream_files(st_files(d))
        yield from s.get_tensors()


def load_fastsafetensors(d, opts):
    """IBM fastsafetensors (fastsafe_open, nogds=True since there is no GPU)."""
    from fastsafetensors import fastsafe_open
    out = {}
    kw = {}
    if "max_copy_block_size" in opts:
        kw["max_copy_block_size"] = int(opts["max_copy_block_size"])
    with fastsafe_open(filenames=st_files(d), nogds=True, device="cpu", **kw) as f:
        for k in f.keys():
            out[k] = f.get_tensor(k)
    return out


def load_tensorizer(d, opts):
    """CoreWeave Tensorizer TensorDeserializer from a .tensors file."""
    from tensorizer import TensorDeserializer
    kw = {}
    if "num_readers" in opts:
        kw["num_readers"] = int(opts["num_readers"])
    de = TensorDeserializer(os.path.join(d, "model.tensors"), device="cpu",
                            lazy_load=False, **kw)
    out = dict(de)
    return out


def load_torch_bin(d, opts):
    """torch.load of a pickled state dict (legacy pytorch_model.bin)."""
    import torch
    return torch.load(os.path.join(d, "pytorch_model.bin"), map_location="cpu",
                      weights_only=True, mmap=bool(opts.get("mmap", False)))


def load_reference(d, opts):
    """wload reference loader: parallel pread into one buffer per file.

    Reads every byte range with a thread pool into a single preallocated
    uint8 tensor per file, then builds tensors as zero-copy views using the
    safetensors header. It exists to show what a simple, explicit-I/O loader
    achieves on the same storage; it is not a product.
    """
    import torch
    dt = _torch_dtypes()
    threads = int(opts.get("threads", 8))
    block = int(opts.get("block", 8 << 20))
    out = {}
    for path in st_files(d):
        fd = os.open(path, os.O_RDONLY)
        try:
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            header = json.loads(os.pread(fd, n, 8))
            base = 8 + n
            size = os.fstat(fd).st_size - base
            buf = torch.empty(size, dtype=torch.uint8)
            mv = memoryview(buf.numpy())

            def read(off):
                end = min(off + block, size)
                pos = off
                while pos < end:
                    got = os.preadv(fd, [mv[pos:end]], base + pos)
                    if got <= 0:
                        raise IOError("short read")
                    pos += got

            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(read, range(0, size, block)))
        finally:
            os.close(fd)
        for k, v in header.items():
            if k == "__metadata__":
                continue
            b, e = v["data_offsets"]
            out[k] = buf[b:e].view(dt[v["dtype"]]).view(v["shape"])
    return out


# --------------------------------------------------------------- registry

LOADERS = {
    "safetensors": dict(fn=load_safetensors_mmap, fmt="safetensors", pkg="safetensors",
                        desc="safe_open + get_tensor (mmap); vLLM default path"),
    "safetensors-prefetch": dict(fn=load_safetensors_prefetch, fmt="safetensors", pkg="safetensors",
                                 desc="parallel page-cache prefetch, then safe_open (vLLM #68351 idea)",
                                 knobs={"threads": 8}),
    "safetensors-bytes": dict(fn=load_safetensors_bytes, fmt="safetensors", pkg="safetensors",
                              desc="read whole file, safetensors.torch.load(bytes)"),
    "runai-streamer": dict(fn=load_runai, fmt="safetensors", pkg="runai_model_streamer",
                           desc="NVIDIA Run:ai Model Streamer", knobs={"concurrency": None, "fs_strategy": None}),
    "fastsafetensors": dict(fn=load_fastsafetensors, fmt="safetensors", pkg="fastsafetensors",
                            desc="IBM fastsafetensors, nogds"),
    "tensorizer": dict(fn=load_tensorizer, fmt="tensorizer", pkg="tensorizer",
                       desc="CoreWeave Tensorizer", knobs={"num_readers": None}),
    "torch-bin": dict(fn=load_torch_bin, fmt="torch-bin", pkg="torch",
                      desc="torch.load(pytorch_model.bin), mmap=False"),
    "torch-bin-mmap": dict(fn=load_torch_bin, fmt="torch-bin", pkg="torch",
                           desc="torch.load(pytorch_model.bin), mmap=True", fixed={"mmap": True}),
    "reference-pread": dict(fn=load_reference, fmt="safetensors", pkg="torch",
                            desc="wload reference: parallel pread into one buffer, zero-copy views",
                            knobs={"threads": 8}),
}


def version_of(pkg: str) -> str:
    try:
        from importlib.metadata import version
        dist = {"runai_model_streamer": "runai-model-streamer"}.get(pkg, pkg)
        return version(dist)
    except Exception:
        return "unknown"
