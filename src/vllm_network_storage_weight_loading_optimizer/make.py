"""Write a workload to disk as safetensors shards plus a checksum manifest.

Files are written directly in the safetensors format (8-byte header length,
JSON header, raw little-endian data) so every dtype, including FP8, is
supported without a framework. Tensor bytes are deterministic, so two
machines that generate the same workload get byte-identical files.
"""
from __future__ import annotations

import json
import os
import struct
import zlib

import numpy as np
import xxhash

from .workloads import Workload

CHUNK = 64 << 20


def tensor_bytes(name: str, nbytes: int) -> np.ndarray:
    seed = zlib.crc32(name.encode()) ^ (nbytes & 0xFFFFFFFF)
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, 256, size=nbytes, dtype=np.uint8)


def _header(specs, offsets) -> bytes:
    h = {"__metadata__": {"format": "pt", "generator": "wload"}}
    for s, (b, e) in zip(specs, offsets):
        h[s.name] = {"dtype": s.dtype, "shape": list(s.shape), "data_offsets": [b, e]}
    raw = json.dumps(h, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    return raw


def write(w: Workload, out_dir: str, force: bool = False) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    man_path = os.path.join(out_dir, "wload-manifest.json")
    if os.path.exists(man_path) and not force:
        with open(man_path) as f:
            return json.load(f)
    shards = w.shards()
    n = len(shards)
    manifest = {"workload": w.summary(), "files": [], "tensors": {}}
    weight_map = {}
    for i, specs in enumerate(shards):
        fname = "model.safetensors" if n == 1 else f"model-{i + 1:05d}-of-{n:05d}.safetensors"
        offs, pos = [], 0
        for s in specs:
            offs.append((pos, pos + s.nbytes))
            pos += s.nbytes
        hdr = _header(specs, offs)
        path = os.path.join(out_dir, fname)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hdr)))
            f.write(hdr)
            for s in specs:
                data = tensor_bytes(s.name, s.nbytes)
                f.write(memoryview(data))
                manifest["tensors"][s.name] = {
                    "file": fname, "dtype": s.dtype, "shape": list(s.shape),
                    "xxh64": xxhash.xxh64(memoryview(data)).hexdigest()}
                weight_map[s.name] = fname
            f.flush()
            os.fsync(f.fileno())
        manifest["files"].append({"name": fname, "bytes": os.path.getsize(path)})
    if n > 1:
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": w.nbytes}, "weight_map": weight_map}, f)
    with open(man_path, "w") as f:
        json.dump(manifest, f)
    return manifest


def convert(out_dir: str, fmt: str) -> str:
    """Derive another on-disk format from the safetensors files (same bytes)."""
    import torch
    from safetensors.torch import load_file

    files = [f for f in sorted(os.listdir(out_dir)) if f.endswith(".safetensors")]
    if fmt == "torch-bin":
        dst = os.path.join(out_dir, "pytorch_model.bin")
        if not os.path.exists(dst):
            sd = {}
            for f in files:
                sd.update(load_file(os.path.join(out_dir, f)))
            torch.save(sd, dst)
            del sd
        return dst
    if fmt == "tensorizer":
        from tensorizer import TensorSerializer
        dst = os.path.join(out_dir, "model.tensors")
        if not os.path.exists(dst):
            ser = TensorSerializer(dst)
            for f in files:
                ser.write_state_dict(load_file(os.path.join(out_dir, f)))
            ser.close()
        return dst
    raise ValueError(fmt)
