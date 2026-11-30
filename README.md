# vllm-network-storage-weight-loading-optimizer

<p align="center"><img src="docs/poster.png" alt="vllm-network-storage-weight-loading-optimizer" width="720"></p>

<p align="center"><a href="https://doi.org/10.5281/zenodo.24674560"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24674560.svg" alt="DOI"></a></p>

**Load vLLM model weights from network storage (EFS, NFS, S3) fastest, within your memory limit.**

**Built for teams serving LLMs with vLLM in containers, with weights on network or object storage** (EFS, NFS, Lustre, gcsfuse, Mountpoint for S3). Two problems keep hitting them:

1. **Slow loads.** A 480B model took 45 minutes on EFS while vLLM's default loader used 18% of the bandwidth ([modelplane#204](https://github.com/modelplaneai/modelplane/issues/204)); loads from FSx in Kubernetes were slow ([vllm#16433](https://github.com/vllm-project/vllm/issues/16433)).
2. **Pods OOM-killed while loading.** Run:ai Model Streamer's default 40 GB buffer can exceed the pod's limit ([model-streamer#357](https://github.com/dsx-ai-factory/model-streamer/issues/357)); every tensor-parallel worker held its own copy of the checkpoint ([vllm#44430](https://github.com/vllm-project/vllm/issues/44430)).

The two pull in opposite directions: the fastest loader on network storage is the one that needs the most RAM at its defaults. **`wload doctor` finds the fastest loader that fits your memory limit, on your checkpoint and storage, and prints the exact `vllm serve` command and container size.** One command:

```bash
pip install "vllm-network-storage-weight-loading-optimizer[loaders]"
wload doctor /models/my-model        # any directory of .safetensors files
```

In Kubernetes, run it where your server runs: same image, model volume, memory limit and node type.

```bash
wload k8s --image vllm/vllm-openai:v0.23.0 --pvc model-cache --model-path my-model \
  --memory 64Gi --workers 8 > wload-doctor.yaml
kubectl apply -f wload-doctor.yaml && kubectl logs -f job/wload-doctor
```

It times each loader on one shard of your checkpoint with a cold cache, inside your memory limit, predicts each one's RAM for the full model, and ends with what to run: the `vllm serve` command and the Kubernetes `args`, `env` and memory limit. It measures one loading process per visible GPU, as tensor parallelism runs, and only recommends options your installed vLLM supports. Below, the hardest case: a 100 ms object-store mount and a 3 GiB container, smaller than the checkpoint (real output, path shortened):

```text
wload doctor: /mnt/models/qwen3-30b-slice

Checkpoint: 3.5 GiB in 4 files, 1,179 tensors (median 3.0 MiB), dtypes {'BF16': 1179}
Host: 2 CPUs, 7.8 GiB RAM, container limit 3.0 GiB, file system fuseblk, THP madvise, free page reporting off, first-touch 7.23 GB/s

Measuring (cold cache, one shard):
  measuring storage on model-00003-of-00004.safetensors (1.12 GiB, 378 tensors)
  safetensors                          0.02 GB/s (4% of storage), extra RAM 0.00x
  safetensors-prefetch                 0.16 GB/s (33% of storage), extra RAM 0.22x
  runai-streamer                       0.38 GB/s (80% of storage), extra RAM 1.00x
  fastsafetensors                      0.08 GB/s (17% of storage), extra RAM 1.01x
  runai-streamer[memory_limit=768MiB]  0.39 GB/s (82% of storage), extra RAM 0.79 GiB (bounded)
  runai-streamer[concurrency=32]       0.38 GB/s (tuning, no clear gain; keeping the default)
  runai-streamer[concurrency=64]       0.38 GB/s (tuning, no clear gain; keeping the default)

Recommendation:
  - Use runai-streamer[memory_limit=768MiB]. It is 0.39 GB/s here; the exact settings are below.
  - Run:ai's default buffer (up to 40 GB) would hold the whole 3.5 GiB checkpoint in RAM (4.1 GiB), over this limit. Capping it with RUNAI_STREAMER_MEMORY_LIMIT=805306368 keeps it under 1.4 GiB at any model size and keeps its speed.
  - Expected weight-load time for the full 3.5 GiB checkpoint: about 10 s at 0.39 GB/s. If your server takes much longer than that to become ready, the extra time is not storage or the loader: look at torch.compile, CUDA graph capture, or GPU-side weight processing (vLLM logs each stage).
  - Storage is the bottleneck: the best loader reaches 82% of what this storage delivered (0.48 GB/s). A different loader will not help much; a faster tier (local NVMe cache, more bandwidth) will.
  - Slowest here: safetensors (0.02 GB/s), 21.7x slower than runai-streamer[memory_limit=768MiB].
  - Prefetch was not recommended: the full checkpoint (3.5 GiB) does not fit in 90% of the page cache available here (2.4 GiB), so prefetched data would be evicted before it is read (vLLM applies the same rule).
  - Memory: runai-streamer (4.1 GiB), fastsafetensors (4.1 GiB) would need more than 90% of the 3.0 GiB container memory limit for this model and risk an OOM kill mid-load.
  - Host RAM to load the full model: safetensors 0.6 GiB, runai-streamer[memory_limit=768MiB] 1.4 GiB, safetensors-prefetch 4.1 GiB incl. page cache, runai-streamer 4.1 GiB, fastsafetensors 4.1 GiB (your container memory limit: 3.0 GiB).
  - If your server starts several loading processes on this node (for example one per GPU with tensor parallelism), rerun with --workers N: this loader holds its memory in every process.
  - Transparent huge pages are in 'madvise' mode; the chosen loader copies into new memory, and on the reference host setting THP to 'always' cut its page faults ~200x and load time up to 24%.
  - The checkpoint is on a FUSE mount (readahead 1024 KiB). On object-store FUSE mounts, mmap-based loading is latency-bound; parallel loaders keep many requests in flight.

Run this:
  export RUNAI_STREAMER_MEMORY_LIMIT=805306368
  vllm serve /mnt/models/qwen3-30b-slice --load-format runai_streamer
  # Kubernetes container spec:
  #   args: ["--load-format", "runai_streamer"]
  #   env: [{name: RUNAI_STREAMER_MEMORY_LIMIT, value: "805306368"}]
  #   resources.limits.memory: at least 2Gi for loading, plus your server's own needs
  # Avoid --safetensors-load-strategy eager in tight containers: it reads whole files into RAM.

Covers the weight-loading stage, storage to host memory, where slow network or object storage and container OOM kills happen.
(doctor took 213 s)
```

## Proof

Checked against full loads of a 3.5 GiB, 4-file checkpoint on network mounts emulated to match real clients, every load checksum-verified ([details](docs/VALIDATION.md)):

| Case | vLLM default | Doctor's pick | Result |
|---|---:|---:|---|
| Object-store mount (100 ms per request) | 202 s | 8.2 s | 24.5x faster |
| Same mount, 3 GiB container | 233 s (fastest loader at defaults: OOM-killed) | 8.2 s, 1.6 GiB peak | 28x faster, no OOM kill |
| Pick vs. full-model winner, 4 storage types | | | within 2% every time |
| RAM prediction vs. real cgroup limits | | | never under-predicted |

Five real users' cases, rebuilt and solved end to end (EFS and FSx loads, Run:ai buffer over the pod limit, one loading process per GPU, a MoE model on fast NFS): [docs/CASES.md](docs/CASES.md).

The benchmark behind the advice: [docs/BENCHMARK.md](docs/BENCHMARK.md). Method: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## What it covers

The weight-loading stage of startup, storage to host memory, where both problems happen. Doctor chooses among the loaders vLLM ships (`safetensors` lazy or prefetch, Run:ai Model Streamer, fastsafetensors) and tunes them: Run:ai's buffer cap and concurrency, and a container size that keeps prefetch at full speed. Its expected load time also tells you when a slow start is coming from somewhere else, such as `torch.compile` or CUDA graph capture.

## Contributing

Doctor results from your own storage (NFS, Lustre, EFS, object-store mounts) make the advice better for everyone; see [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md). License: Apache-2.0. Cite: [CITATION.cff](CITATION.cff).
