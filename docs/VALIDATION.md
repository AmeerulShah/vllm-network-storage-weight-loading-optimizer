# Validation: does `wload doctor` fix the problems users report?

vllm-network-storage-weight-loading-optimizer is built for teams serving LLMs with vLLM in containers, with weights on network or object storage. This page shows, with the raw data in `results/`, that doctor reproduces both of their recurring problems, picks the setting that fixes each, and is right when checked against a full load.

## The two problems

| | Problem | On-target issues, read and labeled by hand | Examples |
|---|---|---:|---|
| P1 | Slow weight loads from network or object storage | 15 (65 comments) | [modelplane#204](https://github.com/modelplaneai/modelplane/issues/204) 45 min on EFS, default loader at ~18% of bandwidth; [vllm#16433](https://github.com/vllm-project/vllm/issues/16433) FSx in Kubernetes |
| P2 | Host RAM blowups and OOM kills while loading | 20 (153 comments) | [vllm#44430](https://github.com/vllm-project/vllm/issues/44430) Run:ai holds the full checkpoint in host RAM; [model-streamer#357](https://github.com/dsx-ai-factory/model-streamer/issues/357) Run:ai's default 40 GB buffer exceeds container limits; [vllm#46268](https://github.com/vllm-project/vllm/issues/46268) 52 GiB of CPU RAM |

The two pull in opposite directions: the loader that is fastest on object storage (Run:ai Model Streamer) is the one that, by default, needs the most RAM. The full labeled list is in the project's research notes; the vendors' own work (Run:ai Model Streamer, fastsafetensors, vLLM's prefetch strategy) is the stronger signal that the problem is real.

## Test setup

- **Checkpoint:** a 3.5 GiB, 4-file, 1,179-tensor checkpoint with the exact tensor shapes of Qwen3-30B-A3B (three layers), BF16. Every load is checksum-verified (xxh64 per tensor).
- **Storage:** local virtio disk, plus network mounts emulated to match real clients (`wload-netfs`, a FUSE file system with per-request latency, a bandwidth cap and a limit on requests in flight). Profiles: `nfs-dc` (datacenter NFS, 15 MiB readahead), a 20 ms object-store mount and `objfuse` (100 ms per request, 500 MB/s, 64 requests in flight, 1 MiB readahead: gcsfuse or Mountpoint-for-S3 style; S3 documents 100 to 200 ms first-byte latency).
- **Memory limits:** real Linux memory cgroups, the mechanism Kubernetes uses; page cache is charged to the limit, as in a pod.
- **Checkpoint size:** the slices scale linearly to full models (load time vs. size R² 0.98 to 1.0, `results/E-linearity.jsonl`).
- **Host:** 2 vCPU, 7.8 GiB RAM. The stage measured is storage to host memory, where both problems happen.

## Result 1: doctor's pick matches the full-model winner

Doctor times each loader on one shard; the same loaders were then run on the full checkpoint, cold, twice each (`results/V5-*`).

| Storage | Doctor's pick | Full-model winner | Pick vs winner | vLLM default (`safetensors` lazy) | Private RAM saved vs winner |
|---|---|---|---:|---:|---:|
| local disk | safetensors-prefetch | safetensors-prefetch | 1.00x | 1.4 s (1.47x slower) | 0 |
| nfs-dc | safetensors-prefetch | runai-streamer | 1.02x | 6.9 s (1.10x) | 2.7 GiB |
| object store, 20 ms | safetensors-prefetch | runai-streamer | 1.01x | 49.8 s (6.5x) | 2.7 GiB |
| object store, 100 ms (objfuse) | runai-streamer | runai-streamer | 1.00x | 202.0 s (24.5x) | 0 |

In every case doctor's pick is within 2% of the fastest loader. Where two loaders are equally fast within measurement noise (5%), doctor recommends the one needing less private RAM (what an OOM kill counts), which is why it picks prefetch over Run:ai on NFS and the 20 ms mount: 1-2% slower, 2.7 GiB less private RAM, so no OOM risk from the loader (prefetch's memory is page cache, which doctor sizes the container for). The picks shown apply the current rules to the measured trials (`experiments/readvise_v5.py`, `results/V5-readvised.json`); doctor's raw picks from the run, before the RAM tie-break, were within 4.4%.

**P1, fixed:** on the object-store mount, following doctor's advice turns a 202 s load into 8.2 s.

## Result 2: both problems at once, under a 3 GiB container limit

The hardest case: the 100 ms object-store mount and a 3.0 GiB memory limit, smaller than the 3.5 GiB checkpoint (`results/V6-*`). Doctor ran inside the limit. It found that Run:ai's default buffer would hold the whole checkpoint (4.1 GiB), tried Run:ai with its buffer capped to fit (`RUNAI_STREAMER_MEMORY_LIMIT`, 768 MiB) and recommended that. Then each option loaded the full checkpoint under the same 3.0 GiB limit:

| Full-model load under 3.0 GiB | Result | Time | Peak memory (cgroup) |
|---|---|---:|---:|
| Doctor's pick: Run:ai, buffer capped | loaded, verified | **8.2 s** | 1.57 GiB |
| Run:ai, default settings (the fastest loader as most users would run it) | **OOM-killed** | n/a | 3.0 GiB |
| vLLM default (`safetensors` lazy) | loaded, verified | 233.4 s | 3.0 GiB (page cache, reclaimable) |

**P1 and P2, fixed together:** 28x faster than the setting that survives by default, without the OOM kill. The capped buffer bounds Run:ai's RAM at any model size; vLLM's Run:ai loader reads the same environment variable (its main branch also accepts `memory_limit` in `--model-loader-extra-config`). Tensors were consumed one at a time, as vLLM does when it copies each to the GPU, and checksum-verified inside the timed region.

## Result 3: the memory prediction is safe

Doctor measures one shard and predicts each loader's RAM need for the full model. Checked against the smallest cgroup limit at which each loader really loaded a 3.5 GiB, 4-file checkpoint (`results/V4-*`):

| Loader | Doctor's prediction | Real smallest limit |
|---|---:|---:|
| Run:ai, fastsafetensors | 4.1 GiB | 4.0 GiB (OOM-killed at 3.5) |
| safetensors-prefetch | 1.4 GiB | 1.0 GiB or less |
| safetensors (default) | 0.6 GiB | 1.0 GiB or less (smallest tested) |

It never under-predicted, so a "this will OOM" warning can be trusted. In the earlier container test (`results/V2-fit.jsonl`), `safetensors.load(bytes)` (vLLM's `eager` strategy) needed 2.0x the model plus runtime and was OOM-killed at 1.5x; doctor warns against it in tight containers.

## Result 4: runs as an ordinary user

Doctor ran as an unprivileged user, who cannot drop the system page cache (`results/V7-*`). It fell back to evicting the checkpoint's own pages (`posix_fadvise`), confirmed every trial started cold with `mincore`, and finished in 23 s. Where eviction cannot be confirmed, it prints a warning that its numbers may be optimistic rather than reporting them as cold.

## Result 5: real users' cases, solved end to end

Five reported problems rebuilt and run through doctor: an EFS load 5.8x faster, an FSx load 19x faster, an OOM kill from Run:ai's buffer avoided, one loading process per GPU handled with `--workers`, and a MoE user steered off a loader that was 2.9x slower for them: [CASES.md](CASES.md).

## Result 6: runs in your cluster the way your server does

`wload k8s` writes a Job that runs doctor with the deployment's image, model volume, memory limit and tensor-parallel size. Its exact container command was run under a 6 GiB limit with the model on the EFS-like mount and 2 workers: doctor installed from the wheel, measured, and recommended prefetch with a 6 GiB limit in 66 s, the setting that loaded in 4.4 s in [case 3](CASES.md) (`results/cases/CASE-k8s-job*`). With an older vLLM installed, doctor dropped the options that version lacks and printed flags it accepts; with GPUs visible, it measured one loading process per GPU (`results/cases/CASE-product-autodetect.txt`).
