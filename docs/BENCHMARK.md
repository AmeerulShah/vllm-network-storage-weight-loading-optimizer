# The benchmark behind vllm-network-storage-weight-loading-optimizer doctor

`wload doctor` recommends from measurements; this is the harness and the reference results those measurements rest on.

Behind `doctor` is a neutral benchmark: one fair contract for every loader (every tensor resident, verified by checksum, cold cache confirmed with `mincore`), shape-faithful checkpoints of real models, a measured storage ceiling, a Go emulator for network storage, and real container memory limits. Run it yourself:

```bash
wload run --workloads qwen3-30b-a3b-L2 --profiles local --data /mnt/your-storage/wload-data
wload fit --workload qwen3-30b-a3b-L2 --data /mnt/your-storage/wload-data   # smallest container each loader survives
wload report results/results.jsonl --out report
```

Put `--data` on the storage you want to measure. vllm-network-storage-weight-loading-optimizer generates the checkpoint there, drops and verifies the page cache before each run, runs every loader in a fresh process in shuffled order, verifies every byte it loaded, and writes one JSON line per run.

## What it measures

A run ends when **every tensor is resident in host memory, all at once, touched, and later checksum-verified**. For each run vllm-network-storage-weight-loading-optimizer records:

- **time to materialized weights**, and **efficiency**: achieved GB/s over the storage ceiling it measures on the same files (fio-style parallel sequential reads). Efficiency answers "is my storage slow, or is my loader leaving bandwidth on the table?"
- **extra private host memory** the loader allocates. This is what gets containers OOM-killed during load, because page cache is reclaimable and private memory is not.
- CPU seconds, major faults, bytes and requests that reached storage (read amplification), and the full environment, including the host's **memory regime**: a first-touch calibration and whether the VM returns freed memory to its hypervisor (free page reporting). The same loaders rank differently on hosts that do.

## Workloads: real models, no downloads

Checkpoints are generated from each model's public `config.json`: real tensor names, shapes, dtypes, order and 5 GB sharding, with deterministic bytes. Nothing is downloaded or redistributed. Large models are truncated by whole layers so every tensor keeps its real size, and load time is checked to be linear in layer count.

| Workload | Size | Tensors | What it stresses |
|---|---:|---:|---|
| `qwen3-0.6b` | 1.11 GiB | 310 | complete small dense model |
| `llama3.2-1b` | 2.30 GiB | 146 | complete dense model, 32 MiB MLP tensors |
| `llama3.1-70b-L1` | 1.59 GiB | 9 | 448 MiB tensors (70B-class dense) |
| `qwen3-30b-a3b-L2` | 2.32 GiB | 786 | fine-grained MoE: 3 MiB expert tensors |
| `deepseek-v3-fp8-L1E48` | 2.19 GiB | 310 | FP8 weights with 3.5 KiB block-scale tensors |
| `sweep-64KiB` … `sweep-256MiB` | 1 GiB each | 16,384 … 4 | per-tensor overhead in isolation |

## Storage profiles

| Profile | What it is |
|---|---|
| `local` | your `--data` directory, page cache dropped and verified cold before each run |
| `warm` | every file resident in page cache: the loader's pure CPU and memory cost |
| `net:<latency>:<MB/s>[:<slots>[:<readahead KiB>]]`, `nfs-dc`, `cloud-file`, `objfuse` | the data served through `wload-netfs`, a Go FUSE emulator with per-request latency, a shared bandwidth cap and limited request slots; NFS-like readahead by default, 1 MiB for `objfuse` (object-store FUSE mounts such as gcsfuse or Mountpoint for S3) |

## Loaders

| Name | What is called |
|---|---|
| `safetensors` | `safe_open` + `get_tensor` (mmap), as vLLM's default loader does |
| `safetensors-prefetch` | parallel page-cache prefetch, then `safe_open` (the idea behind vLLM's NFS prefetch) |
| `safetensors-bytes` | read the file, then `safetensors.torch.load(bytes)` |
| `runai-streamer` | NVIDIA Run:ai Model Streamer `SafetensorsStreamer` |
| `fastsafetensors` | IBM fastsafetensors `fastsafe_open` (no GDS) |
| `tensorizer` | CoreWeave Tensorizer `TensorDeserializer` |
| `torch-bin`, `torch-bin-mmap` | `torch.load` of a pickled `pytorch_model.bin` |
| `reference-pread` | vllm-network-storage-weight-loading-optimizer's 60-line baseline: parallel `pread` into one buffer, zero-copy views |

Adding a loader is one function; see [docs/CONTRIBUTING.md](CONTRIBUTING.md).

## Reference results

<!-- results:start -->
Reference host: 2 vCPU Intel(R) Xeon(R) Processor, 7.8 GiB RAM, ext4 on a virtio disk, no GPU. Median of 3+ cold runs each; 588 runs in total, every one checksum-verified.

**Seconds to materialized weights, cold local disk** (efficiency vs. measured storage ceiling):

| workload | safetensors | fastsafetensors | runai-streamer | safetensors-prefetch | safetensors-bytes |
|---|---:|---:|---:|---:|---:|
| `qwen3-0.6b` | 0.48 (62%) | 0.62 (49%) | 0.39 (77%) | 0.43 (69%) | 1.40 (21%) |
| `llama3.2-1b` | 0.86 (70%) | 1.01 (59%) | 0.68 (89%) | 0.68 (88%) | 3.08 (20%) |
| `llama3.1-70b-L1` | 0.62 (72%) | 0.65 (68%) | 0.48 (93%) | 0.51 (88%) | 2.17 (21%) |
| `qwen3-30b-a3b-L2` | 1.11 (58%) | 1.11 (58%) | 0.72 (90%) | 0.72 (90%) | 3.05 (21%) |
| `deepseek-v3-fp8-L1E48` | 0.84 (72%) | 0.91 (66%) | 0.71 (86%) | 0.69 (87%) | 2.98 (20%) |

**Extra private host memory** (multiple of model size, median over workloads):

`safetensors` 0.00x · `torch-bin-mmap` 0.00x · `safetensors-prefetch` 0.11x · `reference-pread` 1.00x · `torch-bin` 1.00x · `tensorizer` 1.00x · `runai-streamer` 1.00x · `fastsafetensors` 1.01x · `safetensors-bytes` 2.00x
<!-- results:end -->

### What the reference run found

- **On object-store FUSE mounts, the default loader is the worst choice.** With 20 ms per request and 1 MiB readahead, vLLM's default mmap loading of the Qwen3-30B-A3B slice took 33.6 s at 15% of available bandwidth; Run:ai Model Streamer took 5.2 s at 96%. At 100 ms per request (S3 documents 100 to 200 ms first-byte latency) the gap was 133 s vs 5.9 s.
- **In a tight container, the fastest loader can be the one that gets OOM-killed.** Under a real memory cgroup, mmap loading fit the 2.3 GiB checkpoint in 1.9 GiB; Run:ai and fastsafetensors needed 3.1 GiB, and `safetensors.load(bytes)` 5.4 GiB.

- **Host RAM comes in three tiers.** mmap loaders add about 0x the model in private memory, copying loaders about 1.0x, and `safetensors.torch.load(bytes)` 2.0x, which is the path that OOM-kills loading containers.
- **Rankings depend on the host's memory regime.** On the same machine with free page reporting turned on, as on many microVMs, Run:ai Model Streamer drops from fastest to fifth (7.35x slower) and fastsafetensors rises from fourth to first. Most of Run:ai's loss comes from io_uring fixed-buffer registration; `RUNAI_STREAMER_FS_NO_REGISTER_BUFFERS=1` recovers 1.2 to 2.5x and costs nothing on a normal host.
- **Every loader pays a per-tensor tax** of about 13 to 21 µs. At 64 KiB tensors, throughput falls to 0.47x to 0.79x of each loader's best, and MoE and FP8 checkpoints hold tens of thousands of tensors.
- **Direct-I/O loading ignores a warm page cache**, so restarts on a warm node re-read storage. Transparent huge pages cut copying loaders' page faults about 200x and their load time by up to 38%.

Details, numbers and caveats: [results/NUMBERS.md](../results/NUMBERS.md) and [results/ENV-COMPARISON.md](../results/ENV-COMPARISON.md).

Full tables, figures and failures: [results/REPORT.md](../results/REPORT.md). Interactive table: [results/leaderboard.html](../results/leaderboard.html). Method and threats to validity: [docs/METHODOLOGY.md](METHODOLOGY.md).

