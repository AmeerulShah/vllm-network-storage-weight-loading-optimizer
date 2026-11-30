# Methodology

vllm-network-storage-weight-loading-optimizer measures one thing: **how long it takes, and how much host memory it costs, to get a model's weights from storage into the memory of a fresh process.** That is the part of an inference server's cold start that depends on storage and on the weight loader. Engine startup work that does not depend on them (CUDA graph capture, `torch.compile`, tokenizer setup) is out of scope; *Breaking the Ice: Analyzing Cold Start Latency in vLLM* (arXiv:2606.07362) profiles those for vLLM on local SSD.

## 1. The contract every loader is held to

A run starts when the loader is called and ends when **all** of the following are true:

1. every tensor in the checkpoint is a `torch.Tensor` on the CPU,
2. all of them are alive at the same time (no streaming-and-dropping),
3. every 4 KiB page of every tensor has been touched once, so lazily mapped data has actually been read.

**Streaming mode** (`{"stream": true}`, used for Run:ai with a capped buffer): tensors are consumed one at a time, the way a serving engine copies each to the GPU and releases it. Each tensor is checksum-verified as it arrives, inside the timed region, and nothing is kept, so peak memory is the loader's buffer rather than the whole model.

After the timer stops, every tensor's bytes are hashed (xxh64) and compared with the manifest written when the checkpoint was generated, and names, shapes and counts are checked. A run that fails verification is reported as a failure, not a time. No loader can win by being lazy or wrong.

Python and library imports happen before the timer and are reported separately (`import_seconds`).

## 2. Workloads: shape-faithful synthetic checkpoints

No model weights are downloaded or redistributed. Each workload is generated from the model's public `config.json`, with real tensor **names, shapes, dtypes, order and sharding** (Hugging Face's default 5 GB shards). Tensor bytes are pseudo-random from a seed derived from the tensor name, so generation is deterministic and byte-identical across machines. Load speed does not depend on the values, and random bytes cannot be compressed by any layer in the stack.

Large models are **truncated by whole layers** (and, for DeepSeek-V3, by experts) so that every tensor keeps its real size while the checkpoint fits a small machine. Section 6 validates that load time scales linearly with the number of layers, so results extrapolate to the full model.

| Workload | What it represents |
|---|---|
| `qwen3-0.6b`, `llama3.2-1b` | complete small dense models |
| `llama3.1-70b-L1` | the large-tensor regime (448 MiB MLP matrices) |
| `qwen3-30b-a3b-L2` | fine-grained MoE: hundreds of 3 MiB expert tensors |
| `deepseek-v3-fp8-L1E48` | FP8 weights with block scales: 14 MiB tensors interleaved with 3.5 KiB scale tensors |
| `sweep-*` | 1 GiB split into tensors of one size, 64 KiB to 256 MiB, to isolate per-tensor overhead |

## 3. Storage and cache state

- **local**: the data directory as given. Before each run the page cache is dropped (`/proc/sys/vm/drop_caches` as root, otherwise `posix_fadvise(DONTNEED)`) and **verified with `mincore(2)`**: at most 1% of the files' pages may be resident. To measure your own NFS, Lustre, NVMe or object-store mount, point `--data` at it and use this profile.
- **warm**: the page cache is dropped, then only this checkpoint's files are read and verified at least 99% resident, so memory is otherwise free. This isolates the loader's CPU and memory cost from storage. (Warming without dropping first leaves memory full of unrelated cache, and copy-based loaders then pay for kernel reclaim; vllm-network-storage-weight-loading-optimizer v0.1's first reference run made that mistake and those runs are excluded.)
- **emulated network** (`net:<latency>:<MB/s>[:<slots>]`, presets `nfs-dc`, `cloud-file`): the data is served through `wload-netfs`, a FUSE passthrough written in Go. Each read request waits for one of N slots, pays a fixed latency, and draws its bytes from a shared token bucket. The FUSE mount uses 1 MiB requests (like NFS `rsize=1M`), the Linux NFS client's default readahead (15 x rsize), keeps cached pages across `open()` (close-to-open consistency on immutable files), and negotiates asynchronous direct I/O so `O_DIRECT` reads are split into parallel requests the way NFS does. The emulator counts every request and byte it serves, so read amplification is measured, not inferred.

Emulated profiles are **operating points for studying sensitivity to latency and bandwidth**, not models of any product. FUSE adds kernel copy overhead that real network file systems do not have, so every emulated run records the loader's and the emulator's CPU time, and a result is flagged CPU-bound when together they use more than 85% of the host's CPUs. Flagged results describe the host, not the storage, and are not used for rankings.

## 4. Storage ceiling and efficiency

For each cold profile and workload, vllm-network-storage-weight-loading-optimizer measures the storage ceiling the way `fio --rw=read --numjobs=N` does: the files are split into N contiguous segments read sequentially by N threads into reused buffers, for N in {1, 2, 4, 8, 16}, cold each time; the best N is the ceiling. **Efficiency = achieved GB/s / ceiling.** It answers the question users keep asking in issues: is the storage slow, or is the loader leaving bandwidth unused?

## 5. Metrics recorded per run

| Field | Meaning |
|---|---|
| `seconds` | timed region (load + touch) |
| `seconds_loader_call`, `seconds_touch` | split of the timed region |
| `peak_rss_anon` − `base_rss_anon` | private host memory the loader allocated (sampled every 10 ms); this is what triggers container OOM kills, because page cache is reclaimable but anonymous memory is not |
| `peak_rss_file` | file-backed pages mapped into the process (mmap loaders) |
| `cpu_user_s`, `cpu_sys_s` | CPU time of the loading process, all threads |
| `major_faults` | page faults that waited for storage |
| `read_bytes`, `storage_bytes`, `storage_reads` | bytes the kernel read from the device, or bytes and requests the emulator served |
| `verify` | checksum, shape and count verification |
| `cache` | cache preparation method and measured resident fraction |
| `env` | CPU, cores, memory, kernel, file system, every library version, transparent-huge-page mode, and a first-touch memory calibration (GB/s for allocating and touching private memory), because copy-based loaders pay that cost for every byte |

## 6. Statistics and fairness

- Each configuration is repeated (5 times for real storage, 3 for emulated); the order of loaders is **shuffled every repetition** so drift and thermal effects do not favor whoever runs first.
- Reported: median, interquartile range, and a bootstrap 95% confidence interval of the median.
- Each run is a fresh process, so no loader benefits from another's allocator state or imports.
- Truncation validity: the `E-linearity` experiment loads 1, 2 and 3 layers of the same model; a linear fit with near-zero intercept means per-layer cost is constant and results extrapolate to the full model.

## 7. Divisions

- **Default**: each library called as its documentation and the vLLM integration call it, with shipped defaults.
- **Tuned**: only documented knobs (threads, concurrency, buffer sizes), passed with `--opt loader:key=value` and recorded in the result. Tuned and default results are never mixed in one ranking.

## 8. Threats to validity

- **Host-resident is not GPU-resident.** An mmap loader satisfies the contract with page-cache pages mapped into the process, without copying them. A GPU server still has to copy those bytes to the device, which loaders such as Run:ai Model Streamer and fastsafetensors are built to overlap with reading. On a host without a GPU this favors mmap loaders; their advantage in the `warm` profile in particular is partly deferred work. Results are reported as storage-to-host, never as end-to-end serving start time.
- **Small host.** The reference host has 2 vCPUs. Loaders that use many threads, or that copy every byte, are more CPU-limited here than on a 64-core server. CPU seconds per GB are reported so readers can judge.
- **Host memory regime.** Copy-based loaders write every byte into freshly allocated private memory, so they pay the host's cost of first-touching memory; mmap loaders mostly do not. That cost varies a lot. On VMs with virtio-balloon free page reporting, freed guest memory is handed back to the hypervisor and the next touch is several times slower (on the reference host, 0.4 to 1.2 GB/s a few seconds after a cache drop, against 4 to 7 GB/s with reporting off). Every run records the reporting state and a first-touch calibration. The primary reference results were taken with reporting disabled (`page_reporting_order` set above the kernel's maximum order), which resembles a typical server; the same matrix with reporting on is published as a second environment (`results/env-microvm-fpr/`), which resembles the microVMs used by serverless inference platforms.
- **Virtualized disk.** The reference `local` profile is a virtio block device; its `O_DIRECT` behavior may differ from bare-metal NVMe.
- **Emulation.** See section 3.

## 9. What this does not measure (yet)

- GPU destinations (host-to-device copies, GPUDirect Storage). The loaders support them; the reference host has no GPU. The harness's contract extends naturally to "resident in device memory", and contributions with GPU results are welcome.
- Real network file systems and object stores. Run vllm-network-storage-weight-loading-optimizer against your own mount with the `local` profile and submit the result.
- Multi-process and multi-node loading (tensor parallel ranks, many replicas starting at once).
