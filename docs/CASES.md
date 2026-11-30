# Case studies: real users' problems, solved end to end

Each case takes a reported problem, rebuilds the reporter's setup, runs `wload doctor` inside it, then loads the full checkpoint with the reporter's setting and with doctor's advice. Every load is checksum-verified; memory limits are real cgroups, as in a Kubernetes pod. Raw data: `results/cases/`. Script: `experiments/case_study.py`.

| Case | Reporter's setting | With doctor |
|---|---|---|
| [modelplane#204](https://github.com/modelplaneai/modelplane/issues/204): 45-minute load from EFS | 14.8 s | **2.6 s, 5.8x faster** |
| [model-streamer#357](https://github.com/dsx-ai-factory/model-streamer/issues/357): Run:ai's buffer over the pod limit | OOM-killed | **14.6 s, fits with room to spare** |
| One loading process per GPU in one pod (as in [vllm#44430](https://github.com/vllm-project/vllm/issues/44430)) | OOM-killed | **4.4 s, 3.7x faster than vLLM's default** |
| [vllm#16433](https://github.com/vllm-project/vllm/issues/16433): 14-minute load from FSx for Lustre in Kubernetes | 147 s | **7.6 s, 19x faster** |
| [model-streamer#225](https://github.com/dsx-ai-factory/model-streamer/issues/225): Run:ai 2.9x slower than vLLM's default on a MoE model | Run:ai | **prefetch: as fast, 2.8 GiB less RAM, and the setting that won for the reporter** |

## 1. modelplane#204: 45 minutes to load from EFS

**Reported:** Qwen3-Coder-480B (894 GiB, 241 shards) on Amazon EFS with vLLM's default loader. Cold reads ran at about 906 MiB/s of 5,120 MiB/s permitted (18%); the load took 43 to 45 minutes. In the thread, Run:ai Model Streamer was "a little over 4x faster" on another model.

**Rebuilt:** a 3.5 GiB, 4-file slice with Qwen3 shapes on an EFS-like mount (1 ms per request, 1.5 GB/s, 64 requests in flight, 256 KiB readahead), calibrated so vLLM's default reaches about 20% of the bandwidth, as reported.

**Doctor said:** use Run:ai Model Streamer (1.40 GB/s on one shard vs. 0.27 for the default).

**Result:** 14.8 s with vLLM's default, 2.6 s with doctor's pick: **5.8x faster**, in line with the thread's own Run:ai measurement.

## 2. model-streamer#357: Run:ai's 40 GB default buffer exceeds the pod limit

**Reported:** with `--load-format runai_streamer`, the streamer's default CPU buffer (40 GB) can exceed a pod's memory limit and get it OOM-killed. The maintainers' guidance: set `RUNAI_STREAMER_MEMORY_LIMIT` below the container limit and at least as large as the largest tensor.

**Rebuilt:** a 6.4 GiB, 4-file Llama-3.1-70B slice (largest tensor 0.44 GiB) on a 20 ms object-store mount, in a 4 GiB pod, loaded with Run:ai at its defaults.

**Doctor said:** Run:ai with its buffer capped at 1 GiB, above the largest tensor and below the limit: the maintainers' rule, computed for this pod.

| Full load in the 4 GiB pod | Result | Time | Peak |
|---|---|---:|---:|
| Reporter's setting (Run:ai defaults) | OOM-killed | n/a | 4.0 GiB |
| Doctor's advice | loaded, verified | **14.6 s** | 1.77 GiB (predicted 1.8) |
| vLLM's default | loaded, verified | 27.6 s | page cache |

## 3. One loading process per GPU

**Reported:** a server with tensor parallelism starts one loading process per GPU, and copying loaders hold their memory in every one: in [vllm#44430](https://github.com/vllm-project/vllm/issues/44430) four workers per node each held 180 to 220 GB; [modelplane#204](https://github.com/modelplaneai/modelplane/issues/204) ran 8 per node.

**Rebuilt:** 2 workers loading the 3.5 GiB slice at once in a 6 GiB pod on the EFS-like mount, with Run:ai at its defaults.

**Doctor said** (`--workers 2`): Run:ai would need 8.2 GiB across both workers, over the limit; use prefetch, with a 6 GiB container so the checkpoint stays in page cache.

| Full load, 2 workers, 6 GiB pod | Result | Time |
|---|---|---:|
| Reporter's setting (Run:ai defaults) | OOM-killed | n/a |
| Doctor's advice | loaded, verified | **4.4 s** |
| vLLM's default | loaded, verified | 16.2 s |

**Two improvements came from this case.** `--workers N` measures N loading processes at once and adds up their memory; when it is not set and the pick copies into memory, doctor asks for it. And doctor sizes the container to hold prefetch's page cache: in a 4 GiB container the same load took 45 to 74 s, in 6 GiB 4.0 to 4.1 s (`results/cases/CASE-prefetch-container-size.json`).

## 4. vllm#16433: 14 minutes to load a 7B model from FSx for Lustre

**Reported:** Mistral 7B (one 14 GB file) on FSx for Lustre in a Kubernetes pod with a 28 GiB memory limit, vLLM 0.7.3 with its default memory-mapped loader. Loading took 814 s, about 17 MB/s; raising the file system's IOPS from 3,000 to 12,000 did not help. The thread closed with no answer.

**Rebuilt:** a 3.5 GiB checkpoint in one file on a slow Lustre-like mount (16 ms per request, 500 MB/s, 128 KiB readahead), where vLLM's default reaches about 6% of the bandwidth, in a 6.5 GiB pod (the same 2:1 memory-to-model ratio).

**Doctor said:** use Run:ai Model Streamer: 0.49 GB/s on this mount against 0.02 GB/s for the default, 19x, and storage is now the bottleneck.

| Full load in the 6.5 GiB pod | Result | Time |
|---|---|---:|
| Reporter's setting (memory-mapped default) | loaded, verified | 147 s |
| Doctor's advice | loaded, verified | **7.6 s** |

**Improvement this case drove:** a checkpoint stored as one large file made doctor time each slow loader through the whole file; on the reporter's 14 GB file at 17 MB/s, that is 14 minutes for one trial. Doctor now stops any trial at 60 seconds and estimates its rate from what it read, and samples 1 GiB for its storage probe. On the rebuild, doctor went from 533 s to 223 s with the same answer (`results/cases/CASE-vllm-16433-fsx-doctor-budget.txt`).

## 5. model-streamer#225: Run:ai 2.9x slower than vLLM's default

**Reported:** Qwen3-Next-80B (163 GB, 75,944 tensors, 99% of them small expert weights of about 2 MB) on fast NFS. vLLM's default loaded in 43.6 s, Run:ai in 125.7 s. The investigation traced Run:ai's loss to vLLM copying every tensor and processing experts in arrival order.

**Rebuilt:** one layer with Qwen3-Next's expert shapes (512 experts, 1,545 tensors, median 2.0 MiB) on fast local storage.

**Doctor said:** use prefetch, vLLM's own safetensors loader: as fast as Run:ai on this storage and 2.8 GiB less private RAM. That is the setting family that won for the reporter.

| Full load | Time |
|---|---:|
| Reporter's setting (Run:ai) | 0.67 s |
| Doctor's advice (prefetch) | **0.67 s** |
| vLLM's default (lazy) | 1.13 s |

**Improvement this case drove:** the extra cost in the report happens inside vLLM, after the stage doctor times. So when doctor would pick Run:ai for a checkpoint of 10,000 or more mostly small tensors, it now says so and names prefetch as the alternative if the server starts slower than its expected time.
