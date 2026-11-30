# coldload results

Host: Intel(R) Xeon(R) Processor @ 2.10GHz, 2 vCPU, 7.8 GiB RAM, kernel 6.18.44-fc-v726, data on ext4. Runs: 588.

Each cell is the median of repeated cold runs (randomized order); bold is the fastest. `*` marks emulated-network results where loader plus emulator used more than 85% of the host's CPUs, so the number reflects this small host's CPU, not the storage.

![fig-relative-local.png](fig-relative-local.png)

![fig-relative-warm.png](fig-relative-warm.png)

![fig-sweep-local.png](fig-sweep-local.png)

![fig-sweep-warm.png](fig-sweep-warm.png)

![fig-memory.png](fig-memory.png)

![fig-latency.png](fig-latency.png)


### Profile `local`: median seconds to materialized weights (lower is better)

| workload | GiB | safetensors | safetensors-prefetch | safetensors-bytes | runai-streamer | fastsafetensors | reference-pread | tensorizer | torch-bin | torch-bin-mmap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek-v3-fp8-L1E48 | 2.19 | 0.84 | **0.69** | 2.98 | 0.71 | 0.91 | 1.08 |  |  |  |
| llama3.1-70b-L1 | 1.59 | 0.62 | 0.51 | 2.17 | **0.48** | 0.65 | 0.73 |  |  |  |
| llama3.1-70b-L2 | 3.19 | 1.21 |  |  | **0.95** | 1.41 |  |  |  |  |
| llama3.2-1b | 2.30 | 0.86 | 0.68 | 3.08 | **0.68** | 1.01 | 1.14 |  |  |  |
| qwen3-0.6b | 1.11 | 0.48 | 0.43 | 1.40 | **0.39** | 0.62 | 0.54 | 0.61 | 0.80 | 0.45 |
| qwen3-30b-a3b-L1 | 1.16 | 0.51 |  |  | **0.40** | 0.53 |  |  |  |  |
| qwen3-30b-a3b-L2 | 2.32 | 1.11 | **0.72** | 3.05 | 0.72 | 1.11 | 1.11 | 1.96 | 1.73 | 1.13 |
| qwen3-30b-a3b-L3 | 3.48 | 1.66 |  |  | **1.10** | 1.49 |  |  |  |  |
| sweep-64KiB | 1.00 | 0.75 | 0.68 | 1.67 | **0.58** | 0.77 | 0.74 |  |  |  |
| sweep-1MiB | 1.00 | 0.64 | **0.35** | 1.53 | 0.38 | 0.60 | 0.51 |  |  |  |
| sweep-4MiB | 1.00 | 0.51 | 0.34 | 1.46 | **0.34** | 0.52 | 0.54 |  |  |  |
| sweep-16MiB | 1.00 | 0.39 | 0.36 | 1.33 | **0.32** | 0.55 | 0.52 |  |  |  |
| sweep-256MiB | 1.00 | 0.42 | **0.32** | 1.51 | 0.35 | 0.52 | 0.55 |  |  |  |

*Extra host memory (peak anonymous RSS above the process baseline, as a multiple of model size):*

| workload | safetensors | safetensors-prefetch | safetensors-bytes | runai-streamer | fastsafetensors | reference-pread | tensorizer | torch-bin | torch-bin-mmap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek-v3-fp8-L1E48 | 0.00x | 0.11x | 2.00x | 1.01x | 1.01x | 1.00x |  |  |  |
| llama3.1-70b-L1 | 0.00x | 0.16x | 2.00x | 1.00x | 1.01x | 1.00x |  |  |  |
| llama3.1-70b-L2 | 0.00x |  |  | 1.00x | 1.01x |  |  |  |  |
| llama3.2-1b | 0.00x | 0.11x | 2.00x | 1.00x | 1.01x | 1.00x |  |  |  |
| qwen3-0.6b | 0.00x | 0.23x | 2.00x | 1.00x | 1.01x | 1.00x | 1.00x | 1.00x | 0.00x |
| qwen3-30b-a3b-L1 | 0.00x |  |  | 1.00x | 1.01x |  |  |  |  |
| qwen3-30b-a3b-L2 | 0.00x | 0.11x | 2.00x | 1.00x | 1.01x | 1.00x | 1.00x | 1.00x | 0.00x |
| qwen3-30b-a3b-L3 | 0.00x |  |  | 1.00x | 1.01x |  |  |  |  |
| sweep-64KiB | 0.02x | 0.27x | 2.02x | 1.03x | 1.04x | 1.02x |  |  |  |
| sweep-1MiB | 0.00x | 0.25x | 2.00x | 1.01x | 1.02x | 1.00x |  |  |  |
| sweep-4MiB | 0.00x | 0.25x | 2.00x | 1.00x | 1.02x | 1.00x |  |  |  |
| sweep-16MiB | 0.00x | 0.25x | 2.00x | 1.00x | 1.02x | 1.00x |  |  |  |
| sweep-256MiB | 0.00x | 0.25x | 2.00x | 1.00x | 1.02x | 1.00x |  |  |  |

### Profile `warm`: median seconds to materialized weights (lower is better)

| workload | GiB | safetensors | safetensors-prefetch | safetensors-bytes | runai-streamer | fastsafetensors | reference-pread | tensorizer | torch-bin | torch-bin-mmap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek-v3-fp8-L1E48 | 2.19 | **0.03** | 0.33 | 2.84 | 0.67 | 0.94 | 0.89 |  |  |  |
| llama3.1-70b-L1 | 1.59 | **0.02** | 0.26 | 2.12 | 0.47 | 0.68 | 0.59 |  |  |  |
| llama3.2-1b | 2.30 | **0.03** | 0.35 | 3.16 | 0.67 | 0.93 | 0.89 |  |  |  |
| qwen3-0.6b | 1.11 | **0.02** | 0.20 | 1.43 | 0.35 | 0.49 | 0.44 | 0.54 | 0.76 | 0.04 |
| qwen3-30b-a3b-L2 | 2.32 | **0.05** | 0.37 | 3.12 | 0.70 | 0.98 | 0.93 | 1.37 | 1.57 | 0.08 |
| sweep-64KiB | 1.00 | **0.38** | 0.55 | 1.69 | 0.67 | 0.77 | 0.66 |  |  |  |
| sweep-1MiB | 1.00 | **0.04** | 0.22 | 1.25 | 0.34 | 0.55 | 0.40 |  |  |  |
| sweep-4MiB | 1.00 | **0.02** | 0.19 | 1.36 | 0.37 | 0.61 | 0.41 |  |  |  |
| sweep-16MiB | 1.00 | **0.02** | 0.19 | 1.29 | 0.34 | 0.51 | 0.41 |  |  |  |
| sweep-256MiB | 1.00 | **0.02** | 0.19 | 1.40 | 0.32 | 0.77 | 0.42 |  |  |  |

*Extra host memory (peak anonymous RSS above the process baseline, as a multiple of model size):*

| workload | safetensors | safetensors-prefetch | safetensors-bytes | runai-streamer | fastsafetensors | reference-pread | tensorizer | torch-bin | torch-bin-mmap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek-v3-fp8-L1E48 | 0.00x | 0.11x | 2.00x | 1.01x | 1.01x | 1.00x |  |  |  |
| llama3.1-70b-L1 | 0.00x | 0.14x | 2.00x | 1.00x | 1.01x | 1.00x |  |  |  |
| llama3.2-1b | 0.00x | 0.10x | 2.00x | 1.00x | 1.01x | 1.00x |  |  |  |
| qwen3-0.6b | 0.00x | 0.20x | 2.00x | 1.00x | 1.01x | 1.00x | 1.00x | 1.00x | 0.00x |
| qwen3-30b-a3b-L2 | 0.00x | 0.11x | 2.00x | 1.00x | 1.01x | 1.00x | 1.00x | 1.00x | 0.00x |
| sweep-64KiB | 0.02x | 0.21x | 2.02x | 1.03x | 1.04x | 1.02x |  |  |  |
| sweep-1MiB | 0.00x | 0.22x | 2.00x | 1.00x | 1.02x | 1.00x |  |  |  |
| sweep-4MiB | 0.00x | 0.19x | 2.00x | 1.00x | 1.02x | 1.00x |  |  |  |
| sweep-16MiB | 0.00x | 0.19x | 2.00x | 1.00x | 1.02x | 1.00x |  |  |  |
| sweep-256MiB | 0.00x | 0.22x | 2.00x | 1.00x | 1.02x | 1.00x |  |  |  |

### Profile `net:250us:300`: median seconds to materialized weights (lower is better)

| workload | GiB | safetensors | safetensors-prefetch | runai-streamer | fastsafetensors | reference-pread |
|---|---:|---:|---:|---:|---:|---:|
| llama3.1-70b-L1 | 1.59 | 5.75 | 5.78 | 5.75 | 5.79 | **5.74** |
| qwen3-0.6b | 1.11 | 4.14 | 4.04 | 4.01 | 4.04 | **4.00** |
| qwen3-30b-a3b-L2 | 2.32 | 9.12 | 8.46 | 8.37 | 8.44 | **8.37** |

*Extra host memory (peak anonymous RSS above the process baseline, as a multiple of model size):*

| workload | safetensors | safetensors-prefetch | runai-streamer | fastsafetensors | reference-pread |
|---|---:|---:|---:|---:|---:|
| llama3.1-70b-L1 | 0.00x | 0.16x | 1.00x | 1.01x | 1.00x |
| qwen3-0.6b | 0.00x | 0.23x | 1.00x | 1.01x | 1.00x |
| qwen3-30b-a3b-L2 | 0.00x | 0.11x | 1.00x | 1.01x | 1.00x |

### Profile `net:1ms:300`: median seconds to materialized weights (lower is better)

| workload | GiB | safetensors | safetensors-prefetch | runai-streamer | fastsafetensors | reference-pread |
|---|---:|---:|---:|---:|---:|---:|
| llama3.1-70b-L1 | 1.59 | 5.77 | 5.77 | 5.74 | 5.78 | **5.74** |
| qwen3-0.6b | 1.11 | 4.20 | 4.05 | 4.02 | 4.05 | **4.01** |
| qwen3-30b-a3b-L2 | 2.32 | 9.08 | 8.46 | 8.37 | 8.45 | **8.36** |

*Extra host memory (peak anonymous RSS above the process baseline, as a multiple of model size):*

| workload | safetensors | safetensors-prefetch | runai-streamer | fastsafetensors | reference-pread |
|---|---:|---:|---:|---:|---:|
| llama3.1-70b-L1 | 0.00x | 0.16x | 1.00x | 1.01x | 1.00x |
| qwen3-0.6b | 0.00x | 0.23x | 1.00x | 1.01x | 1.00x |
| qwen3-30b-a3b-L2 | 0.00x | 0.11x | 1.00x | 1.01x | 1.00x |

### Profile `net:4ms:300`: median seconds to materialized weights (lower is better)

| workload | GiB | safetensors | safetensors-prefetch | runai-streamer | fastsafetensors | reference-pread |
|---|---:|---:|---:|---:|---:|---:|
| llama3.1-70b-L1 | 1.59 | 5.81 | 5.78 | 5.76 | 5.79 | **5.74** |
| qwen3-0.6b | 1.11 | 4.23 | 4.06 | 4.04 | 4.05 | **4.02** |
| qwen3-30b-a3b-L2 | 2.32 | 9.45 | 8.47 | 8.39 | 8.44 | **8.37** |

*Extra host memory (peak anonymous RSS above the process baseline, as a multiple of model size):*

| workload | safetensors | safetensors-prefetch | runai-streamer | fastsafetensors | reference-pread |
|---|---:|---:|---:|---:|---:|
| llama3.1-70b-L1 | 0.00x | 0.16x | 1.00x | 1.01x | 1.00x |
| qwen3-0.6b | 0.00x | 0.23x | 1.00x | 1.01x | 1.00x |
| qwen3-30b-a3b-L2 | 0.00x | 0.11x | 1.00x | 1.01x | 1.00x |

Checksum failures: 0. Cache-state violations: 0.
