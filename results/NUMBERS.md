# Generated numbers (do not edit by hand)

Runs: 588; successful: 588; checksum failures: 0; cache-state violations: 0

## Extra private host memory (local, real workloads): multiple of model size

| loader | median | max | worst workload |
|---|---:|---:|---|
| safetensors | 0.00x | 0.00x | qwen3-0.6b (0.00 GiB extra) |
| torch-bin-mmap | 0.00x | 0.00x | qwen3-0.6b (0.00 GiB extra) |
| safetensors-prefetch | 0.11x | 0.23x | qwen3-0.6b (0.25 GiB extra) |
| reference-pread | 1.00x | 1.00x | qwen3-0.6b (1.11 GiB extra) |
| torch-bin | 1.00x | 1.00x | qwen3-0.6b (1.11 GiB extra) |
| tensorizer | 1.00x | 1.00x | qwen3-0.6b (1.11 GiB extra) |
| runai-streamer | 1.00x | 1.01x | deepseek-v3-fp8-L1E48 (2.20 GiB extra) |
| fastsafetensors | 1.01x | 1.01x | qwen3-0.6b (1.13 GiB extra) |
| safetensors-bytes | 2.00x | 2.00x | qwen3-30b-a3b-L2 (4.64 GiB extra) |

## Median seconds and efficiency, profile `local`

| workload | ceiling GB/s | fastsafetensors | reference-pread | runai-streamer | safetensors | safetensors-bytes | safetensors-prefetch | tensorizer | torch-bin | torch-bin-mmap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3-0.6b | 3.98 | 0.62 (49%) | 0.54 (56%) | 0.39 (77%) | 0.48 (62%) | 1.40 (21%) | 0.43 (69%) | 0.61 (49%) | 0.80 (37%) | 0.45 (67%) |
| llama3.2-1b | 4.11 | 1.01 (59%) | 1.14 (53%) | 0.68 (89%) | 0.86 (70%) | 3.08 (20%) | 0.68 (88%) |  |  |  |
| llama3.1-70b-L1 | 3.84 | 0.65 (68%) | 0.73 (61%) | 0.48 (93%) | 0.62 (72%) | 2.17 (21%) | 0.51 (88%) |  |  |  |
| qwen3-30b-a3b-L2 | 3.86 | 1.11 (58%) | 1.11 (58%) | 0.72 (90%) | 1.11 (58%) | 3.05 (21%) | 0.72 (90%) | 1.96 (33%) | 1.73 (37%) | 1.13 (57%) |
| deepseek-v3-fp8-L1E48 | 3.88 | 0.91 (66%) | 1.08 (56%) | 0.71 (86%) | 0.84 (72%) | 2.98 (20%) | 0.69 (87%) |  |  |  |

Time relative to `safetensors` (median over workloads, range):

- runai-streamer: 0.79x (range 0.65x to 0.84x)
- safetensors-prefetch: 0.81x (range 0.65x to 0.90x)
- torch-bin-mmap: 0.97x (range 0.92x to 1.01x)
- safetensors: 1.00x (range 1.00x to 1.00x)
- fastsafetensors: 1.09x (range 1.00x to 1.28x)
- reference-pread: 1.17x (range 1.00x to 1.33x)
- tensorizer: 1.51x (range 1.26x to 1.76x)
- torch-bin: 1.61x (range 1.55x to 1.66x)
- safetensors-bytes: 3.49x (range 2.74x to 3.58x)

## Median seconds and efficiency, profile `warm`

| workload | ceiling GB/s | fastsafetensors | reference-pread | runai-streamer | safetensors | safetensors-bytes | safetensors-prefetch | tensorizer | torch-bin | torch-bin-mmap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3-0.6b | | 0.49 | 0.44 | 0.35 | 0.02 | 1.43 | 0.20 | 0.54 | 0.76 | 0.04 |
| llama3.2-1b | | 0.93 | 0.89 | 0.67 | 0.03 | 3.16 | 0.35 |  |  |  |
| llama3.1-70b-L1 | | 0.68 | 0.59 | 0.47 | 0.02 | 2.12 | 0.26 |  |  |  |
| qwen3-30b-a3b-L2 | | 0.98 | 0.93 | 0.70 | 0.05 | 3.12 | 0.37 | 1.37 | 1.57 | 0.08 |
| deepseek-v3-fp8-L1E48 | | 0.94 | 0.89 | 0.67 | 0.03 | 2.84 | 0.33 |  |  |  |

Time relative to `safetensors` (median over workloads, range):

- safetensors: 1.00x (range 1.00x to 1.00x)
- torch-bin-mmap: 1.72x (range 1.61x to 1.84x)
- safetensors-prefetch: 9.72x (range 8.11x to 12.13x)
- runai-streamer: 19.42x (range 14.41x to 21.91x)
- reference-pread: 25.77x (range 17.78x to 27.75x)
- tensorizer: 26.14x (range 21.94x to 30.34x)
- fastsafetensors: 27.49x (range 19.82x to 31.97x)
- torch-bin: 32.71x (range 30.71x to 34.71x)
- safetensors-bytes: 82.54x (range 58.21x to 98.85x)

## Tensor-size sweep (1 GiB total)


Profile `local`: GB/s by tensor size

| loader | 64KiB | 1MiB | 4MiB | 16MiB | 256MiB | per-tensor cost (us, fit) | 64KiB vs best |
|---|---:|---:|---:|---:|---:|---:|---:|
| fastsafetensors | 1.40 | 1.80 | 2.08 | 1.95 | 2.05 | 13.8 | 0.67x |
| reference-pread | 1.46 | 2.12 | 1.97 | 2.06 | 1.95 | 12.7 | 0.69x |
| runai-streamer | 1.85 | 2.80 | 3.19 | 3.32 | 3.06 | 14.6 | 0.56x |
| safetensors | 1.44 | 1.68 | 2.09 | 2.78 | 2.58 | 16.9 | 0.52x |
| safetensors-bytes | 0.64 | 0.70 | 0.74 | 0.81 | 0.71 | 13.8 | 0.79x |
| safetensors-prefetch | 1.58 | 3.07 | 3.13 | 3.02 | 3.34 | 21.0 | 0.47x |

Profile `warm`: GB/s by tensor size

| loader | 64KiB | 1MiB | 4MiB | 16MiB | 256MiB | per-tensor cost (us, fit) | 64KiB vs best |
|---|---:|---:|---:|---:|---:|---:|---:|
| fastsafetensors | 1.40 | 1.96 | 1.77 | 2.10 | 1.39 | 9.3 | 0.67x |
| reference-pread | 1.63 | 2.66 | 2.64 | 2.59 | 2.53 | 15.2 | 0.61x |
| runai-streamer | 1.60 | 3.14 | 2.87 | 3.20 | 3.32 | 20.4 | 0.48x |
| safetensors | 2.84 | 29.45 | 45.11 | 56.32 | 67.09 | 22.1 | 0.04x |
| safetensors-bytes | 0.64 | 0.86 | 0.79 | 0.83 | 0.77 | 22.1 | 0.74x |
| safetensors-prefetch | 1.97 | 4.92 | 5.54 | 5.66 | 5.67 | 21.7 | 0.35x |

## Emulated latency sweep (300 MB/s)

| workload | loader | 0.25 ms | 1 ms | 4 ms | 4 ms / 0.25 ms | CPU-bound at any point |
|---|---|---:|---:|---:|---:|---|
| llama3.1-70b-L1 | fastsafetensors | 5.79 | 5.78 | 5.79 | 1.00x | no |
| llama3.1-70b-L1 | reference-pread | 5.74 | 5.74 | 5.74 | 1.00x | no |
| llama3.1-70b-L1 | runai-streamer | 5.75 | 5.74 | 5.76 | 1.00x | no |
| llama3.1-70b-L1 | safetensors | 5.75 | 5.77 | 5.81 | 1.01x | no |
| llama3.1-70b-L1 | safetensors-prefetch | 5.78 | 5.77 | 5.78 | 1.00x | no |
| qwen3-0.6b | fastsafetensors | 4.04 | 4.05 | 4.05 | 1.00x | no |
| qwen3-0.6b | reference-pread | 4.00 | 4.01 | 4.02 | 1.00x | no |
| qwen3-0.6b | runai-streamer | 4.01 | 4.02 | 4.04 | 1.01x | no |
| qwen3-0.6b | safetensors | 4.14 | 4.20 | 4.23 | 1.02x | no |
| qwen3-0.6b | safetensors-prefetch | 4.04 | 4.05 | 4.06 | 1.00x | no |
| qwen3-30b-a3b-L2 | fastsafetensors | 8.44 | 8.45 | 8.44 | 1.00x | no |
| qwen3-30b-a3b-L2 | reference-pread | 8.37 | 8.36 | 8.37 | 1.00x | no |
| qwen3-30b-a3b-L2 | runai-streamer | 8.37 | 8.37 | 8.39 | 1.00x | no |
| qwen3-30b-a3b-L2 | safetensors | 9.12 | 9.08 | 9.45 | 1.04x | no |
| qwen3-30b-a3b-L2 | safetensors-prefetch | 8.46 | 8.46 | 8.47 | 1.00x | no |

## Truncation linearity (local)

- qwen3-30b-a3b / fastsafetensors: L1=0.53s, L2=1.11s, L3=1.49s; slope 0.48 s/layer, intercept 0.08 s, R^2 0.986
- qwen3-30b-a3b / runai-streamer: L1=0.40s, L2=0.72s, L3=1.10s; slope 0.35 s/layer, intercept 0.05 s, R^2 0.997
- qwen3-30b-a3b / safetensors: L1=0.51s, L2=1.11s, L3=1.66s; slope 0.57 s/layer, intercept -0.06 s, R^2 0.999
- llama3.1-70b / fastsafetensors: L1=0.65s, L2=1.41s; slope 0.76 s/layer, intercept -0.10 s, R^2 1.000
- llama3.1-70b / runai-streamer: L1=0.48s, L2=0.95s; slope 0.47 s/layer, intercept 0.01 s, R^2 1.000
- llama3.1-70b / safetensors: L1=0.62s, L2=1.21s; slope 0.59 s/layer, intercept 0.03 s, R^2 1.000

## Run:ai Model Streamer I/O strategies (tuned division, cold local, reporting off)

| workload | runai-streamer[fs_strategy=io_uring_direct] | runai-streamer[fs_strategy=libaio_direct] | runai-streamer[fs_strategy=sync_buffered] | runai-streamer[no_register_buffers=True] |
|---|---:|---:|---:|---:|
| llama3.1-70b-L1 | 0.46 s (CPU 0.3 s) | 0.55 s (CPU 0.4 s) | 0.52 s (CPU 0.8 s) | 0.47 s (CPU 0.4 s) |
| qwen3-0.6b | 0.38 s (CPU 0.3 s) | 0.44 s (CPU 0.4 s) | 0.39 s (CPU 0.5 s) | 0.36 s (CPU 0.3 s) |
| qwen3-30b-a3b-L2 | 0.72 s (CPU 0.5 s) | 0.74 s (CPU 0.6 s) | 0.92 s (CPU 1.5 s) | 0.71 s (CPU 0.5 s) |

For reference, default division on the same host: llama3.1-70b-L1: runai-streamer 0.48 s; qwen3-0.6b: runai-streamer 0.39 s; qwen3-30b-a3b-L2: runai-streamer 0.72 s

## microVM regime (free page reporting on): mechanism check

| workload | fastsafetensors | runai-streamer | runai-streamer[fs_strategy=libaio_direct] | runai-streamer[fs_strategy=sync_buffered] | runai-streamer[no_register_buffers=True] | safetensors |
|---|---:|---:|---:|---:|---:|---:|
| llama3.1-70b-L1 | 1.34 s (CPU 2.3 s) | 4.68 s (CPU 4.5 s) | 3.02 s (CPU 3.0 s) | 2.56 s (CPU 4.9 s) | 1.85 s (CPU 1.8 s) | 1.17 s (CPU 1.2 s) |
| qwen3-0.6b | 0.84 s (CPU 1.6 s) | 2.40 s (CPU 2.3 s) | 1.70 s (CPU 1.5 s) | 1.84 s (CPU 3.4 s) | 1.94 s (CPU 1.9 s) | 1.63 s (CPU 1.4 s) |
| qwen3-30b-a3b-L2 | 2.29 s (CPU 4.1 s) | 6.74 s (CPU 6.5 s) | 3.35 s (CPU 3.2 s) | 4.80 s (CPU 8.9 s) | 3.07 s (CPU 3.1 s) | 2.63 s (CPU 1.9 s) |

## Transparent huge pages = always (cold local), vs default `madvise`

| workload | loader | THP madvise (s) | THP always (s) | ratio | minor faults madvise -> always |
|---|---|---:|---:|---:|---|
| llama3.1-70b-L1 | fastsafetensors | 0.65 | 0.58 | 0.88x | 422087 -> 1832 |
| llama3.1-70b-L1 | reference-pread | 0.73 | 0.72 | 0.99x | 418237 -> 1263 |
| llama3.1-70b-L1 | runai-streamer | 0.48 | 0.47 | 0.97x | 2358 -> 2358 |
| llama3.1-70b-L1 | safetensors | 0.62 | 0.69 | 1.11x | 7147 -> 7072 |
| llama3.1-70b-L1 | safetensors-bytes | 2.17 | 1.35 | 0.62x | 836134 -> 5533 |
| llama3.1-70b-L1 | safetensors-prefetch | 0.51 | 0.52 | 1.03x | 68307 -> 11079 |
| qwen3-30b-a3b-L2 | fastsafetensors | 1.11 | 0.84 | 0.76x | 613157 -> 2953 |
| qwen3-30b-a3b-L2 | reference-pread | 1.11 | 0.92 | 0.83x | 608963 -> 1903 |
| qwen3-30b-a3b-L2 | runai-streamer | 0.72 | 0.73 | 1.01x | 6536 -> 6534 |
| qwen3-30b-a3b-L2 | safetensors | 1.11 | 1.06 | 0.96x | 14515 -> 14518 |
| qwen3-30b-a3b-L2 | safetensors-bytes | 3.05 | 2.70 | 0.88x | 1217446 -> 562849 |
| qwen3-30b-a3b-L2 | safetensors-prefetch | 0.72 | 0.75 | 1.04x | 68879 -> 11640 |

## Failures

