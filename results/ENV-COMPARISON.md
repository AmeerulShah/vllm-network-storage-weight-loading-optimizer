# Host memory regime comparison (generated)

Regime A: results/A-real-local.jsonl (free page reporting off; first-touch calibration median 6.5 GB/s)
Regime B: results/env-microvm-fpr/A-real-local.jsonl (free page reporting on: freed memory is returned to the hypervisor)

## Real-model workloads, profile `local` (5 workloads)

| loader | time B / time A (median, range) | median rank A | median rank B | extra RAM (A) |
|---|---:|---:|---:|---:|
| fastsafetensors | 1.32x (1.06-1.41) | 4 | 1 | 1.01x |
| safetensors | 1.60x (1.24-2.24) | 3 | 2 | 0.00x |
| reference-pread | 3.55x (1.52-4.47) | 5 | 4 | 1.00x |
| safetensors-prefetch | 3.89x (2.01-4.04) | 2 | 3 | 0.11x |
| safetensors-bytes | 4.57x (3.92-4.77) | 6 | 6 | 2.00x |
| runai-streamer | 7.35x (6.70-10.40) | 1 | 5 | 1.00x |

## Real-model workloads, profile `warm` (5 workloads)

| loader | time B / time A (median, range) | median rank A | median rank B | extra RAM (A) |
|---|---:|---:|---:|---:|
| safetensors-prefetch | 1.79x (1.10-2.76) | 2 | 2 | 0.11x |
| fastsafetensors | 1.81x (1.25-3.67) | 5 | 3 | 1.01x |
| reference-pread | 2.65x (1.32-3.35) | 4 | 4 | 1.00x |
| safetensors-bytes | 3.04x (2.03-4.10) | 6 | 6 | 2.00x |
| safetensors | 5.91x (0.97-16.77) | 1 | 1 | 0.00x |
| runai-streamer | 11.70x (8.91-12.46) | 3 | 5 | 1.00x |

## Tensor-size sweep workloads, profile `local` (5 workloads)

| loader | time B / time A (median, range) | median rank A | median rank B | extra RAM (A) |
|---|---:|---:|---:|---:|
| fastsafetensors | 1.19x (1.02-1.29) | 4 | 1 | 1.02x |
| safetensors | 1.46x (1.12-1.72) | 3 | 2 | 0.00x |
| reference-pread | 1.82x (1.70-2.05) | 4 | 3 | 1.00x |
| safetensors-bytes | 3.23x (3.18-4.06) | 6 | 6 | 2.00x |
| safetensors-prefetch | 4.29x (1.96-4.56) | 2 | 4 | 0.25x |
| runai-streamer | 8.77x (2.98-9.15) | 1 | 5 | 1.00x |

## Tensor-size sweep workloads, profile `warm` (5 workloads)

| loader | time B / time A (median, range) | median rank A | median rank B | extra RAM (A) |
|---|---:|---:|---:|---:|
| safetensors | 1.02x (0.95-6.60) | 1 | 1 | 0.00x |
| fastsafetensors | 1.09x (0.73-1.41) | 5 | 4 | 1.02x |
| safetensors-prefetch | 1.13x (1.03-1.39) | 2 | 2 | 0.21x |
| reference-pread | 1.27x (1.10-1.49) | 4 | 3 | 1.00x |
| safetensors-bytes | 1.71x (1.26-1.86) | 6 | 5 | 2.00x |
| runai-streamer | 9.43x (4.88-10.59) | 3 | 6 | 1.00x |

