# Changelog

## 0.1.0 (2026-11-30)

- Named `vllm-network-storage-weight-loading-optimizer` (working name: coldload); the command is `wload`.
- `wload doctor`: times each vLLM loader on one shard of your checkpoint with a cold cache, inside your memory limit, and prints the fastest `vllm serve` command that fits.
- `wload k8s`: writes a Kubernetes Job that runs doctor where your server runs.
- Benchmark, network-storage emulator (`wload-netfs`) and reference results.
