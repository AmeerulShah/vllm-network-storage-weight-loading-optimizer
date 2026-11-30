# Contributing

## Submit results from your hardware

Results from real storage (NFS, Lustre, GPFS, Weka, local NVMe arrays, S3 mounts) and from machines with GPUs are the most valuable contributions.

1. `pip install "vllm-network-storage-weight-loading-optimizer[loaders,report]"`
2. Put the data directory on the storage you want to measure and run, for example:
   `wload run --workloads qwen3-0.6b,qwen3-30b-a3b-L2,llama3.1-70b-L1 --profiles local --reps 5 --data /mnt/your-fs/coldload --out results/<your-name>.jsonl`
3. Open a pull request that adds `results/community/<your-name>.jsonl` and a short `results/community/<your-name>.md` describing the storage (product or file system, network, mount options) and the machine.

Rules for a result to be listed:

- unmodified vllm-network-storage-weight-loading-optimizer release, default division unless labeled tuned;
- at least 3 repetitions per configuration;
- every run passes checksum verification and the cache-state check (both are recorded in the file);
- the `env` block left intact.

## Add a loader

A loader is one function in `src/vllm_network_storage_weight_loading_optimizer/loaders.py` that takes a checkpoint directory and an options dict and returns `{name: torch.Tensor}` on the CPU, all alive at once, plus one entry in `LOADERS` naming its on-disk format, its Python package and its tunable knobs. Call the library the way its own documentation or its vLLM integration does; do not add caching or tricks the library does not ship. Add a test in `tests/test_loaders.py` that loads the tiny test workload and passes verification.

## Add a workload

Add a generator in `src/vllm_network_storage_weight_loading_optimizer/workloads.py` from the model's public `config.json` and keep the source URL in the spec. Keep real tensor names, shapes, dtypes and order. If you truncate, truncate by whole layers or experts and state it in `truncation`.

## Development

```bash
pip install -e ".[loaders,report,dev]"
(cd netfs && go build -mod=vendor -o ../src/vllm_network_storage_weight_loading_optimizer/bin/wload-netfs .)
pytest -q
```
