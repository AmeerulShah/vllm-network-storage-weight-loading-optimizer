#!/usr/bin/env bash
# H. Mechanism check on the microVM regime: re-enable free page reporting and repeat the
# Run:ai I/O-strategy experiment, to see which knob removes the slowdown.
# Needs root and a kernel with virtio-balloon free page reporting.
# Usage: experiments/run_microvm_mechanism.sh DATA_DIR OUT_DIR
set -euo pipefail
DATA=${1:-/var/tmp/wload-data}; OUT=${2:-results/env-microvm-fpr}
P=/sys/module/page_reporting/parameters/page_reporting_order
old=$(cat $P)
echo 9 > $P   # the host's default: report free 2 MiB blocks to the hypervisor
trap "echo $old > $P" EXIT
wload run --workloads qwen3-0.6b,qwen3-30b-a3b-L2,llama3.1-70b-L1 --loaders runai-streamer,fastsafetensors,safetensors \
  --profiles local --reps 3 --data $DATA --out $OUT/H-mechanism.jsonl
for o in fs_strategy=libaio_direct fs_strategy=sync_buffered no_register_buffers=true; do
  wload run --workloads qwen3-0.6b,qwen3-30b-a3b-L2,llama3.1-70b-L1 --loaders runai-streamer \
    --opt runai-streamer:$o --profiles local --reps 3 --data $DATA --out $OUT/H-mechanism.jsonl
done
