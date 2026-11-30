#!/usr/bin/env bash
# Reference run behind the published results (2 vCPU, 7.8 GiB, virtio disk, no GPU).
# Resumable: re-running skips configurations that already have enough successful runs.
# Usage: experiments/run_reference.sh DATA_DIR OUT_DIR [PHASES, default ABCDEFG]
set -euo pipefail
DATA=${1:-/var/tmp/wload-data}; OUT=${2:-results}; PHASES=${3:-ABCDEFG}
ST=safetensors,safetensors-prefetch,safetensors-bytes,runai-streamer,fastsafetensors,reference-pread
ST_NET=safetensors,safetensors-prefetch,runai-streamer,fastsafetensors,reference-pread
REAL=qwen3-0.6b,llama3.2-1b,llama3.1-70b-L1,qwen3-30b-a3b-L2,deepseek-v3-fp8-L1E48
SWEEP=sweep-64KiB,sweep-1MiB,sweep-4MiB,sweep-16MiB,sweep-256MiB
R=3
has() { case $PHASES in *$1*) return 0;; *) return 1;; esac; }

if has C; then  # Tensor-size sweep: 1 GiB of tensors from 64 KiB to 256 MiB.
  wload run --workloads $SWEEP --loaders $ST --profiles local,warm --reps $R --data $DATA --out $OUT/C-sweep-local.jsonl
  rm -rf $DATA/sweep-*
fi
if has A; then  # Real workloads on real storage paths: cold local disk and warm page cache.
  wload run --workloads $REAL --loaders $ST --profiles local,warm --reps $R --data $DATA --out $OUT/A-real-local.jsonl
  rm -rf $DATA/llama3.2-1b $DATA/deepseek-v3-fp8-L1E48   # disk budget
fi
if has B; then  # Other checkpoint formats (same bytes, different files).
  wload run --workloads qwen3-0.6b,qwen3-30b-a3b-L2 --loaders tensorizer,torch-bin,torch-bin-mmap,safetensors \
    --profiles local,warm --reps $R --data $DATA --out $OUT/B-formats-local.jsonl
  rm -f $DATA/*/pytorch_model.bin $DATA/*/model.tensors
fi
if has D; then  # Latency sweep at a bandwidth this host's CPUs can sustain (emulated, CPU-annotated).
  wload run --workloads qwen3-0.6b,qwen3-30b-a3b-L2,llama3.1-70b-L1 --loaders $ST_NET \
    --profiles net:250us:300,net:1ms:300,net:4ms:300 --reps $R --data $DATA --out $OUT/D-net-latency.jsonl
fi
if has E; then  # Truncation validity: load time should be linear in the number of layers.
  wload run --workloads qwen3-30b-a3b-L1,qwen3-30b-a3b-L2,qwen3-30b-a3b-L3,llama3.1-70b-L1,llama3.1-70b-L2 \
    --loaders safetensors,fastsafetensors,runai-streamer --profiles local --reps $R --data $DATA --out $OUT/E-linearity.jsonl
  rm -rf $DATA/qwen3-30b-a3b-L1 $DATA/qwen3-30b-a3b-L3 $DATA/llama3.1-70b-L2
fi
if has F; then  # Run:ai Model Streamer I/O strategies (tuned division).
  for o in fs_strategy=io_uring_direct fs_strategy=libaio_direct fs_strategy=sync_buffered no_register_buffers=true; do
    wload run --workloads qwen3-0.6b,qwen3-30b-a3b-L2,llama3.1-70b-L1 --loaders runai-streamer \
      --opt runai-streamer:$o --profiles local --reps $R --data $DATA --out $OUT/F-runai-strategy.jsonl
  done
fi
if has G; then  # Transparent huge pages: same runs with THP=always (host setting, needs root).
  THP=/sys/kernel/mm/transparent_hugepage/enabled
  old=$(sed -E 's/.*\[(.*)\].*/\1/' $THP)
  echo always > $THP
  wload run --workloads qwen3-30b-a3b-L2,llama3.1-70b-L1 --loaders $ST --profiles local \
    --reps $R --data $DATA --out $OUT/G-thp-always.jsonl || true
  echo $old > $THP
fi
