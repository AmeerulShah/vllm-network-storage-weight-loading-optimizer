#!/usr/bin/env bash
# Regenerate every derived file from the result files.
set -euo pipefail
cd "$(dirname "$0")/.."
R=results
MAIN="$R/A-real-local.jsonl $R/B-formats-local.jsonl $R/C-sweep-local.jsonl $R/D-net-latency.jsonl $R/E-linearity.jsonl"
wload report $MAIN --out $R
python experiments/analyze.py $MAIN $R/F-runai-strategy.jsonl $R/G-thp-always.jsonl \
  $R/env-microvm-fpr/H-mechanism.jsonl > $R/NUMBERS.md
{
  python experiments/compare_env.py $R/A-real-local.jsonl $R/env-microvm-fpr/A-real-local.jsonl \
    | sed 's/^## Profile/## Real-model workloads, profile/'
  python experiments/compare_env.py $R/C-sweep-local.jsonl $R/env-microvm-fpr/C-sweep-local.jsonl \
    | sed '1,5d' | sed 's/^## Profile/## Tensor-size sweep workloads, profile/'
} > $R/ENV-COMPARISON.md
python experiments/update_readme.py $MAIN > /dev/null
echo "regenerated: $R/REPORT.md NUMBERS.md ENV-COMPARISON.md leaderboard.html summary.json figures README.md"
