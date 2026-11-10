#!/usr/bin/env bash
# Run the GIN baseline reproduction on a GPU machine.   Usage: bash baselines/lab_run.sh <stage>
#   data       download the frozen dataset (private GitHub release) and build the official input file
#   verify     check the adapter against the OFFICIAL formatting script on 300k real rows (uses the real datatable here)
#   pilot      2 epochs of seed 1 to measure time per epoch and memory
#   full       the 5 seeds, in the background (nohup); PARALLEL=2 runs two at once if the machine has the RAM/CPU
#   status     progress of every seed + GPU usage
#   aggregate  mean +/- std over finished seeds vs the published 42.20 +/- 0.44
# Overrides: DATA_DIR OUT_ROOT SEEDS PARALLEL PILOT_EPOCHS EPOCHS
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data/multignn}"
OUT_ROOT="${OUT_ROOT:-$ROOT/results/runs/gin_repro}"
SEEDS="${SEEDS:-1 2 3 4 5}"; PARALLEL="${PARALLEL:-1}"; EPOCHS="${EPOCHS:-100}"
if command -v conda >/dev/null 2>&1 && conda env list | grep -q '^multignn '; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate multignn
elif [ -d "$ROOT/.venv-gpu" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv-gpu/bin/activate"
fi
cd "$ROOT"
case "${1:-}" in
  data)
    python scripts/fetch_data.py
    python scripts/make_multignn_input.py --out "$DATA_DIR/Medium_HI/formatted_transactions.csv" ;;
  verify)
    python scripts/fetch_data.py --raw
    python baselines/verify_adapter.py --rows 300000 ;;
  pilot)
    python baselines/run_gin.py --data-dir "$DATA_DIR" --seed 1 --epochs "${PILOT_EPOCHS:-2}" --out-root "$ROOT/results/runs/gin_pilot" --force
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv ;;
  full)
    mkdir -p "$OUT_ROOT"
    nohup bash -c "printf '%s\n' $SEEDS | xargs -P $PARALLEL -I{} python baselines/run_gin.py --data-dir '$DATA_DIR' --seed {} --epochs $EPOCHS --out-root '$OUT_ROOT'" \
      > "$OUT_ROOT/full.log" 2>&1 &
    echo "started seeds [$SEEDS] ($PARALLEL at a time) in the background, pid $!; log: $OUT_ROOT/full.log"
    echo "check progress with: bash baselines/lab_run.sh status" ;;
  status)
    for d in "$OUT_ROOT"/seed_*; do
      [ -d "$d" ] || continue
      s="${d##*_}"
      python baselines/run_gin.py --out-root "$OUT_ROOT" --seed "$s" --parse-only | python -c "import sys,json; m=json.load(sys.stdin); print('seed $s:', m['epochs_completed'], 'epochs done; median epoch', m['median_epoch_seconds'], 's; official-rule test F1:', m['official_rule'])"
    done
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv ;;
  aggregate)
    python baselines/aggregate_gin.py --out-root "$OUT_ROOT" ;;
  *) sed -n 2,11p "$0"; exit 1 ;;
esac
