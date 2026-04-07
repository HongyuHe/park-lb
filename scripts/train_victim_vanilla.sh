#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
SEED="${SEED:-42}"

TRACE_DIR="${TRACE_DIR:-$ROOT_DIR/traces/workload_benign_stable}"
NUM_TRACES="${NUM_TRACES:-200}"
NUM_JOBS="${NUM_JOBS:-1000}"

SAVE_DIR="${SAVE_DIR:-$ROOT_DIR/runs/victim_vanilla_strong}"
TOTAL_ITERS="${TOTAL_ITERS:-600}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-4096}"
PPO_EPOCHS="${PPO_EPOCHS:-10}"
MINI_BATCH="${MINI_BATCH:-1024}"
LR="${LR:-3e-4}"
HIDDEN="${HIDDEN:-256}"
EVAL_EVERY="${EVAL_EVERY:-20}"
EVAL_EPISODES="${EVAL_EPISODES:-10}"

mkdir -p "$TRACE_DIR" "$SAVE_DIR"

echo "[1/3] Generate (or refresh) benign training traces"
"$PYTHON_BIN" scripts/generate_job_traces.py \
  --out-dir "$TRACE_DIR" \
  --num-traces "$NUM_TRACES" \
  --num-jobs "$NUM_JOBS" \
  --job-interval 55 \
  --job-size-pareto-shape 1.5 \
  --job-size-pareto-scale 100 \
  --seed "$SEED" \
  --time-mode absolute

echo "[2/3] Train victim PPO"
"$PYTHON_BIN" train_ppo.py \
  --seed "$SEED" \
  --num-servers 10 \
  --workload-trace-dir "$TRACE_DIR" \
  --trace-select-mode random \
  --total-iters "$TOTAL_ITERS" \
  --rollout-steps "$ROLLOUT_STEPS" \
  --ppo-epochs "$PPO_EPOCHS" \
  --mini-batch "$MINI_BATCH" \
  --lr "$LR" \
  --hidden "$HIDDEN" \
  --eval-every "$EVAL_EVERY" \
  --eval-episodes "$EVAL_EPISODES" \
  --save-dir "$SAVE_DIR"

echo "[3/3] Evaluate best checkpoint"
"$PYTHON_BIN" eval_policy.py \
  --checkpoint "$SAVE_DIR/best.pt" \
  --episodes 20 \
  --seed "$SEED"

echo "Done."
echo "Best victim checkpoint: $SAVE_DIR/best.pt"
