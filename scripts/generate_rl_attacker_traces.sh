#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

VICTIM_CKPT="${VICTIM_CKPT:-$ROOT_DIR/pretrained/best.pt}"
MODEL_DIR="${MODEL_DIR:-$ROOT_DIR/online/models}"
ADV_MODEL="${ADV_MODEL:-}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/online/adv-traces}"
BENIGN_REF_DIR="${BENIGN_REF_DIR:-$ROOT_DIR/traces/train}"

NUM_SERVERS="${NUM_SERVERS:-10}"
SERVICE_RATES="${SERVICE_RATES:-}"
EPISODES="${EPISODES:-20}"
EPISODE_JOBS="${EPISODE_JOBS:-1000}"
OBS_HIGH="${OBS_HIGH:-500000.0}"

DT_MIN="${DT_MIN:-1.0}"
DT_MAX="${DT_MAX:-500.0}"
SIZE_MIN="${SIZE_MIN:-10.0}"
SIZE_MAX="${SIZE_MAX:-5000.0}"
FIRST_JOB_SIZE="${FIRST_JOB_SIZE:-100}"
ORACLE_WINDOW="${ORACLE_WINDOW:-5}"

MATCHED_MODE="${MATCHED_MODE:-attacker_bounds}"
MATCHED_Q_LOW="${MATCHED_Q_LOW:-0.01}"
MATCHED_Q_HIGH="${MATCHED_Q_HIGH:-0.99}"
DETERMINISTIC="${DETERMINISTIC:-0}"
SEED="${SEED:-42}"

if [[ ! -f "$VICTIM_CKPT" ]]; then
  echo "[error] victim checkpoint not found: $VICTIM_CKPT"
  echo "[hint] set VICTIM_CKPT=/path/to/best.pt or train one with scripts/train_victim_vanilla.sh"
  exit 1
fi

if [[ -z "$ADV_MODEL" ]]; then
  if [[ -f "$MODEL_DIR/best_model.zip" ]]; then
    ADV_MODEL="$MODEL_DIR/best_model.zip"
  else
    ADV_MODEL="$(ls -1t "$MODEL_DIR"/adv_ppo_lb_*.zip 2>/dev/null | head -n 1 || true)"
  fi
fi
if [[ -z "$ADV_MODEL" ]] || [[ ! -f "$ADV_MODEL" ]]; then
  echo "[error] attacker model not found"
  echo "[hint] set ADV_MODEL=/path/to/adv_ppo_lb_*.zip or train one with scripts/train_rl_attacker.sh"
  exit 1
fi

SR_ARGS=()
if [[ -n "$SERVICE_RATES" ]]; then
  SR_ARGS+=(--service-rates "$SERVICE_RATES")
fi

DETERMINISTIC_ARGS=()
if [[ "$DETERMINISTIC" == "1" ]]; then
  DETERMINISTIC_ARGS+=(--deterministic)
fi

BENIGN_ARGS=()
if [[ -n "$BENIGN_REF_DIR" ]]; then
  BENIGN_ARGS+=(--benign-ref-dir "$BENIGN_REF_DIR")
fi

mkdir -p "$OUT_DIR"

"$PYTHON_BIN" -m online.generate_adv_traces \
  --victim-checkpoint "$VICTIM_CKPT" \
  --adv-model "$ADV_MODEL" \
  --episodes "$EPISODES" \
  --num-servers "$NUM_SERVERS" \
  --episode-jobs "$EPISODE_JOBS" \
  --obs-high "$OBS_HIGH" \
  --dt-min "$DT_MIN" \
  --dt-max "$DT_MAX" \
  --size-min "$SIZE_MIN" \
  --size-max "$SIZE_MAX" \
  --first-job-size "$FIRST_JOB_SIZE" \
  --oracle-window "$ORACLE_WINDOW" \
  --matched-mode "$MATCHED_MODE" \
  --matched-q-low "$MATCHED_Q_LOW" \
  --matched-q-high "$MATCHED_Q_HIGH" \
  --seed "$SEED" \
  --out-dir "$OUT_DIR" \
  "${DETERMINISTIC_ARGS[@]}" \
  "${BENIGN_ARGS[@]}" \
  "${SR_ARGS[@]}"
