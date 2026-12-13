#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

ENV_FILE="$ROOT_DIR/.env"
ENV_ONLY=0

usage() {
  cat <<'EOF'
Usage: ./start.sh [--env-only] [--help]

Interactive setup wizard for RSI Loop:
  1. Walks through creating or updating .env (Hub auth, preset, datasets, hardware)
  2. Checks Python environment and validates config/data (`python -m rsi check`)
  3. Optionally launches baseline eval, 1 iteration, or a full run

Options:
  --env-only   Only create/update .env and exit
  -h, --help   Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --env-only) ENV_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

# Read an existing key from .env (if present) without sourcing arbitrary code.
read_existing() {
  local key="$1"
  local default_val="${2:-}"
  if [ ! -f "$ENV_FILE" ]; then
    printf '%s' "$default_val"
    return
  fi
  local line
  line="$(grep -E "^[[:space:]]*(export[[:space:]]+)?${key}=" "$ENV_FILE" | tail -n 1 || true)"
  if [ -z "$line" ]; then
    printf '%s' "$default_val"
    return
  fi
  local val="${line#*=}"
  # Trim surrounding whitespace
  val="$(printf '%s' "$val" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
  # Strip matching surrounding quotes
  case "$val" in
    \"*\") val="${val#\"}"; val="${val%\"}" ;;
    \'*\') val="${val#\'}"; val="${val%\'}" ;;
  esac
  if [ -z "$val" ]; then
    printf '%s' "$default_val"
  else
    printf '%s' "$val"
  fi
}

# Quote a value for .env when it contains whitespace or special characters.
format_env_val() {
  local val="$1"
  if [ -z "$val" ]; then
    printf ''
    return
  fi
  case "$val" in
    *[[:space:]\#\"\']*)
      local escaped
      escaped="$(printf '%s' "$val" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g')"
      printf '"%s"' "$escaped"
      ;;
    *)
      printf '%s' "$val"
      ;;
  esac
}

prompt_val() {
  local label="$1"
  local current="$2"
  local hint="${3:-}"
  local display="$current"
  if [ -z "$display" ] && [ -n "$hint" ]; then
    display="$hint"
  fi
  local reply=""
  if [ -n "$display" ]; then
    printf '%s [%s]: ' "$label" "$display" >&2
  else
    printf '%s: ' "$label" >&2
  fi
  IFS= read -r reply || true
  if [ -z "$reply" ]; then
    printf '%s' "$current"
  elif [ "$reply" = "-" ]; then
    printf ''
  else
    printf '%s' "$reply"
  fi
}

prompt_secret() {
  local label="$1"
  local current="$2"
  local status="not set"
  if [ -n "$current" ]; then
    status="already set; Enter to keep, '-' to clear"
  fi
  printf '%s [%s]: ' "$label" "$status" >&2
  local reply=""
  IFS= read -rs reply || true
  printf '\n' >&2
  if [ -z "$reply" ]; then
    printf '%s' "$current"
  elif [ "$reply" = "-" ]; then
    printf ''
  else
    printf '%s' "$reply"
  fi
}

prompt_yes_no() {
  local label="$1"
  local default_yn="$2" # y or n
  local suffix="[y/N]"
  if [ "$default_yn" = "y" ]; then
    suffix="[Y/n]"
  fi
  printf '%s %s: ' "$label" "$suffix" >&2
  local reply=""
  IFS= read -r reply || true
  reply="$(printf '%s' "$reply" | tr '[:upper:]' '[:lower:]')"
  if [ -z "$reply" ]; then
    [ "$default_yn" = "y" ]
    return
  fi
  case "$reply" in
    y|yes|true|1) return 0 ;;
    *) return 1 ;;
  esac
}

echo "=========================================="
echo "  RSI Loop — Interactive Setup (.env)"
echo "=========================================="
echo "Tip: press Enter to keep the [default], or type '-' to clear a value."
echo

# 1. Choose preset
echo "Choose a YAML preset:"
echo "  1) configs/rsi.yaml             (Qwen3.5-4B, BF16 LoRA — default, 24 GB Mac/CUDA)"
echo "  2) configs/rsi-4090.yaml        (Qwen3.5-4B — RTX 4090 / 24 GB CUDA tuned)"
echo "  3) configs/unguarded-qwen.yaml  (Qwen3.5-4B — r=64 + rsLoRA + DPO + pinned base judge)"
echo "  4) configs/qwen3.8-27b.yaml     (Qwen3.8-27B 4-bit — tight on 24 GB)"
echo "  5) configs/qwen4.yaml           (Qwen4-35B-A3B MoE — 40 GB+ for training)"
printf 'Preset [1]: '
IFS= read -r preset_choice || true
case "${preset_choice:-1}" in
  1) CONFIG_PATH="configs/rsi.yaml" ;;
  2) CONFIG_PATH="configs/rsi-4090.yaml" ;;
  3) CONFIG_PATH="configs/unguarded-qwen.yaml" ;;
  4) CONFIG_PATH="configs/qwen3.8-27b.yaml" ;;
  5) CONFIG_PATH="configs/qwen4.yaml" ;;
  *)
    if [ -f "$preset_choice" ]; then
      CONFIG_PATH="$preset_choice"
    else
      echo "Unrecognized choice '$preset_choice'; using configs/rsi.yaml"
      CONFIG_PATH="configs/rsi.yaml"
    fi
    ;;
esac
echo "Selected preset: $CONFIG_PATH"
echo

# Load current values from existing .env
HF_TOKEN="$(read_existing HF_TOKEN "")"
RSI_HUB_PUSH="$(read_existing RSI_HUB_PUSH "false")"
RSI_HUB_PRIVATE="$(read_existing RSI_HUB_PRIVATE "true")"
RSI_HUB_DATASET_REPO="$(read_existing RSI_HUB_DATASET_REPO "")"
RSI_HUB_MODEL_REPO="$(read_existing RSI_HUB_MODEL_REPO "")"

RSI_WORKDIR="$(read_existing RSI_WORKDIR "runs")"
RSI_RUN_NAME="$(read_existing RSI_RUN_NAME "")"
RSI_BASE_MODEL="$(read_existing RSI_BASE_MODEL "")"
RSI_ITERATIONS="$(read_existing RSI_ITERATIONS "")"
RSI_TASKS_PER_ITERATION="$(read_existing RSI_TASKS_PER_ITERATION "")"
RSI_SEED="$(read_existing RSI_SEED "")"

RSI_DATA_SEED="$(read_existing RSI_DATA_SEED "")"
RSI_DATA_EVAL="$(read_existing RSI_DATA_EVAL "")"
RSI_DATA_PROBES="$(read_existing RSI_DATA_PROBES "")"
RSI_DATA_GENERAL="$(read_existing RSI_DATA_GENERAL "")"

RSI_JUDGE_MODEL="$(read_existing RSI_JUDGE_MODEL "")"
RSI_JUDGE_EVAL_MODEL="$(read_existing RSI_JUDGE_EVAL_MODEL "")"
RSI_SYSTEM_PROMPT="$(read_existing RSI_SYSTEM_PROMPT "")"
RSI_ENABLE_THINKING="$(read_existing RSI_ENABLE_THINKING "")"
RSI_REASONING_EFFORT="$(read_existing RSI_REASONING_EFFORT "")"

RSI_GENERATE_BACKEND="$(read_existing RSI_GENERATE_BACKEND "")"
RSI_GENERATE_NUM_SAMPLES="$(read_existing RSI_GENERATE_NUM_SAMPLES "")"
RSI_GENERATE_BATCH_SIZE="$(read_existing RSI_GENERATE_BATCH_SIZE "")"
RSI_GENERATE_DTYPE="$(read_existing RSI_GENERATE_DTYPE "")"
RSI_TRUST_REMOTE_CODE="$(read_existing RSI_TRUST_REMOTE_CODE "")"

RSI_TRAIN_BACKEND="$(read_existing RSI_TRAIN_BACKEND "")"
RSI_TRAIN_RESUME_FROM="$(read_existing RSI_TRAIN_RESUME_FROM "")"
RSI_TRAIN_CUMULATIVE="$(read_existing RSI_TRAIN_CUMULATIVE "")"
RSI_TRAIN_LOAD_IN_4BIT="$(read_existing RSI_TRAIN_LOAD_IN_4BIT "")"
RSI_TRAIN_MAX_SEQ_LENGTH="$(read_existing RSI_TRAIN_MAX_SEQ_LENGTH "")"
RSI_TRAIN_BATCH_SIZE="$(read_existing RSI_TRAIN_BATCH_SIZE "")"
RSI_TRAIN_GRAD_ACCUM="$(read_existing RSI_TRAIN_GRAD_ACCUM "")"
RSI_TRAIN_EPOCHS="$(read_existing RSI_TRAIN_EPOCHS "")"
RSI_TRAIN_LR="$(read_existing RSI_TRAIN_LR "")"
RSI_TRAIN_R="$(read_existing RSI_TRAIN_R "")"
RSI_TRAIN_MERGE="$(read_existing RSI_TRAIN_MERGE "")"
RSI_TRAIN_PREFERENCE_ENABLED="$(read_existing RSI_TRAIN_PREFERENCE_ENABLED "")"
RSI_TRAIN_PREFERENCE_METHOD="$(read_existing RSI_TRAIN_PREFERENCE_METHOD "")"

# 2. Hugging Face auth & Hub
echo "--- Hugging Face & Publishing ---"
HF_TOKEN="$(prompt_secret "HF_TOKEN (needed for gated models or Hub push)" "$HF_TOKEN")"

push_default="n"
if [ "$(printf '%s' "$RSI_HUB_PUSH" | tr '[:upper:]' '[:lower:]')" = "true" ]; then
  push_default="y"
fi
if prompt_yes_no "Enable automatic push to Hugging Face Hub (RSI_HUB_PUSH)?" "$push_default"; then
  RSI_HUB_PUSH="true"
  RSI_HUB_DATASET_REPO="$(prompt_val "HF dataset repo (e.g. yourname/rsi-data)" "$RSI_HUB_DATASET_REPO")"
  RSI_HUB_MODEL_REPO="$(prompt_val "HF model repo (e.g. yourname/rsi-model)" "$RSI_HUB_MODEL_REPO")"
  priv_default="y"
  if [ "$(printf '%s' "$RSI_HUB_PRIVATE" | tr '[:upper:]' '[:lower:]')" = "false" ]; then
    priv_default="n"
  fi
  if prompt_yes_no "Keep Hub repos private (RSI_HUB_PRIVATE)?" "$priv_default"; then
    RSI_HUB_PRIVATE="true"
  else
    RSI_HUB_PRIVATE="false"
  fi
else
  RSI_HUB_PUSH="false"
fi
echo

# 3. Run basics
echo "--- Run Basics (blank = use preset default) ---"
RSI_RUN_NAME="$(prompt_val "Run name (RSI_RUN_NAME)" "$RSI_RUN_NAME" "preset default")"
RSI_WORKDIR="$(prompt_val "Output directory (RSI_WORKDIR)" "$RSI_WORKDIR" "runs")"
RSI_ITERATIONS="$(prompt_val "Iterations (RSI_ITERATIONS)" "$RSI_ITERATIONS" "preset default")"
RSI_JUDGE_EVAL_MODEL="$(prompt_val "Held-out eval judge (RSI_JUDGE_EVAL_MODEL: base | same | <hf-id>)" "$RSI_JUDGE_EVAL_MODEL" "preset judge.model")"
echo

# 4. Optional dataset overrides
if prompt_yes_no "Override datasets (seed / eval / probes / general)?" "n"; then
  RSI_DATA_SEED="$(prompt_val "Seed tasks path or HF id (RSI_DATA_SEED)" "$RSI_DATA_SEED" "data/seed.jsonl")"
  RSI_DATA_EVAL="$(prompt_val "Eval tasks path or HF id (RSI_DATA_EVAL)" "$RSI_DATA_EVAL" "data/eval.jsonl")"
  RSI_DATA_PROBES="$(prompt_val "Probes path or 'none' (RSI_DATA_PROBES)" "$RSI_DATA_PROBES" "data/probes.jsonl")"
  RSI_DATA_GENERAL="$(prompt_val "General replay JSONL path (RSI_DATA_GENERAL)" "$RSI_DATA_GENERAL" "none")"
  echo
fi

# 5. Optional model / hardware overrides
if prompt_yes_no "Override model, chat mode, or hardware/training knobs?" "n"; then
  RSI_BASE_MODEL="$(prompt_val "Base model override (RSI_BASE_MODEL)" "$RSI_BASE_MODEL" "preset default")"
  RSI_JUDGE_MODEL="$(prompt_val "Training self-judge (RSI_JUDGE_MODEL: same | base | <hf-id>)" "$RSI_JUDGE_MODEL" "preset default")"
  RSI_ENABLE_THINKING="$(prompt_val "Hybrid thinking (RSI_ENABLE_THINKING: false | true | null)" "$RSI_ENABLE_THINKING" "preset default")"
  RSI_SYSTEM_PROMPT="$(prompt_val "System prompt (RSI_SYSTEM_PROMPT)" "$RSI_SYSTEM_PROMPT" "preset default")"
  RSI_GENERATE_BACKEND="$(prompt_val "Generation backend (RSI_GENERATE_BACKEND: hf | vllm)" "$RSI_GENERATE_BACKEND" "preset default")"
  RSI_GENERATE_BATCH_SIZE="$(prompt_val "Generation batch size (RSI_GENERATE_BATCH_SIZE)" "$RSI_GENERATE_BATCH_SIZE" "preset default")"
  RSI_TRAIN_BACKEND="$(prompt_val "Training backend (RSI_TRAIN_BACKEND: auto | unsloth | transformers)" "$RSI_TRAIN_BACKEND" "preset default")"
  RSI_TRAIN_LOAD_IN_4BIT="$(prompt_val "Load in 4-bit (RSI_TRAIN_LOAD_IN_4BIT: false | true)" "$RSI_TRAIN_LOAD_IN_4BIT" "preset default")"
  RSI_TRAIN_PREFERENCE_ENABLED="$(prompt_val "Enable DPO preference stage (RSI_TRAIN_PREFERENCE_ENABLED: false | true)" "$RSI_TRAIN_PREFERENCE_ENABLED" "preset default")"
  echo
fi

# Write .env atomically with owner-only permissions
TMP_ENV="$(mktemp "$ROOT_DIR/.env.tmp.XXXXXX")"
cat > "$TMP_ENV" <<EOF
# Local runtime config (gitignored). Shell env vars override .env; .env overrides YAML presets.
# Re-run ./start.sh anytime to update, or edit this file directly.

# --- Hugging Face auth & Hub publishing ---
HF_TOKEN=$(format_env_val "$HF_TOKEN")
RSI_HUB_PUSH=$(format_env_val "$RSI_HUB_PUSH")
RSI_HUB_PRIVATE=$(format_env_val "$RSI_HUB_PRIVATE")
RSI_HUB_DATASET_REPO=$(format_env_val "$RSI_HUB_DATASET_REPO")
RSI_HUB_MODEL_REPO=$(format_env_val "$RSI_HUB_MODEL_REPO")

# --- Run & paths ---
RSI_WORKDIR=$(format_env_val "$RSI_WORKDIR")
RSI_RUN_NAME=$(format_env_val "$RSI_RUN_NAME")
RSI_BASE_MODEL=$(format_env_val "$RSI_BASE_MODEL")
RSI_ITERATIONS=$(format_env_val "$RSI_ITERATIONS")
RSI_TASKS_PER_ITERATION=$(format_env_val "$RSI_TASKS_PER_ITERATION")
RSI_SEED=$(format_env_val "$RSI_SEED")

# --- Datasets (local JSONL paths or HF dataset ids) ---
RSI_DATA_SEED=$(format_env_val "$RSI_DATA_SEED")
RSI_DATA_EVAL=$(format_env_val "$RSI_DATA_EVAL")
RSI_DATA_PROBES=$(format_env_val "$RSI_DATA_PROBES")
RSI_DATA_GENERAL=$(format_env_val "$RSI_DATA_GENERAL")

# --- Judge & chat template ---
RSI_JUDGE_MODEL=$(format_env_val "$RSI_JUDGE_MODEL")
RSI_JUDGE_EVAL_MODEL=$(format_env_val "$RSI_JUDGE_EVAL_MODEL")
RSI_SYSTEM_PROMPT=$(format_env_val "$RSI_SYSTEM_PROMPT")
RSI_ENABLE_THINKING=$(format_env_val "$RSI_ENABLE_THINKING")
RSI_REASONING_EFFORT=$(format_env_val "$RSI_REASONING_EFFORT")

# --- Hardware / backend overrides ---
RSI_GENERATE_BACKEND=$(format_env_val "$RSI_GENERATE_BACKEND")
RSI_GENERATE_NUM_SAMPLES=$(format_env_val "$RSI_GENERATE_NUM_SAMPLES")
RSI_GENERATE_BATCH_SIZE=$(format_env_val "$RSI_GENERATE_BATCH_SIZE")
RSI_GENERATE_DTYPE=$(format_env_val "$RSI_GENERATE_DTYPE")
RSI_TRUST_REMOTE_CODE=$(format_env_val "$RSI_TRUST_REMOTE_CODE")

RSI_TRAIN_BACKEND=$(format_env_val "$RSI_TRAIN_BACKEND")
RSI_TRAIN_RESUME_FROM=$(format_env_val "$RSI_TRAIN_RESUME_FROM")
RSI_TRAIN_CUMULATIVE=$(format_env_val "$RSI_TRAIN_CUMULATIVE")
RSI_TRAIN_LOAD_IN_4BIT=$(format_env_val "$RSI_TRAIN_LOAD_IN_4BIT")
RSI_TRAIN_MAX_SEQ_LENGTH=$(format_env_val "$RSI_TRAIN_MAX_SEQ_LENGTH")
RSI_TRAIN_BATCH_SIZE=$(format_env_val "$RSI_TRAIN_BATCH_SIZE")
RSI_TRAIN_GRAD_ACCUM=$(format_env_val "$RSI_TRAIN_GRAD_ACCUM")
RSI_TRAIN_EPOCHS=$(format_env_val "$RSI_TRAIN_EPOCHS")
RSI_TRAIN_LR=$(format_env_val "$RSI_TRAIN_LR")
RSI_TRAIN_R=$(format_env_val "$RSI_TRAIN_R")
RSI_TRAIN_MERGE=$(format_env_val "$RSI_TRAIN_MERGE")
RSI_TRAIN_PREFERENCE_ENABLED=$(format_env_val "$RSI_TRAIN_PREFERENCE_ENABLED")
RSI_TRAIN_PREFERENCE_METHOD=$(format_env_val "$RSI_TRAIN_PREFERENCE_METHOD")
EOF
chmod 600 "$TMP_ENV"
mv "$TMP_ENV" "$ENV_FILE"
echo "Wrote $ENV_FILE (permissions 600)."

if [ "$ENV_ONLY" -eq 1 ]; then
  echo "Next: python -m rsi check --config $CONFIG_PATH"
  exit 0
fi

# Locate Python (or optionally set up .venv via uv)
PYTHON_BIN=""
if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
fi

if [ ! -x "$ROOT_DIR/.venv/bin/python" ] && command -v uv >/dev/null 2>&1; then
  echo
  if prompt_yes_no "No .venv found. Create .venv and install dependencies with uv?" "y"; then
    uv venv --python 3.13
    if command -v nvidia-smi >/dev/null 2>&1; then
      echo "CUDA GPU detected; installing .[unsloth,dev]..."
      uv pip install --python "$ROOT_DIR/.venv/bin/python" -e ".[unsloth,dev]"
    else
      echo "Installing .[train,dev]..."
      uv pip install --python "$ROOT_DIR/.venv/bin/python" -e ".[train,dev]"
    fi
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  fi
fi

if [ -z "$PYTHON_BIN" ]; then
  echo "Python not found on PATH. Activate your environment and run:"
  echo "  python -m rsi check --config $CONFIG_PATH"
  exit 1
fi

echo
echo "Running config and dataset check..."
"$PYTHON_BIN" -m rsi check --config "$CONFIG_PATH"

echo
echo "What would you like to run now?"
echo "  1) 1 iteration end-to-end  (python -m rsi iterate --config $CONFIG_PATH --iterations 1)"
echo "  2) Full loop               (python -m rsi iterate --config $CONFIG_PATH)"
echo "  3) Baseline eval only      (python -m rsi iterate --config $CONFIG_PATH --setup-only)"
echo "  4) Exit (keep .env ready)"
printf 'Choice [4]: '
IFS= read -r run_choice || true
case "${run_choice:-4}" in
  1) exec "$PYTHON_BIN" -m rsi iterate --config "$CONFIG_PATH" --iterations 1 ;;
  2) exec "$PYTHON_BIN" -m rsi iterate --config "$CONFIG_PATH" ;;
  3) exec "$PYTHON_BIN" -m rsi iterate --config "$CONFIG_PATH" --setup-only ;;
  *)
    echo
    echo "Ready. Run anytime with:"
    echo "  $PYTHON_BIN -m rsi iterate --config $CONFIG_PATH --iterations 1"
    ;;
esac
