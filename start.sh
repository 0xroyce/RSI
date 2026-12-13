#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

ENV_FILE="${RSI_ENV_FILE:-$ROOT_DIR/.env}"
ENV_ONLY=0

usage() {
  cat <<'EOF'
Usage: ./start.sh [--env-only] [--env-file PATH] [--help]

Interactive setup for RSI Loop:
  1. Sets up a focused .env (HF token, Hub repos, and optional path/model overrides)
  2. Checks Python environment and validates config/data (`python -m rsi check`)
  3. Optionally launches baseline eval, 1 iteration, or a full run

All training, LoRA, judge, and DPO hyperparameters live in configs/*.yaml.

Options:
  --env-only        Only create/update .env and exit
  --env-file PATH   Target env file (default: $RSI_ENV_FILE or ./.env)
  -h, --help        Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --env-only) ENV_ONLY=1 ;;
    --env-file)
      shift
      if [ $# -eq 0 ]; then
        echo "--env-file requires a path" >&2
        exit 2
      fi
      ENV_FILE="$1"
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

# Read and properly unescape an existing key from .env without sourcing arbitrary code.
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
  val="$(printf '%s' "$val" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
  case "$val" in
    \"*\")
      val="${val#\"}"
      val="${val%\"}"
      val="$(printf '%s' "$val" | sed -e 's/\\"/"/g' -e 's/\\\\/\\/g')"
      ;;
    \'*\')
      val="${val#\'}"
      val="${val%\'}"
      ;;
    *)
      val="$(printf '%s' "$val" | sed -E -e 's/[[:space:]]+#.*$//' -e 's/[[:space:]]*$//')"
      ;;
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
  local default_yn="$2"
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
echo "  RSI Loop — Setup (.env)"
echo "=========================================="
echo "Target env file: $ENV_FILE"
echo "Tip: press Enter to keep [default], or type '-' to clear a value."
echo

# 1. Choose YAML preset
echo "Choose a YAML preset (edit the YAML for LoRA/judge/DPO/GRPO knobs):"
echo "  1) configs/rsi.yaml             (Qwen3.5-4B, BF16 LoRA — default, 24 GB Mac/CUDA)"
echo "  2) configs/rsi-4090.yaml        (Qwen3.5-4B — RTX 4090 / 24 GB CUDA tuned)"
echo "  3) configs/rsi-10x.yaml         (Qwen3.5-4B — GRPO/DAPO RLVR + repair + AZR self-play + vLLM hot-swap)"
echo "  4) configs/unguarded-qwen.yaml  (Qwen3.5-4B — guardrail-removal, r=64 + rsLoRA + on-policy DPO)"
echo "  5) configs/qwen3.8-27b.yaml     (Qwen3.8-27B 4-bit — tight on 24 GB)"
echo "  6) configs/qwen4.yaml           (Qwen4-35B-A3B MoE — 40 GB+ for training)"
printf 'Preset [1]: '
IFS= read -r preset_choice || true
case "${preset_choice:-1}" in
  1) CONFIG_PATH="configs/rsi.yaml" ;;
  2) CONFIG_PATH="configs/rsi-4090.yaml" ;;
  3) CONFIG_PATH="configs/rsi-10x.yaml" ;;
  4) CONFIG_PATH="configs/unguarded-qwen.yaml" ;;
  5) CONFIG_PATH="configs/qwen3.8-27b.yaml" ;;
  6) CONFIG_PATH="configs/qwen4.yaml" ;;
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

# Load existing values (blank = inherit YAML preset).
HF_TOKEN="$(read_existing HF_TOKEN "")"
RSI_HUB_PUSH="$(read_existing RSI_HUB_PUSH "")"
RSI_HUB_PRIVATE="$(read_existing RSI_HUB_PRIVATE "")"
RSI_HUB_DATASET_REPO="$(read_existing RSI_HUB_DATASET_REPO "")"
RSI_HUB_MODEL_REPO="$(read_existing RSI_HUB_MODEL_REPO "")"

RSI_WORKDIR="$(read_existing RSI_WORKDIR "")"
RSI_RUN_NAME="$(read_existing RSI_RUN_NAME "")"
RSI_BASE_MODEL="$(read_existing RSI_BASE_MODEL "")"
RSI_DATA_SEED="$(read_existing RSI_DATA_SEED "")"
RSI_DATA_EVAL="$(read_existing RSI_DATA_EVAL "")"

SERPAPI_API_KEY="$(read_existing SERPAPI_API_KEY "")"
TAVILY_API_KEY="$(read_existing TAVILY_API_KEY "")"
BRAVE_API_KEY="$(read_existing BRAVE_API_KEY "")"
EXA_API_KEY="$(read_existing EXA_API_KEY "")"
SERPER_API_KEY="$(read_existing SERPER_API_KEY "")"
SEARXNG_URL="$(read_existing SEARXNG_URL "")"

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
  RSI_HUB_PUSH=""
fi
echo

# 3. Optional web search API (auto-detected; skipped when none are set)
if prompt_yes_no "Configure an optional web search API key for 'rsi gather' (SerpAPI / Tavily / Brave / Exa / Serper / SearXNG)?" "n"; then
  SERPAPI_API_KEY="$(prompt_secret "SERPAPI_API_KEY (SerpAPI)" "$SERPAPI_API_KEY")"
  TAVILY_API_KEY="$(prompt_secret "TAVILY_API_KEY (Tavily)" "$TAVILY_API_KEY")"
  BRAVE_API_KEY="$(prompt_secret "BRAVE_API_KEY (Brave Search)" "$BRAVE_API_KEY")"
  EXA_API_KEY="$(prompt_secret "EXA_API_KEY (Exa)" "$EXA_API_KEY")"
  SERPER_API_KEY="$(prompt_secret "SERPER_API_KEY (Serper)" "$SERPER_API_KEY")"
  SEARXNG_URL="$(prompt_val "SEARXNG_URL (self-hosted SearXNG URL)" "$SEARXNG_URL")"
  echo
fi

# 4. Optional local overrides
if prompt_yes_no "Override run paths, base model, or datasets locally?" "n"; then
  RSI_WORKDIR="$(prompt_val "Output directory (RSI_WORKDIR)" "$RSI_WORKDIR" "preset default: runs")"
  RSI_RUN_NAME="$(prompt_val "Run name (RSI_RUN_NAME)" "$RSI_RUN_NAME" "preset default")"
  RSI_BASE_MODEL="$(prompt_val "Base model (RSI_BASE_MODEL)" "$RSI_BASE_MODEL" "preset default")"
  RSI_DATA_SEED="$(prompt_val "Seed dataset path or HF id (RSI_DATA_SEED)" "$RSI_DATA_SEED" "data/seed.jsonl")"
  RSI_DATA_EVAL="$(prompt_val "Eval dataset path or HF id (RSI_DATA_EVAL)" "$RSI_DATA_EVAL" "data/eval.jsonl")"
  echo
fi

# Preserve any extra custom variables already in .env.
MANAGED_RE='^(HF_TOKEN|RSI_HUB_(PUSH|PRIVATE|DATASET_REPO|MODEL_REPO)|SERPAPI_API_KEY|TAVILY_API_KEY|BRAVE_API_KEY|EXA_API_KEY|SERPER_API_KEY|SEARXNG_URL|RSI_(WORKDIR|RUN_NAME|BASE_MODEL)|RSI_DATA_(SEED|EVAL))='
EXTRA_LINES=""
if [ -f "$ENV_FILE" ]; then
  EXTRA_LINES="$(grep -E '^[[:space:]]*(export[[:space:]]+)?[A-Za-z_][A-Za-z0-9_]*=' "$ENV_FILE" | sed -e 's/^[[:space:]]*//' -e 's/^export[[:space:]]+//' | grep -Ev "$MANAGED_RE" || true)"
fi

mkdir -p "$(dirname "$ENV_FILE")"
TMP_ENV="$(mktemp "${ENV_FILE}.tmp.XXXXXX")"
cat > "$TMP_ENV" <<EOF
# Local runtime config (gitignored). Shell env vars override .env; .env overrides YAML presets.
# All model/training/judge/DPO/gather settings live in configs/*.yaml.
# Leave any optional variable blank to keep your YAML preset value.

# --- Hugging Face auth & Hub publishing ---
HF_TOKEN=$(format_env_val "$HF_TOKEN")
RSI_HUB_PUSH=$(format_env_val "$RSI_HUB_PUSH")
RSI_HUB_PRIVATE=$(format_env_val "$RSI_HUB_PRIVATE")
RSI_HUB_DATASET_REPO=$(format_env_val "$RSI_HUB_DATASET_REPO")
RSI_HUB_MODEL_REPO=$(format_env_val "$RSI_HUB_MODEL_REPO")

# --- Optional web search API (set any one to enable web search; if none set, web search is skipped) ---
SERPAPI_API_KEY=$(format_env_val "$SERPAPI_API_KEY")
TAVILY_API_KEY=$(format_env_val "$TAVILY_API_KEY")
BRAVE_API_KEY=$(format_env_val "$BRAVE_API_KEY")
EXA_API_KEY=$(format_env_val "$EXA_API_KEY")
SERPER_API_KEY=$(format_env_val "$SERPER_API_KEY")
SEARXNG_URL=$(format_env_val "$SEARXNG_URL")

# --- Optional local overrides (blank = use YAML preset) ---
RSI_WORKDIR=$(format_env_val "$RSI_WORKDIR")
RSI_RUN_NAME=$(format_env_val "$RSI_RUN_NAME")
RSI_BASE_MODEL=$(format_env_val "$RSI_BASE_MODEL")
RSI_DATA_SEED=$(format_env_val "$RSI_DATA_SEED")
RSI_DATA_EVAL=$(format_env_val "$RSI_DATA_EVAL")
EOF
if [ -n "$EXTRA_LINES" ]; then
  printf '\n# --- Custom variables (preserved) ---\n%s\n' "$EXTRA_LINES" >> "$TMP_ENV"
fi
chmod 600 "$TMP_ENV"
mv "$TMP_ENV" "$ENV_FILE"
echo "Wrote $ENV_FILE (permissions 600)."

if [ "$ENV_ONLY" -eq 1 ]; then
  echo "Next: python -m rsi --env-file $ENV_FILE check --config $CONFIG_PATH"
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
  echo "  python -m rsi --env-file $ENV_FILE check --config $CONFIG_PATH"
  exit 1
fi

echo
echo "Running config and dataset check..."
"$PYTHON_BIN" -m rsi --env-file "$ENV_FILE" check --config "$CONFIG_PATH"

echo
echo "What would you like to run now?"
echo "  1) 1 iteration end-to-end  (python -m rsi iterate --config $CONFIG_PATH --iterations 1)"
echo "  2) Full loop               (python -m rsi iterate --config $CONFIG_PATH)"
echo "  3) Baseline eval only      (python -m rsi iterate --config $CONFIG_PATH --setup-only)"
echo "  4) Exit (keep .env ready)"
printf 'Choice [4]: '
IFS= read -r run_choice || true
case "${run_choice:-4}" in
  1) exec "$PYTHON_BIN" -m rsi --env-file "$ENV_FILE" iterate --config "$CONFIG_PATH" --iterations 1 ;;
  2) exec "$PYTHON_BIN" -m rsi --env-file "$ENV_FILE" iterate --config "$CONFIG_PATH" ;;
  3) exec "$PYTHON_BIN" -m rsi --env-file "$ENV_FILE" iterate --config "$CONFIG_PATH" --setup-only ;;
  *)
    echo
    echo "Ready. Run anytime with:"
    echo "  $PYTHON_BIN -m rsi --env-file $ENV_FILE iterate --config $CONFIG_PATH --iterations 1"
    ;;
esac
