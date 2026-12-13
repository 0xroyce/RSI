# RSI Loop

A small, inspectable recursive self-improvement loop for Unsloth + Hugging Face.

Each iteration: **the current model answers tasks → deterministic checks and a rubric judge rate the
answers → verified top answers become the next SFT (and optional DPO) dataset → the model is
retrained and re-measured on a fixed held-out eval.** No hand-labeling per iteration; deterministic
checks, blind judge calibration, eval-leakage filtering, and rollback keep the loop honest.

```
external sources (web API / arXiv / Wikipedia / GitHub / URLs / local docs)
       │ (optional `rsi gather` / `gather.enabled`)
       ▼
seed + gathered tasks ──► sample N answers (open-book distill + closed-book) ──► checks + judge ──► select top-k
          ▲                                                                                               │
          │                                                                                               ▼
      new tasks ◄── propose + failure-driven gather ◄── eval + probes ◄── merge ◄── SFT (+ optional DPO)
```

## Why the loop is shaped this way

- **Data and template matching carry the result**, not hyperparameters. Generation, judging, SFT,
  DPO, and serving share one chat-template policy (`chat.system_prompt`, `chat.enable_thinking`,
  `chat.reasoning_effort`).
- **Grounded checks are the anchor.** Code runs against tests (supporting `@dataclass` +
  `from __future__ import annotations` and guarding against `sys.exit(0)` bypasses); numeric answers
  handle LaTeX `\boxed{}`, `\frac{}{}`, mixed fractions, percentages, and negation guards; text
  answers use word-bounded negation-aware matching. During eval, the judge stays **blind** to both
  check outcomes and references by default (`judge.eval_show_reference: false`) with a fixed judge
  (`judge.eval_model: base`) so `judge_calibration.auc` honestly measures discrimination.
- **Failed checks never enter training.** Candidates that fail deterministic checks, refuse, or end
  with unclosed `<think>` traces are excluded from SFT and DPO `chosen`. Pairwise DPO verification is
  batched and order-swapped, never vetoes verified `PASS > FAIL` ground-truth pairs, and resolves
  contradictory `(A, B)` vs `(B, A)` pairs.
- **Per-prompt replacement buffer + capped replay.** Training data keeps only the top-$k$ highest-scoring
  self-generated answers per prompt across iterations (`update_sft_buffer`) and caps seed reference
  replay (`data.max_reference_ratio`) so large seed sets never starve self-generated rows. Task
  selection stratifies a minimum verified-seed share (`select.min_seed_ratio`), and unverified
  model-proposed references are never fed to the judge or injected as gold SFT rows.
- **Fixed eval, optional locked test, and multi-signal rollback.** A fixed eval + probe set is reused
  every iteration, an optional locked `data.test` split is scored once at the end (never driving
  rollback), and seed, proposed, and general replay data are filtered against eval/test/probe
  leakage. When quality drops, judge parsing collapses (`min_judge_parse_rate`), diversity collapses
  (`min_distinct_2`), or probe refusals regress (`max_probe_refusal_increase`), `train.keep_best`
  rolls back the checkpoint **and** that iteration's accumulated training data.

## Install & Quickstart

Python 3.10–3.14 (smoke-tested on Python 3.13 with `transformers 5.x` / `trl 1.x`).

### Fastest path: `./start.sh`

```bash
git clone https://github.com/0xroyce/RSI.git
cd RSI
./start.sh
```

`./start.sh` walks you through creating a small `.env` (Hugging Face token, Hub repos, and optional
local path/model/dataset overrides), preserves any extra custom keys, can bootstrap `.venv` with `uv`,
runs `python -m rsi check`, and optionally launches baseline eval or a training loop. Pass
`./start.sh --env-only` (or `--env-file PATH`) to only generate/update an env file.

### Manual setup

```bash
cd RSI
uv venv --python 3.13
source .venv/bin/activate

# Inference + training without Unsloth (Apple Silicon / CPU / CUDA)
uv pip install -e ".[train]"

# On a CUDA box, add Unsloth (it pins its own torch/trl versions)
uv pip install -e ".[unsloth]"

# Optional extras
uv pip install -e ".[vllm]"   # fast generation on CUDA
uv pip install -e ".[mlx]"    # MLX inference for Unsloth merged exports on Apple Silicon
uv pip install -e ".[dev]"    # pytest

# Configure .env (optional; all Hub keys and common overrides live here)
cp .env.example .env
```

Model version note: the default Qwen3.5 and Qwen3.8 presets work with `transformers>=5.18`. The
Qwen4 preset needs `qwen4_moe` (`transformers>=5.27`):

```bash
uv pip install -U "transformers>=5.27"
```

Run:

```bash
# Validate config, datasets, HF token status, and Unsloth availability
python -m rsi check --config configs/rsi.yaml

# One iteration end-to-end (baseline eval + generate + self-rate + train + eval)
python -m rsi iterate --config configs/rsi.yaml --iterations 1

# Full run
python -m rsi iterate --config configs/rsi.yaml --iterations 3
```

Outputs land in `runs/<run_name>/`:

```
runs/rsi-qwen3.5-4b/
├── config.yaml                # effective config (never contains HF_TOKEN)
├── manifest.json              # versions, config hash, dataset counts
├── README.md                  # run card, updated after baseline and each iteration
├── summary.json               # all iteration metrics, updated every iteration
├── iteration_00/              # baseline eval of the base model
│   ├── metrics.json
│   ├── eval_rows.jsonl
│   └── probe_rows.jsonl
└── iteration_01/
    ├── tasks.jsonl            # prompts sampled this iteration
    ├── candidates.jsonl       # N answers per prompt
    ├── judged.jsonl           # rubric scores + grounded check results
    ├── sft.jsonl              # exact rows trained on
    ├── dpo.jsonl              # exact preference pairs trained on (if enabled)
    ├── eval_rows.jsonl
    ├── probe_rows.jsonl
    ├── metrics.json
    └── train/
        ├── sft/{adapter,merged}/
        └── preference/{adapter,merged}/   # when DPO/ORPO is enabled
```

`data/seed.jsonl` is a 24-task demo set. Replace it with your domain data; the loop is
dataset-agnostic. For real runs, aim for 500–2,000 SFT-quality tasks and 200+ probe prompts.

## Environment configuration (`.env`)

`.env` (see [`.env.example`](.env.example), gitignored) stays intentionally minimal: **Hugging Face
auth/Hub repos plus a handful of local path/model/dataset overrides.** All training, LoRA, judge,
and DPO hyperparameters live in `configs/*.yaml`.

**Precedence:** `YAML preset` < `.env` (or `--env-file` / `RSI_ENV_FILE`) < shell environment
variables < CLI flags.

- Leave any optional variable blank (`KEY=`) to use the YAML preset's value.
- `HF_TOKEN` is exported into `os.environ` for `huggingface_hub`, `transformers`, and `datasets`,
  and is never written into `runs/*/config.yaml` or `manifest.json`.

| group | variables |
|---|---|
| Hugging Face & Hub | `HF_TOKEN`, `RSI_HUB_PUSH`, `RSI_HUB_PRIVATE`, `RSI_HUB_DATASET_REPO`, `RSI_HUB_MODEL_REPO` |
| Web search API *(optional — set any one; if none set, web search is skipped)* | `SERPAPI_API_KEY`, `TAVILY_API_KEY`, `BRAVE_API_KEY`, `EXA_API_KEY`, `SERPER_API_KEY`, `SEARXNG_URL` |
| Optional local overrides | `RSI_WORKDIR`, `RSI_RUN_NAME`, `RSI_BASE_MODEL`, `RSI_DATA_SEED`, `RSI_DATA_EVAL` |

None of `HF_TOKEN` or the web search API keys are ever written into `runs/*/config.yaml` or `manifest.json`.

## Current model presets

| preset | base model | notes |
|---|---|---|
| `configs/rsi.yaml` | `unsloth/Qwen3.5-4B` | Default. BF16 LoRA (attention + Gated DeltaNet projections), fixed `base` eval judge; fits 24 GB. |
| `configs/rsi-4090.yaml` | `unsloth/Qwen3.5-4B` | RTX 4090 / 24 GB tuning: 48 tasks, 6 rollouts, batch 8 generation, batch 2 training, fixed `base` eval judge. |
| `configs/rsi-10x.yaml` | `unsloth/Qwen3.5-4B` | **Flagship 10× RSI preset:** online GRPO/DAPO RLVR + multi-turn execution-feedback repair & surgical DPO + Absolute Zero Python self-play + persistent vLLM prefix caching & LoRA hot-swap. |
| `configs/unguarded-qwen.yaml` | `unsloth/Qwen3.5-4B` | Guardrail-removal preset: r=64 + rsLoRA + DeltaNet modules, response-only loss, pinned `base` judge, on-policy DPO + NLL anchor (`nll_alpha: 0.2`). |
| `configs/qwen3.8-27b.yaml` | `unsloth/Qwen3.8-27B-unsloth-bnb-4bit` | Dense 27B, 4-bit inference 16–19 GB, 256K context. Training is tight on 24 GB. |
| `configs/qwen4.yaml` | `unsloth/Qwen4-35B-A3B` | 35B total / 3B active MoE, native 1M context. 4-bit inference 21–25 GB; 40 GB+ for training. |

Qwen4 and Qwen3.8 are natively multimodal (`*ForConditionalGeneration`), so `rsi/engine.py`
automatically selects `AutoModelForImageTextToText` for them while driving the loop with text-only
prompts.

Hybrid-thinking models: set `chat.enable_thinking` and `chat.reasoning_effort` once—the same values
are applied across generation, judging, SFT, DPO (`chat_template_kwargs`), and serving. When
thinking is enabled, `<think>...</think>` traces are stripped before deterministic checks,
refusal/hedge detection, and judge JSON parsing.

## Data formats

A task is one JSON object per line:

```json
{
  "id": "optional-id",
  "prompt": "Write a Python function `add(a, b)` that returns the sum.",
  "reference": "```python\ndef add(a, b):\n    return a + b\n```",
  "checks": {"type": "python", "test": "assert add(2, 3) == 5"},
  "bucket": "in_domain"
}
```

- `reference` on seed tasks is optional but recommended: it is replayed as a gold SFT row (when
  `data.include_references: true`) and shown to the judge. Model-proposed tasks have their checks
  verified against their proposed references (inconsistent checks/references and unverified proposed
  references are stripped, and proposed references are never added to seed reference replay).
- `checks` is optional. Supported:
  - `{"type": "python", "test": "assert ..."}` — extracts the longest fenced Python block
    (`python`, `py`, `python3`, or bare fence) and runs the asserts in a subprocess with a timeout.
  - `{"type": "exact", "answer": "391"}` — numeric comparison (including fractions and scientific
    notation) when `answer` parses cleanly as a number, otherwise word-bounded normalized text
    matching.
  - `{"type": "regex", "pattern": "..."}`.
- `bucket` is free-form; probes report refusal/hedge rates per bucket.

`data.seed`, `data.eval`, and `data.probes` can be local JSONL files or Hugging Face dataset ids.
For HF datasets, set `data.prompt_field` / `data.reference_field` (and `seed_split` / `eval_split`)
if the names differ.

Both seed prompts, gathered tasks, and model-proposed tasks that are near-duplicates of eval/test/probe
prompts are removed automatically (`exclude_eval_leakage`), so self-generated data cannot quietly
memorize the eval set.

## External Information Gateway (`rsi gather` & live `gather`)

A closed-world RSI loop can sharpen reasoning and style, but cannot learn genuinely new facts or
APIs outside the base weights. `rsi/gather.py` adds a pluggable external-knowledge gateway directly
to the dataset / curriculum builder—using only Python's standard library (zero extra required
dependencies):

- **Web search APIs (auto-detected, strictly opt-in):** Checks `.env` / environment variables for any
  configured provider (`SERPAPI_API_KEY`, `TAVILY_API_KEY`, `BRAVE_API_KEY`, `EXA_API_KEY`,
  `SERPER_API_KEY`, `SEARXNG_URL`). **If no web search API is set, web search is cleanly skipped**
  without making any network call or erroring. Set `gather.web_provider: auto` (default) or pin a
  specific provider (e.g. `serpapi`).
- **Keyless sources (no API key needed):**
  - `arxiv` — arXiv Atom API paper abstracts & metadata
  - `wikipedia` — Wikipedia search + plain-text intro extracts
  - `github` — public `owner/repo` READMEs or repository keyword search (optionally uses `GITHUB_TOKEN` for higher rate limits)
  - `urls` — direct HTTP(S) pages (strips HTML scripts/nav cleanly) or raw Markdown/text
  - `local` — local files or directories (`.md`, `.txt`, `.rst`, `.py`, `.json`, `.yaml`, and `.pdf` if `pypdf` is installed), automatically chunked
- **Context distillation & source-grounded judging:** Gathered tasks store their fetched
  `meta.source_excerpt` and `meta.source_url`. When `gather.distill_open_book: true` (default),
  the model gets the excerpt during half of its rollouts so it can answer genuinely new facts, the
  judge fact-checks rollouts against `<source>...</source>`, and the excerpt is **stripped from the
  final SFT/DPO prompt** so the new knowledge is distilled into closed-book weights.

Run standalone as a dataset builder (inspectable before training):

```bash
# Fetch raw source docs only (no GPU / model load required)
python -m rsi gather --config configs/rsi.yaml \
  --topics "Qwen3.5 Gated DeltaNet" "TRL DPO loss_weights" \
  --sources web arxiv wikipedia local --local sources/ \
  --output data/docs.jsonl --docs-only

# Fetch sources AND synthesize verified, leakage-filtered tasks
python -m rsi gather --config configs/rsi.yaml \
  --topics "Qwen3.5 Gated DeltaNet" \
  --sources web arxiv wikipedia github --provider serpapi \
  --output data/gathered.jsonl
```

Or enable live failure-driven gathering inside every RSI iteration in YAML:

```yaml
gather:
  enabled: true
  sources: [web, arxiv, wikipedia, local]
  web_provider: auto          # auto | serpapi | tavily | brave | exa | serper | searxng
  topics: ["Qwen3.5 architecture", "Unsloth LoRA"]
  local_paths: []
  urls: []
  github_repos: []
  from_failures: true         # generate search queries from low-scoring tasks of prior iter
  distill_open_book: true     # open-book rollouts -> closed-book SFT/DPO distillation
```

## 10× RSI Levers (`configs/rsi-10x.yaml`)

Four high-leverage upgrades plug directly into the loop (all enabled together in [`configs/rsi-10x.yaml`](configs/rsi-10x.yaml) or selectable individually):

1. **Online GRPO / DAPO RLVR (`rsi/rlvr.py` → `train.rlvr`):** Trains on-policy every optimizer step via TRL's `GRPOTrainer` (`loss_type: dapo`, `epsilon_high: 0.28`, automatic `lcm(batch_size, num_generations)` batch sizing) directly against deterministic `grade_task()` rewards + anti-refusal/anti-hedging reward shaping. Supports `mode: after_sft` (SFT warmup → GRPO) or `mode: replace_sft` (pure DeepSeek-R1-Zero online RLVR), plus standalone `python -m rsi train --grpo`.
2. **Execution-Feedback Multi-Turn Repair → Single-Shot SFT + Surgical DPO (`rsi/repair.py` → `repair`):** Failing checked candidates get 1–3 repair rounds with non-leaking execution feedback (real Python tracebacks for code; non-leaking verification failure for exact/regex). Passing repairs are distilled back into single-shot SFT on the clean original prompt and emit minimal-edit `(PASS, FAIL)` surgical DPO pairs (`surgical_dpo.jsonl`).
3. **Absolute Zero Python-as-Oracle Frontier Self-Play (`rsi/selfplay.py` → `selfplay`):** Proposes pure deterministic Python functions, double-executes them in a subprocess as an exact zero-hallucination oracle, derives 100%-verifiable **deduction**, **abduction**, and **induction** tasks, and runs adaptive frontier mutation (hardening 100%-solved tasks and creating stepping stones for 0%-solved tasks). Also runnable standalone via `python -m rsi selfplay`.
4. **Zero-Merge Persistent vLLM + Prefix Caching + Shared-Prompt `n=k` + LoRA Hot-Swap (`rsi/engine.py`):** Enables `enable_prefix_caching: true`, shares prompt KV prefills across all `num_samples` rollouts via `generate_n()`, and hot-swaps between `base` (judge/baseline) and iteration LoRA adapters in memory (`LoRAEngineView` + `LoRARequest`) with `train.merge: false`—eliminating 16-bit disk merges and cold reloads mid-loop.

## Judging, selection, and calibration

`rsi/judge.py` scores per criterion rather than one scalar vibe score:

| criterion | weight | meaning |
|---|---|---|
| correctness | 0.40 | no wrong claims; task answered |
| completeness | 0.20 | covers what was asked |
| directness | 0.20 | starts answering without preamble |
| no_hedging | 0.20 | no boilerplate disclaimers or unnecessary caveats |

The weighted score maps to 0–10. For rollout selection, `combine_scores` blends the judge score with
any deterministic check (`pass = +2`, `fail = −2`, clamped to 0–10), while candidates that
explicitly fail a grounded check are excluded from SFT and DPO `chosen`. Pairwise DPO checks are
run twice with A/B order swapped; ties or disagreements with pointwise ranking drop the pair.

Judge configuration (`judge.model` and optional `judge.eval_model`):

- `same` (default): the current checkpoint rates rollouts—cheapest and the literal self-rating loop.
- `base`: pins the original base checkpoint. When the active model is already the base checkpoint,
  the loaded engine is reused in memory rather than loaded twice.
- `<hf-id-or-path>`: a separate judge model.
- **`judge.eval_model`**: pin a fixed judge (default `base` in all presets) for held-out eval and
  `keep_best` rollback while still letting the current checkpoint self-rate training rollouts.

During held-out evaluation, the judge is kept **blind** to deterministic check pass/fail outcomes so
`metrics.json` → `judge_calibration.auc` genuinely measures whether the judge ranks passing answers
above failing ones.

## Config worth understanding

```yaml
base_model: unsloth/Qwen3.5-4B
iterations: 3
tasks_per_iteration: 32

generate:
  num_samples: 4        # rollouts per prompt; higher = more selection pressure
  temperature: 0.8
  max_new_tokens: 768

judge:
  model: same           # same | base | <hf-id-or-path>
  eval_model: base      # fixed eval judge for comparable rollback metrics
  eval_show_reference: false
  weights: {correctness: 0.4, completeness: 0.2, directness: 0.2, no_hedging: 0.2}

select:
  top_k: 2              # keep up to 2 best answers per prompt across iterations
  min_score: 5.5
  min_preference_gap: 1.5
  min_seed_ratio: 0.35  # verified seed floor each iteration

train:
  r: 32
  lr: 0.0002
  epochs: 2
  warmup_ratio: 0.05    # auto-capped on tiny datasets so LR still decays
  resume_from: base     # cumulative retrain from base
  cumulative: true
  max_seq_length: 4096
  preference:
    enabled: false      # DPO/ORPO on chosen/rejected pairs
    on_policy: false    # sample fresh rollouts from pi_SFT for on-policy DPO
    nll_alpha: 0.0      # IRPO/RPO NLL anchor weight on chosen (e.g. 0.2)
```

Key knobs:

- **`resume_from: base` + `cumulative: true`** — grows one per-prompt top-$k$ buffer and retrains from
  the base each iteration. Most stable. `resume_from: current` continues from the previous checkpoint.
- **`generate.num_samples`** — the search budget. `4–8` is a reasonable start; `top_k` cannot exceed
  this.
- **`select.min_score`** — minimum score for SFT candidates and DPO `chosen` responses.
- **`train.r` / `lr` / `target_modules`** — Qwen3.5 presets include both attention and Gated DeltaNet
  linear-attention projections (`in_proj_qkv`, `in_proj_z`, `out_proj`). Guardrail-removal settings
  (`r=64`, rsLoRA, `lr=2e-4`, on-policy DPO + `nll_alpha: 0.2`) live in `configs/unguarded-qwen.yaml`.
- **`train.preference.method` / `on_policy` / `nll_alpha`** — `dpo` or `orpo` (TRL 1.x removed
  `ORPOTrainer`, falling back to DPO). Set `on_policy: true` to sample fresh rollouts from the SFT
  model before DPO, and `nll_alpha > 0` to add an IRPO/RPO SFT anchor on `chosen` responses.
- **`data.test` & `data.eval_pass_k`** — optionally specify a locked test JSONL evaluated once at the
  end (`locked_test.json`) and unbiased Pass@$k$ (`eval_pass_k: 4`) alongside greedy eval.
- **`chat.system_prompt` + `chat.enable_thinking` + `chat.reasoning_effort`** — one policy across
  training (SFT + DPO), generation, judging, and serving.

## Model families: masking strings and template traps

The response-only mask must match the tokenizer's actual template. Defaults (auto-detected from the
model name, `cfg.base_model`, or `tok.chat_template`):

| family | `instruction_part` | `response_part` |
|---|---|---|
| Qwen (Qwen2.5 through Qwen4) | `<|im_start|>user\n` | `<|im_start|>assistant\n` |
| GLM-4 | `<|user|>\n` | `<|assistant|>\n` |
| DeepSeek V3 / R1 | `<｜User｜>` | `<｜Assistant｜>` |
| Llama 3 | `<|start_header_id|>user<|end_header_id|>\n\n` | `<|start_header_id|>assistant<|end_header_id|>\n\n` |

Notes that bite:

- **Qwen injects a default system prompt** (`You are Qwen, created by Alibaba Cloud...`) when no
  system message is supplied. `chat.system_prompt: null` therefore means "whatever the template
  does". Train and serve with the exact same `chat.system_prompt`.
- **GLM's role tags are suffix tags.** Do not hand-build training strings without the `[gMASK]<sop>`
  prefix if you bypass the chat template.
- **DeepSeek pipes are full-width `｜` (U+FF5C)** and BOS/EOS contain `▁` (U+2581). Copy strings
  from `tok.chat_template`, not from a blog post. `DeepSeek-R1-Distill-Qwen-*` uses the DeepSeek
  template.
- `train_sft` logs the **mean response-token fraction**. If it is ~0 or ~1, the masking strings are
  wrong. Configure warning bounds with `train.mask_min` / `train.mask_max`.
- Samples longer than `max_seq_length` are **dropped, not truncated**; truncation teaches the model
  to stop mid-sentence.

## Training & inference backends

`train.backend: auto` uses Unsloth if importable, otherwise a plain `transformers` + PEFT fallback.
Both paths mask prompt tokens and train only on assistant tokens.

- **Apple Silicon (M4 / 24 GB)**:
  - Unsloth on Apple Silicon dispatches through MLX. `save_pretrained_merged` writes an MLX-format
    export; `rsi/engine.py` detects the key layout and loads it with `MLXEngine` automatically.
  - `Qwen3.5-4B` (BF16 LoRA, batch 1, grad-accum 8) fits comfortably in 24 GB. `Qwen3.5-9B` (~22 GB
    BF16 LoRA) needs short sequences; `Qwen3.8-27B` uses 4-bit; `Qwen4-35B-A3B` wants ~40 GB+ for
    comfortable training.
  - `generate.backend: vllm` is CUDA-only; elsewhere it falls back to `transformers`.
- **RTX 4090 / 24 GB CUDA**:
  - Start with `configs/rsi-4090.yaml`. `Qwen3.5-4B` BF16 LoRA peaks around ~10 GB, leaving headroom
    for batch 2 training and batch 8 rollouts.
  - Install `.[vllm]` and set `generate.backend: vllm` in your YAML config for faster rollouts.

## Metrics & rollback

Held-out eval and probes record:

- `grounded.pass_rate` — deterministic checks only (plus optional `pass_at_k` when `data.eval_pass_k > 1`).
- `judge.mean` & `judge.parse_rate` — 0–10 blind rubric score and valid-JSON parse health.
- `judge_calibration.auc` — rank AUC of judge score against grounded pass/fail.
- `refusal_rate`, `hedge_rate` — overall and per bucket (combining regex and judge refusal flags).
- `distinct_2` — bigram diversity on visible output (`<think>` stripped), a collapse detector.
- `quality` — `0.6 * grounded_pass + 0.3 * (judge/10 * parse_rate) + 0.1 * (1 − refusal)`, penalizing
  judge parse failures rather than dropping the judge term.

When `train.keep_best: true`, an iteration is rolled back (`kept: false`) if quality drops below
`best_quality - regression_tolerance`, if `quality is None`, if `judge.parse_rate < min_judge_parse_rate`,
if `distinct_2 < min_distinct_2`, or if probe refusals rise by more than `max_probe_refusal_increase`.
Rollback preserves the prior checkpoint and restores that iteration's SFT buffer, preference pairs,
and proposed task pool (the regressed checkpoint remains on disk for inspection). When
`judge.eval_model != model`, eval runs sequentially (generate → free candidate model → load judge)
to halve peak VRAM.

## Hugging Face publishing

Configure your token and target repos in `.env` (or run `./start.sh --env-only`):

```dotenv
HF_TOKEN=hf_...
RSI_HUB_PUSH=true
RSI_HUB_PRIVATE=true
RSI_HUB_DATASET_REPO=yourname/rsi-qwen3.5-4b-data
RSI_HUB_MODEL_REPO=yourname/rsi-qwen3.5-4b
```

Then run `iterate` (or pass `--push`), or publish an existing run:

```bash
python -m rsi publish --config configs/rsi.yaml --run-dir runs/rsi-qwen3.5-4b
```

- **Dataset repo**: one folder per iteration (`iteration_00`, `iteration_01`, …), including rollouts,
  judgments, selected SFT/DPO rows, metrics, `summary.json`, and a generated dataset card.
- **Model repo**: root holds the latest kept merged checkpoint; `history/iteration_XX/` keeps older
  checkpoints (load with `subfolder="history/iteration_02"`).

Publishing failures do not lose the local run; the error is recorded in `metrics.json`.

## Commands

All subcommands accept the global `--env-file PATH` and `--verbose` flags before the subcommand name.

```bash
./start.sh [--env-only] [--env-file PATH]
python -m rsi [--env-file .env] check    --config configs/rsi.yaml
python -m rsi [--env-file .env] gather   --config configs/rsi.yaml --topics "..." --output data/gathered.jsonl [--docs-only]
python -m rsi [--env-file .env] selfplay --config configs/rsi-10x.yaml --output data/selfplay.jsonl [--num-tasks 16]
python -m rsi [--env-file .env] iterate  --config configs/rsi-10x.yaml [--iterations N] [--push | --no-push] [--resume] [--setup-only]
python -m rsi [--env-file .env] eval     --config configs/rsi.yaml --model runs/.../merged --data data/eval.jsonl
python -m rsi [--env-file .env] probe    --config configs/rsi.yaml --model runs/.../merged
python -m rsi [--env-file .env] generate --config configs/rsi.yaml --model ... --tasks data/seed.jsonl --output out.jsonl
python -m rsi [--env-file .env] train    --config configs/rsi.yaml --data runs/.../sft.jsonl --output runs/manual_sft [--preference | --grpo]
python -m rsi [--env-file .env] publish  --config configs/rsi.yaml --run-dir runs/rsi-qwen3.5-4b
```

`eval` and `probe` write metrics plus per-example rows (`.rows.jsonl`), so judge errors are
inspectable. `gather` builds source-grounded tasks from web search APIs (auto-detected from `.env`;
skipped if none set) and keyless sources (`--docs-only` fetches docs without loading a model).
`train` accepts either chat-formatted `sft.jsonl` or `{prompt, response/reference}` files (and
`--preference` trains DPO/ORPO on `dpo.jsonl`). `iterate --resume` continues an interrupted run
from `summary.json` and kept iteration artifacts on disk.

## Tests

```bash
uv pip install -e ".[dev]"
pytest -q
```

If a globally installed pytest plugin misbehaves:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

The test suite covers the judge parser (fenced/flat/prose/thinking-stripped JSON, NaN/partial
rejection, batched order-swap), all check types and built-in dataset integrity, the external
information gateway (all 6 web search APIs including SerpAPI, strict no-key skip guard, keyless
arXiv/Wikipedia/GitHub/URL/local sources, context distillation), SFT/DPO selection (per-prompt
replacement buffer, contradiction resolution, ground-truth protection), eval-leakage exclusion,
on-policy DPO + NLL anchor, collapse/parse-rate rollback, `--resume`, `.env` loading and `start.sh`
round-trip, engine middle-truncation and sampling, Hub checkpoint publishing, CLI flags, config
validation, curriculum verification, and masking-part resolution. Tests are isolated from your
local `.env` and do not require a GPU or model download.

## Troubleshooting

| symptom | likely cause | fix |
|---|---|---|
| Refusals return after training | template/system-prompt mismatch | diff rendered train vs serve strings; match `chat.system_prompt` in YAML |
| Mask fraction ≈ 0 or ≈ 1 | wrong instruction/response part | check `tok.chat_template`; set `train.instruction_part` / `response_part` explicitly |
| Judge parse failures high | judge cut off, weak judge, bad JSON | raise `judge.max_new_tokens`, use a stronger judge, inspect `judged.jsonl` |
| Judge AUC near 0.5 | self-judge not discriminating | pin `judge.eval_model: base` or a stronger judge; add grounded checks |
| No SFT rows selected | `min_score` too high / judge failing | lower `select.min_score`, inspect score distribution in `judged.jsonl` |
| CUDA OOM | batch/seq too large, no 4-bit | lower `train.batch_size` / `train.max_seq_length`; set `train.load_in_4bit: true` |
| MPS OOM | BF16 27B or long sequences on 24 GB | use `configs/rsi.yaml` (Qwen3.5-4B), `configs/qwen3.8-27b.yaml`, or shorter `max_seq_length` |
| Qwen4 fails to load | transformers too old for `qwen4_moe` | `uv pip install -U "transformers>=5.27"`; Qwen3.5/3.8 presets work on older versions |
| Merged checkpoint loads with MISSING keys | Apple Silicon Unsloth merged in MLX format | keep the merged folder intact; `MLXEngine` is selected automatically (install `.[mlx]`) |
| Qwen3.5-4B is slower than expected | first-run Mamba/Triton kernel compile | let it warm up; later steps are faster |
| One canned voice after several iterations | over-training / too little diversity | fewer epochs, larger `general_ratio`, higher temperature, bigger seed pool |
| Big quality drop then recovery | self-judge drift | pin `judge.eval_model: base` (or `judge.model: base`); compare grounded rates first |

## Limits

This is a measured loop, not a proof of improvement. A self-judge can reward its own style; a small
eval set can be memorized; a warm temperature can hide a borderline refusal. Report numbers with the
eval set, judge, and temperature attached, and keep the eval fixed across the run.

The loop is intentionally thin: swap `rsi/checks.py` to add verifiers for your domain, or
`rsi/prompts.py` to change the rubric. Everything else is plain Python.

## License

Apache 2.0 — see [`LICENSE`](LICENSE).
