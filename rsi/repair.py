from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from .checks import grade_task
from .config import RSIConfig
from .prompts import (
    has_unclosed_thinking,
    is_hedged,
    is_refusal,
    repair_feedback_prompt,
    strip_thinking,
)

log = logging.getLogger(__name__)


def repair_failed_candidates(
    engine: Any,
    candidates: list[dict[str, Any]],
    cfg: RSIConfig,
    *,
    iteration: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Iteratively repair failing checked candidates using execution feedback.

    Returns:
      - repaired_candidates: distilled single-shot rows (clean original prompt -> passing fix)
      - surgical_pairs: minimal-edit DPO pairs (chosen=passing fix, rejected=initial failure)
      - stats: summary telemetry for metrics.json
    """
    if not cfg.repair.enabled or not candidates:
        return [], [], {"attempted": 0, "fixed": 0, "surgical_pairs": 0}

    # Pre-grade every candidate with deterministic checks.
    by_task: dict[str, list[tuple[dict[str, Any], Any]]] = defaultdict(list)
    for row in candidates:
        if not row.get("checks"):
            continue
        check = grade_task({"checks": row.get("checks")}, str(row.get("response") or ""))
        tid = str(row.get("task_id") or row.get("prompt_id") or row.get("prompt"))
        by_task[tid].append((row, check))

    # Select failing candidates to repair.
    active: list[dict[str, Any]] = []
    cap_per_task = max(1, int(cfg.repair.max_candidates_per_task))
    for _tid, entries in by_task.items():
        if cfg.repair.only_when_task_failed and any(c.passed is True for _, c in entries):
            continue
        failing = [(row, chk) for row, chk in entries if chk.passed is False]
        for row, chk in failing[:cap_per_task]:
            initial_resp = str(row.get("response") or "").strip()
            if not initial_resp:
                continue
            check_type = str((row.get("checks") or {}).get("type") or "")
            active.append(
                {
                    "row": row,
                    "initial_response": initial_resp,
                    "check_type": check_type,
                    "last_detail": chk.detail,
                    "messages": [
                        {"role": "user", "content": str(row.get("prompt") or "")},
                        {"role": "assistant", "content": initial_resp},
                        {
                            "role": "user",
                            "content": repair_feedback_prompt(check_type, chk.detail),
                        },
                    ],
                }
            )

    attempted = len(active)
    if not active:
        return [], [], {"attempted": 0, "fixed": 0, "surgical_pairs": 0}

    repaired_candidates: list[dict[str, Any]] = []
    surgical_pairs: list[dict[str, Any]] = []
    max_rounds = max(1, int(cfg.repair.max_rounds))

    for round_idx in range(1, max_rounds + 1):
        if not active:
            break
        batch = [state["messages"] for state in active]
        responses = engine.generate_messages(
            batch,
            max_new_tokens=cfg.generate.max_new_tokens,
            temperature=cfg.repair.temperature,
            top_p=cfg.generate.top_p,
        )
        still_failing: list[dict[str, Any]] = []
        for state, reply in zip(active, responses):
            row = state["row"]
            reply = (reply or "").strip()
            check = grade_task({"checks": row.get("checks")}, reply)
            if check.passed is True:
                visible = strip_thinking(reply)
                refused = is_refusal(reply)
                if not visible or has_unclosed_thinking(reply) or refused:
                    still_failing.append(state)
                    continue
                base_meta = dict(row.get("meta") or {})
                base_meta["repaired_from"] = row.get("candidate_id")
                base_meta["repair_rounds"] = round_idx
                repaired_row: dict[str, Any] = {
                    "candidate_id": f"{row.get('candidate_id')}-rep{round_idx}",
                    "prompt_id": row.get("prompt_id") or row.get("task_id"),
                    "task_id": row.get("task_id") or row.get("prompt_id"),
                    "prompt": row.get("prompt"),
                    "reference": row.get("reference"),
                    "checks": row.get("checks"),
                    "bucket": row.get("bucket", "unspecified"),
                    "source": row.get("source", "seed"),
                    "meta": base_meta,
                    "response": reply,
                    "sample_idx": int(row.get("sample_idx", 0)) + 100 * round_idx,
                    "iteration": iteration,
                    "model": row.get("model"),
                    "refusal": False,
                    "hedge": is_hedged(reply),
                }
                repaired_candidates.append(repaired_row)

                if cfg.repair.surgical_dpo and reply != state["initial_response"]:
                    surgical_pairs.append(
                        {
                            "task_id": repaired_row["task_id"],
                            "prompt": str(row.get("prompt") or ""),
                            "chosen": reply,
                            "rejected": state["initial_response"],
                            "chosen_score": 10.0,
                            "rejected_score": 0.0,
                            "score_gap": 10.0,
                            "grounded_chosen": True,
                            "grounded_rejected": False,
                            "source": "repair-surgical",
                            "repair_rounds": round_idx,
                            "iteration": iteration,
                            "system_prompt": cfg.chat.system_prompt,
                        }
                    )
            else:
                if round_idx < max_rounds and reply:
                    state["last_detail"] = check.detail
                    state["messages"] = [
                        *state["messages"],
                        {"role": "assistant", "content": reply},
                        {
                            "role": "user",
                            "content": repair_feedback_prompt(
                                state["check_type"], check.detail
                            ),
                        },
                    ]
                    still_failing.append(state)
        active = still_failing

    stats = {
        "attempted": attempted,
        "fixed": len(repaired_candidates),
        "fix_rate": round(len(repaired_candidates) / attempted, 4) if attempted else 0.0,
        "surgical_pairs": len(surgical_pairs),
    }
    log.info(
        "execution-feedback repair: fixed %d/%d failing candidates (%.1f%%), emitted %d surgical DPO pairs",
        stats["fixed"],
        stats["attempted"],
        stats["fix_rate"] * 100.0,
        stats["surgical_pairs"],
    )
    return repaired_candidates, surgical_pairs, stats
