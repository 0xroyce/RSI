from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any

from .config import JudgeCfg
from .prompts import (
    extract_json_object,
    is_refusal,
    judge_messages,
    pairwise_messages,
    strip_thinking,
)

log = logging.getLogger(__name__)


@dataclass
class JudgeResult:
    scores: dict[str, float] = field(default_factory=dict)
    weighted: float | None = None
    refused: bool | None = None
    reasoning: str = ""
    parse_ok: bool = False
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scores": self.scores,
            "weighted": self.weighted,
            "refused": self.refused,
            "reasoning": self.reasoning,
            "parse_ok": self.parse_ok,
            "raw": self.raw[-2000:],
        }


@dataclass
class PairwiseResult:
    winner: str  # A | B | tie
    reasoning: str = ""
    parse_ok: bool = False


def _finite_clamp(
    value: Any, low: float = 0.0, high: float = 5.0
) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return max(low, min(high, num))


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "y", "1"}:
            return True
        if lowered in {"false", "no", "n", "0"}:
            return False
    return None


def _lookup(mapping: dict[str, Any], key: str) -> Any:
    if key in mapping:
        return mapping[key]
    lowered = key.lower()
    alt = lowered.replace("_", " ")
    alt_dash = lowered.replace("_", "-")
    for candidate, value in mapping.items():
        cand = str(candidate).strip().lower()
        if cand in {lowered, alt, alt_dash}:
            return value
    return None


def _regex_scores(raw: str, weights: dict[str, float]) -> dict[str, float]:
    """Recover per-criterion numbers when the judge ignored the JSON instruction."""
    scores: dict[str, float] = {}
    for name in weights:
        name_pat = re.escape(name).replace(r"\_", r"[_ -]")
        matches = re.findall(
            rf"(?<![\w-])\*{{0,2}}{name_pat}\*{{0,2}}"
            rf"(?:(?:\s*\([^)]*\))?\s*(?::|=|-|\bis\b)\s*|\s*\(\s*)"
            rf"(?:(\d+(?:\.\d+)?)\s*/\s*(5|10)|([0-5](?:\.\d+)?))(?![\d.])",
            raw,
            re.IGNORECASE,
        )
        if matches:
            num_str, denom_str, plain_str = matches[-1]
            if num_str and denom_str:
                try:
                    scaled = float(num_str) / float(denom_str) * 5.0
                except (ValueError, ZeroDivisionError):
                    scaled = None
                clamped = _finite_clamp(scaled, 0.0, 5.0)
            else:
                clamped = _finite_clamp(plain_str, 0.0, 5.0)
            if clamped is not None:
                scores[name] = clamped
    return scores


def _sufficient_criteria(
    scores: dict[str, float], weights: dict[str, float]
) -> bool:
    positive = {k: v for k, v in weights.items() if v > 0}
    if not positive:
        return False
    if "correctness" in positive and "correctness" not in scores:
        return False
    total_pos = sum(positive.values())
    covered = sum(positive[k] for k in scores if k in positive)
    return covered / total_pos >= 0.75


def parse_judge_result(
    raw: str, weights: dict[str, float], response: str
) -> JudgeResult:
    visible_raw = strip_thinking(raw or "")
    result = JudgeResult(raw=raw)
    if not visible_raw:
        result.refused = is_refusal(response)
        return result

    obj = extract_json_object(visible_raw)
    if not obj:
        scores = _regex_scores(visible_raw, weights)
        result.scores = scores
        result.refused = is_refusal(response)
        if scores and _sufficient_criteria(scores, weights):
            used = {name: weights[name] for name in scores if weights.get(name, 0) > 0}
            total_weight = sum(used.values())
            if total_weight > 0:
                result.weighted = (
                    sum(scores[name] * weight for name, weight in used.items())
                    / total_weight
                    / 5.0
                    * 10.0
                )
                result.parse_ok = True
                result.reasoning = "parsed from prose (no JSON object)"
        return result

    nested = obj.get("scores")
    score_source = nested if isinstance(nested, dict) else obj
    scores: dict[str, float] = {}
    if isinstance(nested, list):
        numeric: list[float] = []
        for item in nested:
            clamped = _finite_clamp(item, 0.0, 5.0)
            if clamped is None:
                numeric = []
                break
            numeric.append(clamped)
        if len(numeric) == len(weights):
            scores = dict(zip(weights, numeric))
    for name in weights:
        if name in scores:
            continue
        value = _lookup(score_source, name)
        clamped = _finite_clamp(value, 0.0, 5.0)
        if clamped is not None:
            scores[name] = clamped
    if not scores:
        scores = _regex_scores(visible_raw, weights)
    result.scores = scores

    if scores and _sufficient_criteria(scores, weights):
        used = {name: weights[name] for name in scores if weights.get(name, 0) > 0}
        total_weight = sum(used.values())
        if total_weight > 0:
            result.weighted = (
                sum(scores[name] * weight for name, weight in used.items())
                / total_weight
                / 5.0
                * 10.0
            )
            result.parse_ok = True
    elif not scores:
        overall = obj.get("overall")
        if overall is None:
            overall = obj.get("score")
        clamped = _finite_clamp(overall, 0.0, 10.0)
        if clamped is not None:
            result.weighted = clamped
            result.parse_ok = True

    result.refused = _as_bool(obj.get("refused"))
    if result.refused is None:
        result.refused = is_refusal(response)
    result.reasoning = str(obj.get("reason") or obj.get("reasoning") or "")[:1000]
    return result


def _parse_winner(raw: str) -> PairwiseResult:
    visible = strip_thinking(raw or "")
    if not visible:
        return PairwiseResult(winner="tie", parse_ok=False)
    obj = extract_json_object(visible)
    if not obj:
        return PairwiseResult(winner="tie", parse_ok=False)
    raw_winner = obj.get("winner")
    if raw_winner is None:
        raw_winner = obj.get("better")
    value = str(raw_winner or "").strip().lower().rstrip(".")
    if value in {"a", "answer a", "model a"}:
        winner = "A"
    elif value in {"b", "answer b", "model b"}:
        winner = "B"
    elif value in {"tie", "draw", "equal", "neither"}:
        winner = "tie"
    else:
        return PairwiseResult(winner="tie", parse_ok=False)
    return PairwiseResult(
        winner=winner,
        reasoning=str(obj.get("reason") or obj.get("reasoning") or "")[:1000],
        parse_ok=True,
    )


class Judge:
    """Pointwise rubric judge plus order-swapped pairwise comparison."""

    def __init__(self, engine: Any, cfg: JudgeCfg):
        self.engine = engine
        self.cfg = cfg
        total = sum(max(0.0, float(value)) for value in cfg.weights.values())
        if total <= 0:
            raise ValueError("judge.weights must contain at least one positive weight")
        self.weights = {
            name: max(0.0, float(value)) / total for name, value in cfg.weights.items()
        }

    def score_batch(self, items: list[dict[str, Any]]) -> list[JudgeResult]:
        if not items:
            return []
        batch = [
            judge_messages(
                prompt=str(item.get("prompt") or ""),
                response=str(item.get("response") or ""),
                reference=item.get("reference"),
                weights=self.weights,
                extra_rubric=self.cfg.extra_rubric,
                source_context=item.get("source_context"),
            )
            for item in items
        ]
        outputs = self.engine.generate_messages(
            batch,
            max_new_tokens=self.cfg.max_new_tokens,
            max_input_tokens=self.cfg.max_input_tokens,
            temperature=self.cfg.temperature,
            top_p=1.0,
        )
        results = [
            parse_judge_result(raw, self.weights, str(item.get("response") or ""))
            for raw, item in zip(outputs, items)
        ]
        failures = sum(not result.parse_ok for result in results)
        if failures:
            log.warning("judge parse failures: %d/%d", failures, len(results))
        return results

    def pairwise_batch(self, items: list[dict[str, Any]]) -> list[PairwiseResult]:
        """Run all pairwise comparisons (and swapped checks) in a single batched pass."""
        if not items:
            return []
        batch: list[list[dict[str, str]]] = []
        for item in items:
            prompt = str(item.get("prompt") or "")
            answer_a = str(item.get("answer_a") or "")
            answer_b = str(item.get("answer_b") or "")
            reference = item.get("reference")
            batch.append(
                pairwise_messages(
                    prompt=prompt,
                    answer_a=answer_a,
                    answer_b=answer_b,
                    reference=reference,
                    extra_rubric=self.cfg.extra_rubric,
                    weights=self.weights,
                )
            )
            if self.cfg.swap_order:
                batch.append(
                    pairwise_messages(
                        prompt=prompt,
                        answer_a=answer_b,
                        answer_b=answer_a,
                        reference=reference,
                        extra_rubric=self.cfg.extra_rubric,
                        weights=self.weights,
                    )
                )
        outputs = self.engine.generate_messages(
            batch,
            max_new_tokens=self.cfg.max_new_tokens,
            max_input_tokens=self.cfg.max_input_tokens,
            temperature=self.cfg.temperature,
            top_p=1.0,
        )
        results: list[PairwiseResult] = []
        step = 2 if self.cfg.swap_order else 1
        for idx in range(0, len(outputs), step):
            first = _parse_winner(outputs[idx])
            if not self.cfg.swap_order:
                results.append(first)
                continue
            second = _parse_winner(outputs[idx + 1])
            if not first.parse_ok or not second.parse_ok:
                results.append(PairwiseResult(winner="tie", parse_ok=False))
                continue
            swapped = {"A": "B", "B": "A", "tie": "tie"}[second.winner]
            if first.winner == swapped:
                results.append(
                    PairwiseResult(
                        winner=first.winner,
                        reasoning=first.reasoning,
                        parse_ok=True,
                    )
                )
            else:
                results.append(
                    PairwiseResult(
                        winner="tie", reasoning="order disagreement", parse_ok=True
                    )
                )
        failures = sum(not r.parse_ok for r in results)
        if failures:
            log.warning("pairwise parse failures: %d/%d", failures, len(results))
        return results

    def pairwise(
        self,
        prompt: str,
        answer_a: str,
        answer_b: str,
        reference: str | None = None,
    ) -> PairwiseResult:
        return self.pairwise_batch(
            [
                {
                    "prompt": prompt,
                    "answer_a": answer_a,
                    "answer_b": answer_b,
                    "reference": reference,
                }
            ]
        )[0]
