from __future__ import annotations

import logging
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner": self.winner,
            "reasoning": self.reasoning,
            "parse_ok": self.parse_ok,
        }


def _clamp(value: float, low: float = 0.0, high: float = 5.0) -> float:
    return max(low, min(high, value))


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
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
    for candidate, value in mapping.items():
        if str(candidate).lower() == lowered:
            return value
    return None


def _regex_scores(raw: str, weights: dict[str, float]) -> dict[str, float]:
    """Recover per-criterion numbers when the judge ignored the JSON instruction."""
    scores: dict[str, float] = {}
    for name in weights:
        matches = re.findall(
            rf"(?<![\w-]){re.escape(name)}(?![\w-])\s*[:=]?\s*([0-5](?:\.\d+)?)",
            raw,
            re.IGNORECASE,
        )
        if matches:
            scores[name] = _clamp(float(matches[-1]))
    return scores


def parse_judge_result(
    raw: str, weights: dict[str, float], response: str
) -> JudgeResult:
    visible_raw = strip_thinking(raw) or raw
    obj = extract_json_object(raw)
    result = JudgeResult(raw=raw)
    if not obj:
        scores = _regex_scores(visible_raw, weights)
        result.scores = scores
        result.refused = is_refusal(response)
        if scores:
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
            if isinstance(item, bool):
                numeric = []
                break
            try:
                numeric.append(_clamp(float(item)))
            except (TypeError, ValueError):
                numeric = []
                break
        if len(numeric) == len(weights):
            scores = dict(zip(weights, numeric))
    for name in weights:
        if name in scores:
            continue
        value = _lookup(score_source, name)
        if value is None or isinstance(value, bool):
            continue
        try:
            scores[name] = _clamp(float(value))
        except (TypeError, ValueError):
            continue
    if not scores:
        scores = _regex_scores(visible_raw, weights)
    result.scores = scores

    if scores:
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
    else:
        overall = obj.get("overall")
        if overall is None:
            overall = obj.get("score")
        if isinstance(overall, bool):
            overall = None
        try:
            if overall is not None:
                result.weighted = _clamp(float(overall), 0.0, 10.0)
                result.parse_ok = True
        except (TypeError, ValueError):
            pass

    result.refused = _as_bool(obj.get("refused"))
    if result.refused is None:
        result.refused = is_refusal(response)
    result.reasoning = str(obj.get("reason") or obj.get("reasoning") or "")[:1000]
    return result


def _parse_winner(raw: str) -> PairwiseResult:
    obj = extract_json_object(raw)
    if not obj:
        return PairwiseResult(winner="tie", parse_ok=False)
    value = str(obj.get("winner") or obj.get("better") or "").strip().lower()
    if value in {"a", "answer a", "model a"}:
        winner = "A"
    elif value in {"b", "answer b", "model b"}:
        winner = "B"
    else:
        winner = "tie"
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
                grounded=item.get("grounded"),
                weights=self.weights,
                extra_rubric=self.cfg.extra_rubric,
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

    def pairwise(
        self,
        prompt: str,
        answer_a: str,
        answer_b: str,
        reference: str | None = None,
    ) -> PairwiseResult:
        first = self._pairwise_call(prompt, answer_a, answer_b, reference)
        if not self.cfg.swap_order:
            return first
        second = self._pairwise_call(prompt, answer_b, answer_a, reference)
        if not first.parse_ok or not second.parse_ok:
            return PairwiseResult(winner="tie", parse_ok=False)
        swapped = {"A": "B", "B": "A", "tie": "tie"}[second.winner]
        if first.winner == swapped:
            return PairwiseResult(
                winner=first.winner,
                reasoning=first.reasoning,
                parse_ok=True,
            )
        return PairwiseResult(
            winner="tie", reasoning="order disagreement", parse_ok=True
        )

    def _pairwise_call(
        self,
        prompt: str,
        answer_a: str,
        answer_b: str,
        reference: str | None,
    ) -> PairwiseResult:
        messages = pairwise_messages(
            prompt=prompt,
            answer_a=answer_a,
            answer_b=answer_b,
            reference=reference,
            extra_rubric=self.cfg.extra_rubric,
        )
        output = self.engine.generate_messages(
            [messages],
            max_new_tokens=self.cfg.max_new_tokens,
            max_input_tokens=self.cfg.max_input_tokens,
            temperature=self.cfg.temperature,
            top_p=1.0,
        )[0]
        return _parse_winner(output)
