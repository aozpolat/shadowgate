from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shadowgate.schemas import InferenceResult

TRIAGE_FIELDS: tuple[str, ...] = ("severity", "category", "component", "action")


@dataclass(frozen=True)
class CaseEval:
    case_id: str
    difficulty: str
    domain: str
    provider: str
    model: str
    json_valid: bool
    exact_match: bool
    field_matches: dict[str, bool]
    expected: dict[str, str]
    predicted: dict[str, str] | None
    error: str | None
    ttft_ms: float | None
    ttfc_ms: float | None
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_usd: float


def evaluate_case(case: dict[str, Any], result: InferenceResult) -> CaseEval:
    """Deterministically score a single InferenceResult against dataset ground truth."""
    expected: dict[str, str] = case["expected"]
    m = result.metrics

    if result.error is not None or result.parsed is None:
        return CaseEval(
            case_id=case["id"],
            difficulty=case["difficulty"],
            domain=case.get("domain", "unknown"),
            provider=m.provider,
            model=m.model,
            json_valid=False,
            exact_match=False,
            field_matches={f: False for f in TRIAGE_FIELDS},
            expected=expected,
            predicted=None,
            error=result.error or result.parse_error,
            ttft_ms=m.ttft_ms,
            ttfc_ms=m.ttfc_ms,
            total_ms=m.total_ms,
            prompt_tokens=m.prompt_tokens,
            completion_tokens=m.completion_tokens,
            cached_tokens=m.cached_tokens,
            cost_usd=m.cost_usd,
        )

    predicted = result.parsed.model_dump()
    field_matches = {f: predicted.get(f) == expected.get(f) for f in TRIAGE_FIELDS}

    return CaseEval(
        case_id=case["id"],
        difficulty=case["difficulty"],
        domain=case.get("domain", "unknown"),
        provider=m.provider,
        model=m.model,
        json_valid=True,
        exact_match=all(field_matches.values()),
        field_matches=field_matches,
        expected=expected,
        predicted=predicted,
        error=None,
        ttft_ms=m.ttft_ms,
        ttfc_ms=m.ttfc_ms,
        total_ms=m.total_ms,
        prompt_tokens=m.prompt_tokens,
        completion_tokens=m.completion_tokens,
        cached_tokens=m.cached_tokens,
        cost_usd=m.cost_usd,
    )


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolated percentile (p in 0..100)."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return round(xs[0], 2)
    k = (len(xs) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    frac = k - lo
    return round(xs[lo] + (xs[hi] - xs[lo]) * frac, 2)


def summarize_provider(evals: list[CaseEval]) -> dict[str, Any]:
    """Aggregate accuracy, difficulty slices, field breakdown, latency percentiles, and cost."""
    n = len(evals)
    if n == 0:
        return {}

    ttfts = [e.ttft_ms for e in evals if e.ttft_ms is not None]
    ttfcs = [e.ttfc_ms for e in evals if e.ttfc_ms is not None]
    totals = [e.total_ms for e in evals]

    by_difficulty: dict[str, dict[str, Any]] = {}
    for diff in ("easy", "medium", "hard"):
        subset = [e for e in evals if e.difficulty == diff]
        if subset:
            hits = sum(1 for e in subset if e.exact_match)
            by_difficulty[diff] = {
                "hits": hits,
                "total": len(subset),
                "rate": round(hits / len(subset), 4),
            }

    field_accuracy = {
        f: round(sum(1 for e in evals if e.field_matches[f]) / n, 4)
        for f in TRIAGE_FIELDS
    }

    return {
        "provider": evals[0].provider,
        "model": evals[0].model,
        "total": n,
        "json_valid": sum(1 for e in evals if e.json_valid),
        "json_valid_rate": round(sum(1 for e in evals if e.json_valid) / n, 4),
        "exact_match": sum(1 for e in evals if e.exact_match),
        "exact_match_rate": round(sum(1 for e in evals if e.exact_match) / n, 4),
        "field_accuracy": field_accuracy,
        "by_difficulty": by_difficulty,
        "p50_ttft_ms": percentile(ttfts, 50),
        "p95_ttft_ms": percentile(ttfts, 95),
        "p50_ttfc_ms": percentile(ttfcs, 50),
        "p95_ttfc_ms": percentile(ttfcs, 95),
        "p50_total_ms": percentile(totals, 50),
        "p95_total_ms": percentile(totals, 95),
        "total_prompt_tokens": sum(e.prompt_tokens for e in evals),
        "total_completion_tokens": sum(e.completion_tokens for e in evals),
        "total_cached_tokens": sum(e.cached_tokens for e in evals),
        "total_cost_usd": round(sum(e.cost_usd for e in evals), 6),
    }
