"""Run the full golden dataset eval across local_nothink, local_think, and gemini."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import httpx

from shadowgate.evaluator import TRIAGE_FIELDS, CaseEval, evaluate_case, summarize_provider
from shadowgate.providers import OpenAICompatibleProvider, build_default_providers
from shadowgate.storage import TelemetryStore

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"
REPORT_PATH = Path(__file__).parent / "results_week1.json"


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


async def infer_with_retry(
    provider: OpenAICompatibleProvider,
    log_text: str,
    max_retries: int = 3,
):
    """Retry transient HTTP 429 rate-limit responses with exponential backoff."""
    for attempt in range(max_retries + 1):
        res = await provider.infer(log_text)
        if res.error and "HTTP 429" in res.error and attempt < max_retries:
            wait_s = 10 * (attempt + 1)
            print(f"    [429 rate limit on {provider.config.name}] sleeping {wait_s}s...", flush=True)
            await asyncio.sleep(wait_s)
            continue
        return res
    return res


async def run_provider_suite(
    name: str,
    provider: OpenAICompatibleProvider,
    cases: list[dict],
    store: TelemetryStore,
    delay_s: float = 0.0,
) -> list[CaseEval]:
    print(f"\n--- Running [{name}] ({provider.config.model}) on {len(cases)} cases ---", flush=True)
    evals: list[CaseEval] = []

    for idx, case in enumerate(cases, start=1):
        res = await infer_with_retry(provider, case["log"])
        await store.record(res, case_id=case["id"])
        ev = evaluate_case(case, res)
        evals.append(ev)

        status = "PASS" if ev.exact_match else ("ERR " if ev.error else "MISS")
        ttfc = f"{ev.ttfc_ms:.0f}ms" if ev.ttfc_ms is not None else "n/a"
        print(
            f"  [{idx:02d}/{len(cases)}] {ev.case_id} ({ev.difficulty:6s}) {status} | "
            f"TTFC={ttfc:>7s} Total={ev.total_ms:7.0f}ms | out={ev.completion_tokens:4d}",
            flush=True,
        )
        if delay_s > 0 and idx < len(cases):
            await asyncio.sleep(delay_s)

    return evals


def print_report(summaries: dict[str, dict], all_evals: dict[str, list[CaseEval]]) -> None:
    print("\n" + "=" * 96)
    print("WEEK 1 BENCHMARK SUMMARY (20 Golden Cases)")
    print("=" * 96)
    header = (
        f"{'Provider':<15} {'Exact':>8} {'JSON':>6} {'Easy':>7} {'Med':>7} {'Hard':>7} "
        f"{'p50 TTFT':>9} {'p50 TTFC':>9} {'p50 Tot':>9} {'p95 Tot':>9} {'EstCost':>9}"
    )
    print(header)
    print("-" * len(header))

    for name, s in summaries.items():
        d = s["by_difficulty"]
        easy = f"{d['easy']['hits']}/{d['easy']['total']}"
        med = f"{d['medium']['hits']}/{d['medium']['total']}"
        hard = f"{d['hard']['hits']}/{d['hard']['total']}"
        exact = f"{s['exact_match']}/{s['total']} ({s['exact_match_rate']*100:.0f}%)"
        json_ok = f"{s['json_valid']}/{s['total']}"
        print(
            f"{name:<15} {exact:>8} {json_ok:>6} {easy:>7} {med:>7} {hard:>7} "
            f"{s['p50_ttft_ms'] or 0:7.0f}ms {s['p50_ttfc_ms'] or 0:7.0f}ms "
            f"{s['p50_total_ms'] or 0:7.0f}ms {s['p95_total_ms'] or 0:7.0f}ms "
            f"${s['total_cost_usd']:.5f}"
        )

    print("\nFIELD-LEVEL ACCURACY")
    print("-" * 60)
    print(f"{'Provider':<15} " + " ".join(f"{f:>10}" for f in TRIAGE_FIELDS))
    for name, s in summaries.items():
        fa = s["field_accuracy"]
        print(f"{name:<15} " + " ".join(f"{fa[f]*100:9.0f}%" for f in TRIAGE_FIELDS))

    print("\nFAILURE BREAKDOWN (Only Mismatched Fields)")
    print("-" * 96)
    for name, evals in all_evals.items():
        misses = [e for e in evals if not e.exact_match]
        print(f"\n[{name}] {len(misses)} misses:")
        for e in misses:
            if e.error:
                print(f"  - {e.case_id} ({e.difficulty}/{e.domain}): ERROR -> {e.error}")
                continue
            diffs = [
                f"{f}: got={e.predicted[f]!r} exp={e.expected[f]!r}"
                for f in TRIAGE_FIELDS
                if not e.field_matches[f]
            ]
            print(f"  - {e.case_id} ({e.difficulty}/{e.domain}): " + "; ".join(diffs))


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run golden dataset eval across Shadowgate providers.")
    parser.add_argument("providers", nargs="*", default=["local_nothink", "local_think", "gemini"])
    parser.add_argument("--out", type=Path, default=REPORT_PATH, help="Output JSON report path")
    args = parser.parse_args()

    selected = args.providers
    report_path: Path = args.out
    cases = load_dataset()
    store = TelemetryStore("shadowgate.db")
    store.init_db()

    all_evals: dict[str, list[CaseEval]] = {}
    summaries: dict[str, dict] = {}

    async with httpx.AsyncClient(timeout=120.0) as client:
        providers = build_default_providers(client=client)

        # Warm up MLX model once so case_001 doesn't pay one-time JIT/load overhead.
        if any(p.startswith("local_") for p in selected) and "local_nothink" in providers:
            print("Warming up local MLX server...", flush=True)
            warm = await providers["local_nothink"].infer("Warmup ping: single 401 expired token.")
            if warm.error:
                raise SystemExit(f"Local MLX warmup failed (is mlx_lm.server running?): {warm.error}")

        for name in selected:
            if name not in providers:
                print(f"Skipping unknown/unconfigured provider: {name}")
                continue
            delay = 1.5 if name == "gemini" else 0.0
            evals = await run_provider_suite(name, providers[name], cases, store, delay_s=delay)
            all_evals[name] = evals
            summaries[name] = summarize_provider(evals)

    print_report(summaries, all_evals)

    report_path.write_text(
        json.dumps(
            {
                "summaries": summaries,
                "cases": {k: [asdict(e) for e in v] for k, v in all_evals.items()},
            },
            indent=2,
        )
    )
    print(f"\nSaved full JSON report to {report_path} and telemetry to shadowgate.db")


if __name__ == "__main__":
    asyncio.run(main())
