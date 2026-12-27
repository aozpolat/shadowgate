"""Compare routing policies (local_only vs hybrid vs frontier_only) through InferenceRouter."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import httpx

from shadowgate.evaluator import TRIAGE_FIELDS, CaseEval, evaluate_case, summarize_provider
from shadowgate.providers import build_default_providers
from shadowgate.router import InferenceRouter, RoutingPolicy
from shadowgate.storage import TelemetryStore

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"
DEFAULT_OUT = Path(__file__).parent / "results_week2_policies.json"


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


async def run_policy(
    router: InferenceRouter,
    policy: RoutingPolicy,
    cases: list[dict],
    frontier_delay_s: float = 2.0,
) -> tuple[list[CaseEval], Counter[str], Counter[str]]:
    print(f"\n--- Running policy [{policy}] on {len(cases)} cases ---", flush=True)
    evals: list[CaseEval] = []
    served_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()

    for idx, case in enumerate(cases, start=1):
        # Retry once on transient HTTP 429 from free-tier Frontier API.
        for attempt in range(3):
            outcome = await router.route(case["log"], policy=policy, case_id=case["id"])
            if outcome.result.error and "HTTP 429" in outcome.result.error and attempt < 2:
                wait_s = 10 * (attempt + 1)
                print(f"    [429 rate limit] sleeping {wait_s}s...", flush=True)
                await asyncio.sleep(wait_s)
                continue
            break

        served_counts[outcome.served_by] += 1
        reason_counts[outcome.reason] += 1

        ev = evaluate_case(case, outcome.result)
        evals.append(ev)

        status = "PASS" if ev.exact_match else ("ERR " if ev.error else "MISS")
        print(
            f"  [{idx:02d}/{len(cases)}] {ev.case_id} ({ev.difficulty:6s}) {status} | "
            f"via={outcome.served_by:<13s} ({outcome.reason:<29s}) | "
            f"Total={ev.total_ms:6.0f}ms",
            flush=True,
        )

        if outcome.served_by == router.frontier_key and idx < len(cases):
            await asyncio.sleep(frontier_delay_s)

    return evals, served_counts, reason_counts


def print_comparison(
    policy_summaries: dict[str, dict],
    served_by_policy: dict[str, dict[str, int]],
    all_evals: dict[str, list[CaseEval]],
) -> None:
    frontier_cost = policy_summaries.get("frontier_only", {}).get("total_cost_usd", 0.0)

    print("\n" + "=" * 108)
    print("WEEK 2 POLICY COMPARISON (local_only vs hybrid vs frontier_only)")
    print("=" * 108)
    header = (
        f"{'Policy':<15} {'Exact':>11} {'JSON':>6} {'Easy':>6} {'Med':>6} {'Hard':>6} "
        f"{'Local%':>7} {'p50 Tot':>8} {'p95 Tot':>8} {'EstCost':>9} {'CostCut':>8}"
    )
    print(header)
    print("-" * len(header))

    for policy, s in policy_summaries.items():
        d = s["by_difficulty"]
        served = served_by_policy[policy]
        local_n = served.get("local_nothink", 0)
        local_pct = (local_n / s["total"]) * 100 if s["total"] else 0.0
        cost = s["total_cost_usd"]
        cost_cut = ((1 - cost / frontier_cost) * 100) if frontier_cost > 0 else 0.0
        exact = f"{s['exact_match']}/{s['total']} ({s['exact_match_rate']*100:.0f}%)"
        print(
            f"{policy:<15} {exact:>11} {s['json_valid']:>3}/{s['total']:<2} "
            f"{d['easy']['hits']}/{d['easy']['total']:<4} "
            f"{d['medium']['hits']}/{d['medium']['total']:<4} "
            f"{d['hard']['hits']}/{d['hard']['total']:<4} "
            f"{local_pct:6.0f}% {s['p50_total_ms'] or 0:6.0f}ms {s['p95_total_ms'] or 0:6.0f}ms "
            f"${cost:.5f} {cost_cut:7.0f}%"
        )

    print("\nFIELD-LEVEL ACCURACY BY POLICY")
    print("-" * 60)
    print(f"{'Policy':<15} " + " ".join(f"{f:>10}" for f in TRIAGE_FIELDS))
    for policy, s in policy_summaries.items():
        fa = s["field_accuracy"]
        print(f"{policy:<15} " + " ".join(f"{fa[f]*100:9.0f}%" for f in TRIAGE_FIELDS))

    if "hybrid" in all_evals:
        misses = [e for e in all_evals["hybrid"] if not e.exact_match]
        print(f"\n[hybrid] {len(misses)} misses:")
        for e in misses:
            if e.error:
                print(f"  - {e.case_id} ({e.difficulty}/{e.domain}) via={e.provider}: ERROR -> {e.error}")
            else:
                diffs = [
                    f"{f}: got={e.predicted[f]!r} exp={e.expected[f]!r}"
                    for f in TRIAGE_FIELDS
                    if not e.field_matches[f]
                ]
                print(f"  - {e.case_id} ({e.difficulty}/{e.domain}) via={e.provider}: " + "; ".join(diffs))


async def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Shadowgate routing policies.")
    parser.add_argument(
        "policies",
        nargs="*",
        default=["local_only", "hybrid", "frontier_only"],
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    cases = load_dataset(args.dataset)
    store = TelemetryStore("shadowgate.db")
    store.init_db()

    all_evals: dict[str, list[CaseEval]] = {}
    summaries: dict[str, dict] = {}
    served_by_policy: dict[str, dict[str, int]] = {}
    reasons_by_policy: dict[str, dict[str, int]] = {}

    async with httpx.AsyncClient(timeout=90.0) as client:
        providers = build_default_providers(client=client)
        router = InferenceRouter(providers=providers, store=store)

        if any(p in ("local_only", "hybrid") for p in args.policies):
            print("Warming up local MLX server...", flush=True)
            warm = await providers["local_nothink"].infer("Warmup ping: single 401 expired token.")
            if warm.error:
                raise SystemExit(f"Local MLX warmup failed (is mlx_lm.server running?): {warm.error}")

        for policy in args.policies:
            evals, served, reasons = await run_policy(router, policy, cases)
            all_evals[policy] = evals
            summary = summarize_provider(evals)
            summary["policy"] = policy
            summary["served_by"] = dict(served)
            summary["reasons"] = dict(reasons)
            summaries[policy] = summary
            served_by_policy[policy] = dict(served)
            reasons_by_policy[policy] = dict(reasons)
            # Save incremental checkpoint after each policy completes.
            args.out.write_text(
                json.dumps(
                    {
                        "summaries": summaries,
                        "cases": {k: [asdict(e) for e in v] for k, v in all_evals.items()},
                    },
                    indent=2,
                )
            )

        await router.shutdown()

    print_comparison(summaries, served_by_policy, all_evals)

    args.out.write_text(
        json.dumps(
            {
                "summaries": summaries,
                "cases": {k: [asdict(e) for e in v] for k, v in all_evals.items()},
            },
            indent=2,
        )
    )
    print(f"\nSaved policy comparison report to {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
