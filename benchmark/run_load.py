"""Concurrent load & queueing-latency stress test for Shadowgate."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

from shadowgate.evaluator import evaluate_case, percentile
from shadowgate.providers import build_default_providers
from shadowgate.router import InferenceRouter, RoutingPolicy
from shadowgate.storage import TelemetryStore

DEV_DATASET = Path(__file__).parent / "dataset.jsonl"
HOLDOUT_DATASET = Path(__file__).parent / "dataset_holdout.jsonl"
DEFAULT_OUT = Path(__file__).parent / "results_week3_concurrency.json"


def load_all_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for path in (DEV_DATASET, HOLDOUT_DATASET):
        if path.exists():
            with path.open() as f:
                cases.extend(json.loads(line) for line in f if line.strip())
    return cases


async def run_concurrency_level(
    router: InferenceRouter,
    policy: RoutingPolicy,
    cases: list[dict[str, Any]],
    concurrency: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)

    async def worker(case: dict[str, Any]):
        async with sem:
            outcome = await router.route(case["log"], policy=policy, case_id=case["id"])
            ev = evaluate_case(case, outcome.result)
            return outcome, ev

    t0 = time.perf_counter()
    results = await asyncio.gather(*(worker(c) for c in cases))
    wall_s = time.perf_counter() - t0

    evals = [ev for _, ev in results]
    outcomes = [out for out, _ in results]

    ttfts = [e.ttft_ms for e in evals if e.ttft_ms is not None]
    totals = [e.total_ms for e in evals]
    errors = sum(1 for e in evals if e.error is not None)
    exact = sum(1 for e in evals if e.exact_match)
    cache_hits = sum(1 for o in outcomes if o.cache_hit)
    overflows = sum(1 for o in outcomes if o.overflow_triggered)
    local_served = sum(1 for o in outcomes if o.served_by == router.local_key)
    frontier_served = sum(1 for o in outcomes if o.served_by == router.frontier_key)
    throughput = round(len(cases) / wall_s, 2) if wall_s > 0 else 0.0

    summary = {
        "policy": policy,
        "max_local_inflight": router.max_local_inflight,
        "concurrency": concurrency,
        "requests": len(cases),
        "local_served": local_served,
        "frontier_served": frontier_served,
        "overflow_routed": overflows,
        "wall_s": round(wall_s, 2),
        "throughput_rps": throughput,
        "errors": errors,
        "cache_hits": cache_hits,
        "exact_match": exact,
        "exact_match_rate": round(exact / len(cases), 4),
        "p50_ttft_ms": percentile(ttfts, 50),
        "p95_ttft_ms": percentile(ttfts, 95),
        "p50_total_ms": percentile(totals, 50),
        "p95_total_ms": percentile(totals, 95),
        "max_total_ms": round(max(totals), 2) if totals else None,
        "total_cost_usd": round(sum(e.cost_usd for e in evals), 6),
    }

    print(
        f"  c={concurrency:2d} | local={local_served:2d} frontier={frontier_served:2d} (ovf={overflows:2d}) | "
        f"wall={wall_s:5.1f}s | rps={throughput:4.2f} | "
        f"p50_Tot={summary['p50_total_ms'] or 0:6.0f}ms | p95_Tot={summary['p95_total_ms'] or 0:6.0f}ms | "
        f"err={errors} | exact={exact}/{len(cases)} | cost=${summary['total_cost_usd']:.5f}",
        flush=True,
    )
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Shadowgate concurrent load test.")
    parser.add_argument("--policy", default="local_only", choices=["local_only", "hybrid", "frontier_only"])
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8, 15])
    parser.add_argument("--n", type=int, default=20, help="Unique cases per concurrency level")
    parser.add_argument("--compare-overflow", action="store_true", help="Compare local_only vs hybrid vs hybrid+overflow at c=8")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    all_cases = load_all_cases()
    # Use the first N holdout cases (or combined) so every request is a distinct unseen log.
    cases = all_cases[20 : 20 + args.n] if len(all_cases) >= 20 + args.n else all_cases[: args.n]

    store = TelemetryStore("shadowgate.db")
    store.init_db()

    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=120.0, limits=limits) as client:
        providers = build_default_providers(client=client)

        if args.compare_overflow or args.policy in ("local_only", "hybrid"):
            print("Warming up local MLX server...", flush=True)
            warm = await providers["local_nothink"].infer("Warmup ping: single 401 expired token.")
            if warm.error:
                raise SystemExit(f"Local MLX warmup failed (is mlx_lm.server running?): {warm.error}")

        if args.compare_overflow:
            c = args.levels[0] if len(args.levels) == 1 else 8
            print(f"\n=== Overflow Load Comparison ({len(cases)} unique holdout logs | c={c} | cache=OFF) ===", flush=True)
            rows = []
            modes: list[tuple[str, RoutingPolicy, int | None]] = [
                ("local_only", "local_only", None),
                ("hybrid_no_overflow", "hybrid", None),
                ("hybrid_overflow_3", "hybrid", 3),
            ]
            for label, pol, cap in modes:
                print(f"\n[{label}]", flush=True)
                router = InferenceRouter(
                    providers=providers,
                    store=store,
                    cache=None,
                    max_local_inflight=cap,
                )
                row = await run_concurrency_level(router, pol, cases, c)
                row["label"] = label
                rows.append(row)
                await router.shutdown()

            args.out.write_text(json.dumps({"concurrency": c, "cases": len(cases), "modes": rows}, indent=2))
            print(f"\nSaved overflow comparison to {args.out}")
            return

        router = InferenceRouter(providers=providers, store=store, cache=None, max_local_inflight=None)
        print(
            f"\n=== Load Test: policy={args.policy} | cache=OFF | {len(cases)} unique logs/level ===",
            flush=True,
        )
        rows = []
        for level in args.levels:
            rows.append(await run_concurrency_level(router, args.policy, cases, level))

        await router.shutdown()

    args.out.write_text(
        json.dumps(
            {
                "policy": args.policy,
                "cache_enabled": False,
                "cases_per_level": len(cases),
                "levels": rows,
            },
            indent=2,
        )
    )
    print(f"\nSaved load test results to {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
