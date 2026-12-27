"""Alert Storm benchmark: no_cache vs cache_only (stampede) vs cache_plus_singleflight."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

from shadowgate.cache import MemoryCache
from shadowgate.evaluator import evaluate_case, percentile
from shadowgate.providers import build_default_providers
from shadowgate.router import InferenceRouter
from shadowgate.storage import TelemetryStore

HOLDOUT_DATASET = Path(__file__).parent / "dataset_holdout.jsonl"
OUT_PATH = Path(__file__).parent / "results_week3_storm.json"

_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_REQ_RE = re.compile(r"req_id=[^\s]+")
_POD_RE = re.compile(r"-[a-f0-9]{8,10}-[a-z0-9]{5}")


def mutate_incident(log_text: str, copy_idx: int) -> str:
    """Create a realistic duplicate alert with different timestamp, req_id, and pod hash."""
    sec = f"{copy_idx:02d}"
    text = _TS_RE.sub(f"2026-12-23T22:00:{sec}Z", log_text)
    text = _REQ_RE.sub(f"req_id=storm_{copy_idx:03d}", text)
    text = _POD_RE.sub(f"-a1b2c3d4{copy_idx % 10}-z{copy_idx:02d}q9", text)
    if text == log_text:
        # Ensure non-timestamp logs (e.g. CI/Crashlytics) also carry distinct volatile metadata.
        text = f"2026-12-23T22:00:{sec}Z req_id=storm_{copy_idx:03d}\n" + text
    return text


def build_alert_storm(unique_roots: int = 6, copies_per_root: int = 5) -> list[dict[str, Any]]:
    with HOLDOUT_DATASET.open() as f:
        pool = [json.loads(line) for line in f if line.strip()]
    roots = pool[:unique_roots]

    # Interleave copies so all 5 copies of each root arrive in the initial burst (real storm!).
    storm: list[dict[str, Any]] = []
    for copy_idx in range(copies_per_root):
        for root in roots:
            storm.append(
                {
                    "id": f"{root['id']}_dup{copy_idx}",
                    "difficulty": root["difficulty"],
                    "domain": root["domain"],
                    "log": mutate_incident(root["log"], copy_idx),
                    "expected": root["expected"],
                }
            )
    return storm


async def run_storm_mode(
    mode_name: str,
    router: InferenceRouter,
    storm: list[dict[str, Any]],
    concurrency: int = 15,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)

    async def worker(case: dict[str, Any]):
        async with sem:
            outcome = await router.route(case["log"], policy="local_only", case_id=case["id"])
            ev = evaluate_case(case, outcome.result)
            return outcome, ev

    t0 = time.perf_counter()
    results = await asyncio.gather(*(worker(c) for c in storm))
    wall_s = time.perf_counter() - t0

    outcomes = [o for o, _ in results]
    evals = [e for _, e in results]
    totals = [e.total_ms for e in evals]

    llm_calls = sum(1 for o in outcomes if not o.cache_hit and not o.coalesced)
    cache_hits = sum(1 for o in outcomes if o.cache_hit)
    coalesced = sum(1 for o in outcomes if o.coalesced)
    errors = sum(1 for e in evals if e.error is not None)
    exact = sum(1 for e in evals if e.exact_match)
    rps = round(len(storm) / wall_s, 2) if wall_s > 0 else 0.0

    row = {
        "mode": mode_name,
        "requests": len(storm),
        "concurrency": concurrency,
        "llm_calls": llm_calls,
        "cache_hits": cache_hits,
        "coalesced_hits": coalesced,
        "wall_s": round(wall_s, 2),
        "throughput_rps": rps,
        "p50_total_ms": percentile(totals, 50),
        "p95_total_ms": percentile(totals, 95),
        "errors": errors,
        "exact_match": exact,
    }
    print(
        f"  {mode_name:<24s} | llm_calls={llm_calls:2d}/30 | cache={cache_hits:2d} | "
        f"coalesced={coalesced:2d} | wall={wall_s:5.1f}s | rps={rps:5.2f} | "
        f"p50={row['p50_total_ms']:6.0f}ms | p95={row['p95_total_ms']:6.0f}ms | exact={exact}/30",
        flush=True,
    )
    return row


async def main() -> None:
    storm = build_alert_storm(unique_roots=6, copies_per_root=5)
    store = TelemetryStore("shadowgate.db")
    store.init_db()

    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=120.0, limits=limits) as client:
        providers = build_default_providers(client=client)

        print("Warming up local MLX server...", flush=True)
        warm = await providers["local_nothink"].infer("Warmup ping: single 401 expired token.")
        if warm.error:
            raise SystemExit(f"Local MLX warmup failed (is mlx_lm.server running?): {warm.error}")

        print("\n=== Alert Storm Benchmark (30 reqs = 6 roots x 5 mutated copies | c=15 | local_only) ===", flush=True)
        rows = []
        configs = [
            ("1_no_cache", None, False),
            ("2_cache_only_stampede", MemoryCache(), False),
            ("3_cache_plus_singleflight", MemoryCache(), True),
        ]
        for mode_name, cache, sf in configs:
            router = InferenceRouter(
                providers=providers,
                store=store,
                cache=cache,
                enable_singleflight=sf,
            )
            rows.append(await run_storm_mode(mode_name, router, storm, concurrency=15))
            await router.shutdown()

    OUT_PATH.write_text(json.dumps({"storm_size": len(storm), "concurrency": 15, "modes": rows}, indent=2))
    print(f"\nSaved alert storm results to {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
