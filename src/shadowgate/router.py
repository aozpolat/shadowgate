from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from shadowgate.cache import CacheBackend, build_cache_key
from shadowgate.evaluator import TRIAGE_FIELDS
from shadowgate.schemas import InferenceResult, ProviderMetrics
from shadowgate.storage import TelemetryStore

RoutingPolicy = Literal["frontier_only", "local_only", "shadow", "hybrid"]

_CRASHLYTICS_MARKERS = (
    "firebase crashlytics",
    "android anr",
    "exception type: exc_",
)
_GATEWAY_5XX_MARKERS = ("status=500", "status=502", "status=503", "status=504", "bad gateway")


def classify_hybrid_target(log_text: str) -> tuple[Literal["local", "frontier"], str]:
    """Rule-based pre-router derived from Week 1/2 empirical failure analysis."""
    lower = log_text.lower()

    if any(marker in lower for marker in _CRASHLYTICS_MARKERS):
        return "frontier", "hybrid_frontier_crashlytics"

    if "upstream" in lower and any(code in lower for code in _GATEWAY_5XX_MARKERS):
        return "frontier", "hybrid_frontier_gateway_cascade"

    line_count = len([line for line in log_text.splitlines() if line.strip()])
    if line_count >= 10 or len(log_text) >= 900:
        return "frontier", "hybrid_frontier_long_log"

    return "local", "hybrid_local_default"


class ProviderLike(Protocol):
    async def infer(self, log_text: str) -> InferenceResult: ...


@dataclass(frozen=True)
class RouteOutcome:
    policy: RoutingPolicy
    served_by: str
    reason: str
    run_id: int
    result: InferenceResult
    shadow_scheduled: bool = False
    shadow_dropped: bool = False
    fallback_triggered: bool = False
    overflow_triggered: bool = False
    cache_hit: bool = False
    coalesced: bool = False


class InferenceRouter:
    """Routes triage requests across local & frontier providers with non-blocking shadow fan-out."""

    def __init__(
        self,
        providers: dict[str, ProviderLike],
        store: TelemetryStore,
        *,
        frontier_key: str = "gemini",
        local_key: str = "local_nothink",
        max_concurrent_shadows: int = 2,
        max_local_inflight: int | None = 3,
        cache: CacheBackend | None = None,
        cache_ttl_s: int = 300,
        enable_singleflight: bool = True,
    ) -> None:
        self.providers = providers
        self.store = store
        self.frontier_key = frontier_key
        self.local_key = local_key
        self._shadow_sem = asyncio.Semaphore(max_concurrent_shadows)
        # Keep strong references to background shadow tasks so Python GC never cancels them mid-flight.
        self._shadow_tasks: set[asyncio.Task[Any]] = set()
        self.dropped_shadows: int = 0
        self.max_local_inflight = max_local_inflight
        self._local_inflight: int = 0
        self.overflow_routed: int = 0
        self.cache = cache
        self.cache_ttl_s = cache_ttl_s
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.enable_singleflight = enable_singleflight
        self._inflight: dict[str, asyncio.Future[InferenceResult]] = {}
        self.coalesced_hits: int = 0

    @property
    def in_flight_shadows(self) -> int:
        return len(self._shadow_tasks)

    @property
    def local_inflight(self) -> int:
        return self._local_inflight

    def _require_provider(self, key: str) -> ProviderLike:
        provider = self.providers.get(key)
        if provider is None:
            raise KeyError(f"Provider '{key}' is not configured. Available: {list(self.providers.keys())}")
        return provider

    async def _cache_lookup(
        self, log_text: str, policy: RoutingPolicy, case_id: str | None
    ) -> tuple[str | None, RouteOutcome | None]:
        if self.cache is None or policy == "shadow":
            return None, None

        key = build_cache_key(log_text, policy)
        t0 = time.perf_counter()
        try:
            cached = await self.cache.get(key)
        except Exception:
            # Cache failures must always fail-open so inference continues uninterrupted.
            return key, None

        if cached is None:
            self.cache_misses += 1
            return key, None

        self.cache_hits += 1
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        res = InferenceResult(
            raw_content=cached.model_dump_json(),
            parsed=cached,
            metrics=ProviderMetrics(
                provider="cache",
                model=f"cache:{policy}",
                ttft_ms=elapsed_ms,
                ttfc_ms=elapsed_ms,
                decode_ms=0.0,
                total_ms=elapsed_ms,
                cost_usd=0.0,
            ),
        )
        run_id = await self.store.record(res, case_id=case_id)
        return key, RouteOutcome(
            policy=policy,
            served_by="cache",
            reason="cache_hit",
            run_id=run_id,
            result=res,
            cache_hit=True,
        )

    async def _cache_store(self, key: str | None, result: InferenceResult) -> None:
        # Never cache errors or invalid JSON responses.
        if self.cache is None or key is None or result.error is not None or result.parsed is None:
            return
        try:
            await self.cache.set(key, result.parsed, ttl_s=self.cache_ttl_s)
        except Exception:
            return

    async def route(
        self,
        log_text: str,
        policy: RoutingPolicy = "local_only",
        case_id: str | None = None,
    ) -> RouteOutcome:
        cache_key, cached_outcome = await self._cache_lookup(log_text, policy, case_id)
        if cached_outcome is not None:
            return cached_outcome

        # Singleflight (in-flight coalescing): collapse concurrent stampedes for the same normalized log.
        if self.enable_singleflight and cache_key is not None:
            existing = self._inflight.get(cache_key)
            if existing is not None:
                t0 = time.perf_counter()
                shared_res = await asyncio.shield(existing)
                wait_ms = round((time.perf_counter() - t0) * 1000, 2)
                self.coalesced_hits += 1
                follower_res = InferenceResult(
                    raw_content=shared_res.raw_content,
                    reasoning=shared_res.reasoning,
                    parsed=shared_res.parsed,
                    parse_error=shared_res.parse_error,
                    error=shared_res.error,
                    metrics=ProviderMetrics(
                        provider="coalesced",
                        model=shared_res.metrics.model,
                        ttft_ms=wait_ms,
                        ttfc_ms=wait_ms,
                        decode_ms=0.0,
                        total_ms=wait_ms,
                        cost_usd=0.0,
                    ),
                )
                run_id = await self.store.record(follower_res, case_id=case_id)
                return RouteOutcome(
                    policy=policy,
                    served_by="coalesced",
                    reason="singleflight_coalesced",
                    run_id=run_id,
                    result=follower_res,
                    coalesced=True,
                )

            loop = asyncio.get_running_loop()
            leader_fut: asyncio.Future[InferenceResult] = loop.create_future()
            self._inflight[cache_key] = leader_fut
            try:
                outcome = await self._execute_route(log_text, policy, case_id, cache_key)
                if not leader_fut.done():
                    leader_fut.set_result(outcome.result)
                return outcome
            except BaseException as exc:
                if not leader_fut.done():
                    leader_fut.set_exception(exc)
                raise
            finally:
                self._inflight.pop(cache_key, None)

        return await self._execute_route(log_text, policy, case_id, cache_key)

    async def _execute_route(
        self,
        log_text: str,
        policy: RoutingPolicy,
        case_id: str | None,
        cache_key: str | None,
    ) -> RouteOutcome:
        if policy == "frontier_only":
            provider = self._require_provider(self.frontier_key)
            res = await provider.infer(log_text)
            run_id = await self.store.record(res, case_id=case_id)
            await self._cache_store(cache_key, res)
            return RouteOutcome(
                policy=policy,
                served_by=self.frontier_key,
                reason="policy_frontier_only",
                run_id=run_id,
                result=res,
            )

        if policy == "local_only":
            provider = self._require_provider(self.local_key)
            res = await provider.infer(log_text)
            run_id = await self.store.record(res, case_id=case_id)
            await self._cache_store(cache_key, res)
            return RouteOutcome(
                policy=policy,
                served_by=self.local_key,
                reason="policy_local_only",
                run_id=run_id,
                result=res,
            )

        if policy == "shadow":
            primary = self._require_provider(self.frontier_key)
            primary_res = await primary.infer(log_text)
            primary_run_id = await self.store.record(primary_res, case_id=case_id)

            shadow_scheduled = False
            shadow_dropped = False
            if self.local_key in self.providers:
                if self._shadow_sem.locked():
                    # Backpressure: drop shadow instead of building an unbounded queue on local GPU.
                    self.dropped_shadows += 1
                    shadow_dropped = True
                else:
                    task = asyncio.create_task(
                        self._run_shadow(
                            log_text=log_text,
                            case_id=case_id,
                            primary_run_id=primary_run_id,
                            primary_res=primary_res,
                        )
                    )
                    self._shadow_tasks.add(task)
                    task.add_done_callback(self._shadow_tasks.discard)
                    shadow_scheduled = True

            return RouteOutcome(
                policy=policy,
                served_by=self.frontier_key,
                reason="policy_shadow_primary_frontier",
                run_id=primary_run_id,
                result=primary_res,
                shadow_scheduled=shadow_scheduled,
                shadow_dropped=shadow_dropped,
            )

        if policy == "hybrid":
            target, reason = classify_hybrid_target(log_text)
            if target == "frontier":
                frontier = self._require_provider(self.frontier_key)
                frontier_res = await frontier.infer(log_text)
                frontier_run_id = await self.store.record(frontier_res, case_id=case_id)
                if frontier_res.error is None and frontier_res.parsed is not None:
                    await self._cache_store(cache_key, frontier_res)
                    return RouteOutcome(
                        policy=policy,
                        served_by=self.frontier_key,
                        reason=reason,
                        run_id=frontier_run_id,
                        result=frontier_res,
                    )
                if self.local_key in self.providers:
                    local = self._require_provider(self.local_key)
                    local_res = await local.infer(log_text)
                    local_run_id = await self.store.record(local_res, case_id=case_id)
                    await self._cache_store(cache_key, local_res)
                    return RouteOutcome(
                        policy=policy,
                        served_by=self.local_key,
                        reason="hybrid_fallback_local",
                        run_id=local_run_id,
                        result=local_res,
                        fallback_triggered=True,
                    )
                return RouteOutcome(
                    policy=policy,
                    served_by=self.frontier_key,
                    reason=reason,
                    run_id=frontier_run_id,
                    result=frontier_res,
                )

            # Queue overflow protection: shed excess requests to frontier once local GPU queue hits cap.
            if (
                self.max_local_inflight is not None
                and self._local_inflight >= self.max_local_inflight
                and self.frontier_key in self.providers
            ):
                self.overflow_routed += 1
                frontier = self._require_provider(self.frontier_key)
                frontier_res = await frontier.infer(log_text)
                frontier_run_id = await self.store.record(frontier_res, case_id=case_id)
                if frontier_res.error is None and frontier_res.parsed is not None:
                    await self._cache_store(cache_key, frontier_res)
                    return RouteOutcome(
                        policy=policy,
                        served_by=self.frontier_key,
                        reason="hybrid_overflow_frontier",
                        run_id=frontier_run_id,
                        result=frontier_res,
                        overflow_triggered=True,
                    )
                # Bidirectional fallback: if frontier returns 429/503 during overflow, serve via local instead of erroring.
                local = self._require_provider(self.local_key)
                self._local_inflight += 1
                try:
                    local_res = await local.infer(log_text)
                finally:
                    self._local_inflight -= 1
                local_run_id = await self.store.record(local_res, case_id=case_id)
                await self._cache_store(cache_key, local_res)
                return RouteOutcome(
                    policy=policy,
                    served_by=self.local_key,
                    reason="hybrid_overflow_fallback_local",
                    run_id=local_run_id,
                    result=local_res,
                    overflow_triggered=True,
                    fallback_triggered=True,
                )

            local = self._require_provider(self.local_key)
            self._local_inflight += 1
            try:
                local_res = await local.infer(log_text)
            finally:
                self._local_inflight -= 1
            local_run_id = await self.store.record(local_res, case_id=case_id)

            if local_res.error is None and local_res.parsed is not None:
                await self._cache_store(cache_key, local_res)
                return RouteOutcome(
                    policy=policy,
                    served_by=self.local_key,
                    reason=reason,
                    run_id=local_run_id,
                    result=local_res,
                )

            frontier = self._require_provider(self.frontier_key)
            frontier_res = await frontier.infer(log_text)
            frontier_run_id = await self.store.record(frontier_res, case_id=case_id)
            await self._cache_store(cache_key, frontier_res)
            return RouteOutcome(
                policy=policy,
                served_by=self.frontier_key,
                reason="hybrid_fallback_frontier",
                run_id=frontier_run_id,
                result=frontier_res,
                fallback_triggered=True,
            )

        raise ValueError(f"Unsupported routing policy: {policy}")

    async def _run_shadow(
        self,
        *,
        log_text: str,
        case_id: str | None,
        primary_run_id: int,
        primary_res: InferenceResult,
    ) -> None:
        async with self._shadow_sem:
            shadow_provider = self.providers[self.local_key]
            shadow_run_id: int | None = None
            shadow_error: str | None = None
            exact_agree = False
            field_agreements = {f: False for f in TRIAGE_FIELDS}
            latency_delta_ms: float | None = None
            cost_saved_usd = 0.0

            try:
                shadow_res = await shadow_provider.infer(log_text)
                shadow_run_id = await self.store.record(shadow_res, case_id=case_id)
                shadow_error = shadow_res.error or shadow_res.parse_error
                latency_delta_ms = shadow_res.metrics.total_ms - primary_res.metrics.total_ms
                cost_saved_usd = primary_res.metrics.cost_usd - shadow_res.metrics.cost_usd

                if primary_res.parsed is not None and shadow_res.parsed is not None:
                    p_dict = primary_res.parsed.model_dump()
                    s_dict = shadow_res.parsed.model_dump()
                    field_agreements = {f: p_dict[f] == s_dict[f] for f in TRIAGE_FIELDS}
                    exact_agree = all(field_agreements.values())
            except Exception as exc:
                # Shadow errors are isolated and recorded; they must never crash primary traffic.
                shadow_error = f"{type(exc).__name__}: {exc}"

            await self.store.record_shadow_comparison(
                case_id=case_id,
                primary_run_id=primary_run_id,
                shadow_run_id=shadow_run_id,
                primary_provider=self.frontier_key,
                shadow_provider=self.local_key,
                exact_agree=exact_agree,
                field_agreements=field_agreements,
                latency_delta_ms=latency_delta_ms,
                cost_saved_usd=cost_saved_usd,
                shadow_error=shadow_error,
            )

    async def shutdown(self, timeout_s: float = 15.0) -> None:
        """Gracefully drain in-flight shadow tasks on application shutdown."""
        if not self._shadow_tasks:
            return
        pending = list(self._shadow_tasks)
        try:
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=timeout_s)
        except TimeoutError:
            for task in pending:
                if not task.done():
                    task.cancel()
