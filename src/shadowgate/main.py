from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from shadowgate.cache import build_cache_from_env
from shadowgate.providers import OpenAICompatibleProvider, build_default_providers
from shadowgate.router import InferenceRouter, RoutingPolicy
from shadowgate.schemas import InferenceResult
from shadowgate.storage import TelemetryStore


class InferRequest(BaseModel):
    log: str = Field(..., min_length=1, description="Raw incident, CI/CD, or Crashlytics log")
    policy: RoutingPolicy | None = Field(
        default=None,
        description="Routing policy: frontier_only, local_only, shadow, or hybrid",
    )
    provider: str | None = Field(
        default=None,
        description="Optional explicit provider override (e.g., local_nothink, local_think, gemini)",
    )
    case_id: str | None = Field(default=None, description="Optional dataset case ID for eval tracking")


class InferResponse(BaseModel):
    run_id: int
    served_by: str
    policy: str
    reason: str
    shadow_scheduled: bool = False
    shadow_dropped: bool = False
    fallback_triggered: bool = False
    overflow_triggered: bool = False
    cache_hit: bool = False
    coalesced: bool = False
    result: InferenceResult


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_path = os.getenv("SHADOWGATE_DB_PATH", "shadowgate.db")
    max_shadows = int(os.getenv("SHADOWGATE_MAX_SHADOWS", "2"))
    max_local_raw = os.getenv("SHADOWGATE_MAX_LOCAL_INFLIGHT", "3").strip()
    max_local_inflight = int(max_local_raw) if max_local_raw and int(max_local_raw) > 0 else None
    cache_ttl_s = int(os.getenv("SHADOWGATE_CACHE_TTL_S", "300"))
    store = TelemetryStore(db_path=db_path)
    store.init_db()
    cache = build_cache_from_env()

    # Single shared AsyncClient keeps TCP/TLS connections pooled across requests.
    async with httpx.AsyncClient(timeout=60.0) as client:
        providers = build_default_providers(client=client)
        router = InferenceRouter(
            providers=providers,
            store=store,
            max_concurrent_shadows=max_shadows,
            max_local_inflight=max_local_inflight,
            cache=cache,
            cache_ttl_s=cache_ttl_s,
        )
        app.state.store = store
        app.state.providers = providers
        app.state.router = router
        try:
            yield
        finally:
            await router.shutdown()
            await cache.close()


app = FastAPI(title="Shadowgate Inference Gateway", version="0.2.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    providers: dict[str, OpenAICompatibleProvider] = app.state.providers
    return {"status": "ok", "providers": list(providers.keys())}


@app.post("/v1/infer", response_model=InferResponse)
async def infer(req: InferRequest) -> InferResponse:
    providers: dict[str, OpenAICompatibleProvider] = app.state.providers
    store: TelemetryStore = app.state.store
    router: InferenceRouter = app.state.router

    if req.provider is not None and req.policy is None:
        provider = providers.get(req.provider)
        if provider is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown provider '{req.provider}'. Available: {list(providers.keys())}",
            )
        result = await provider.infer(req.log)
        run_id = await store.record(result, case_id=req.case_id)
        return InferResponse(
            run_id=run_id,
            served_by=req.provider,
            policy="explicit_provider",
            reason="explicit_provider_override",
            result=result,
        )

    policy: RoutingPolicy = req.policy or "local_only"
    try:
        outcome = await router.route(req.log, policy=policy, case_id=req.case_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return InferResponse(
        run_id=outcome.run_id,
        served_by=outcome.served_by,
        policy=outcome.policy,
        reason=outcome.reason,
        shadow_scheduled=outcome.shadow_scheduled,
        shadow_dropped=outcome.shadow_dropped,
        fallback_triggered=outcome.fallback_triggered,
        overflow_triggered=outcome.overflow_triggered,
        cache_hit=outcome.cache_hit,
        coalesced=outcome.coalesced,
        result=outcome.result,
    )


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    store: TelemetryStore = app.state.store
    router: InferenceRouter = app.state.router
    total_lookups = router.cache_hits + router.cache_misses
    hit_rate = round(router.cache_hits / total_lookups, 4) if total_lookups else 0.0
    return {
        "by_provider": await store.summary(),
        "cache": {
            "hits": router.cache_hits,
            "misses": router.cache_misses,
            "hit_rate": hit_rate,
            "coalesced_hits": router.coalesced_hits,
        },
        "router": {
            "local_inflight": router.local_inflight,
            "overflow_routed": router.overflow_routed,
        },
    }


@app.get("/metrics/shadow")
async def shadow_metrics() -> dict[str, Any]:
    store: TelemetryStore = app.state.store
    router: InferenceRouter = app.state.router
    summary = await store.shadow_summary()
    return {
        **summary,
        "in_flight_shadows": router.in_flight_shadows,
        "dropped_shadows": router.dropped_shadows,
    }
