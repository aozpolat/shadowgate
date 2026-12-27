from typing import Literal

from pydantic import BaseModel, ConfigDict

Severity = Literal["low", "medium", "high", "critical"]
Category = Literal[
    "network",
    "auth",
    "database",
    "memory_oom",
    "ci_build",
    "concurrency",
    "config",
    "client_bug",
]
Component = Literal[
    "api_gateway",
    "auth_service",
    "database",
    "cache",
    "ci_pipeline",
    "mobile_client",
    "infra",
    "third_party",
]
Action = Literal["page_oncall", "create_ticket", "auto_retry", "ignore"]
Difficulty = Literal["easy", "medium", "hard"]

TRIAGE_SYSTEM_PROMPT = """You are a production incident triage engine.
Analyze the log and identify the TRUE ROOT CAUSE (not just top-level cascading symptoms).

Return ONLY a valid raw JSON object (no markdown fences, no commentary) with exactly these 4 keys:
- "severity": one of ["low", "medium", "high", "critical"]
- "category": one of ["network", "auth", "database", "memory_oom", "ci_build", "concurrency", "config", "client_bug"]
- "component": one of ["api_gateway", "auth_service", "database", "cache", "ci_pipeline", "mobile_client", "infra", "third_party"]
- "action": one of ["page_oncall", "create_ticket", "auto_retry", "ignore"]

Classification rules:
1. Root cause component boundaries:
   - "database": Backend/server databases only (PostgreSQL, MySQL, PgBouncer, etc.).
   - "mobile_client": iOS/Android app code, UI threads, and on-device storage (SQLite, CoreData, Realm).
   - "third_party": External vendor SDKs, external SaaS APIs/registries (e.g. Stripe, npm), or injected jailbreak binaries (e.g. CydiaSubstrate).
   - "api_gateway": Gateway/ingress/Envoy/Nginx routing or timeout configuration errors; if gateway only relays a downstream 500/502 caused by DB pool exhaustion or Redis OOM, attribute component to "database" or "cache".
   - "infra": Kubernetes pods/nodes/workers (e.g. OOMKilled container), cluster orchestration, or Helm/Terraform platform checks.
2. Category precedence (resolve overlaps deterministically):
   - "concurrency" beats "database" for DB deadlocks (40P01) and beats "client_bug" for ANR/watchdog lock deadlocks (0x8badf00d).
   - "memory_oom" beats "auth"/"database" when root cause is OOMKilled, OutOfMemoryError, or Redis maxmemory OOM.
   - "network" and "auth" beat "ci_build" when a CI job fails due to external registry 503/timeout or expired API credentials (401). Reserve "ci_build" for compilation, code-signing/provisioning, or CI simulator/runner failures.
   - "config" beats "auth" when an auth failure is caused by a bad deployment/ConfigMap/keystore mismatch (missing JWK kid), whereas an expired credential/token is "auth".
3. Action & severity SLA:
   - "page_oncall" + "critical": Active prod outage, auth/checkout/payment failure, or live mobile crash with crash_rate >= 1% / widespread cold-start crash (still page_oncall even when component is "third_party" so on-call can trigger kill-switch/rollback).
   - "create_ticket" + "high": Reproducible severe error blocking main/release CI, expired CI deploy secret, DB deadlock, mobile ANR/watchdog deadlock, or high-impact non-outage bug.
   - "create_ticket" + "medium": Localized low-rate client crash (<1%) or non-critical internal config/endpoint error needing a fix.
   - "auto_retry" + "medium": Transient recoverable failure (upstream 503, 429 with Retry-After, known flaky CI simulator/runner blip) on retryable/non-blocking workloads.
   - "ignore" + "low": Expected single-request client 401/4xx, staging dry-run deprecation warning (prod_impact=NONE), or single-device unsupported/jailbroken crash.

Examples:
Log: ALERT prod-ingress path=/v1/orders TLS certificate expired 12m ago; 100% of prod checkout traffic failing SSL handshake.
JSON: {"severity":"critical","category":"config","component":"api_gateway","action":"page_oncall"}

Log: CI branch=main: pytest failed in tests/test_invoice_pdf.py (AssertionError: expected EUR got USD); main branch build red.
JSON: {"severity":"high","category":"ci_build","component":"ci_pipeline","action":"create_ticket"}

Log: WARN sms-worker upstream=https://api.twilio.com/v1/messages status=503 transient outage; moved to retry queue (retryable=true, non-blocking).
JSON: {"severity":"medium","category":"network","component":"third_party","action":"auto_retry"}

Log: INFO api-gateway req_id=x12 path=/v1/search status=400 msg="Invalid query param page=-1 (single malformed client request, prod_impact=NONE)".
JSON: {"severity":"low","category":"client_bug","component":"api_gateway","action":"ignore"}"""


class TriageResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Severity
    category: Category
    component: Component
    action: Action


class ProviderMetrics(BaseModel):
    provider: str
    model: str
    ttft_ms: float | None = None
    ttfc_ms: float | None = None
    decode_ms: float | None = None
    total_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    tokens_per_sec: float | None = None
    cost_usd: float = 0.0


class InferenceResult(BaseModel):
    raw_content: str = ""
    reasoning: str = ""
    parsed: TriageResult | None = None
    parse_error: str | None = None
    metrics: ProviderMetrics
    error: str | None = None
