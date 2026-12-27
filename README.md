# Shadowgate

**Hybrid LLM Inference, Shadow-Eval & Load-Testing Gateway** — built in async Python (`FastAPI`, `httpx` SSE, `Pydantic v2`, SQLite WAL) and benchmarked head-to-head on **Apple M4 Pro (`Qwen3-8B-4bit` via MLX)** vs. **Gemini SSE (`gemini-3.5-flash-lite`)** across **200 real-world incident logs** (20 dev + 180 unseen holdout) and live concurrency stress tests.

[![Live Interactive Studio](https://img.shields.io/badge/Live_Demo-Interactive_Studio-38bdf8?style=for-the-badge)](https://aozpolat.github.io/shadowgate/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async_SSE-009688?style=for-the-badge&logo=fastapi&logoColor=white)](src/shadowgate/main.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981?style=for-the-badge)](LICENSE)

> **Live Interactive Architecture & Benchmark Studio:** **[https://aozpolat.github.io/shadowgate/](https://aozpolat.github.io/shadowgate/)**
> Explore all 6 routing paths live in the browser (no install required), toggle simulated Frontier HTTP `429` outages & Shadow Mode, inspect production code patterns per pipeline stage, model monthly API bills, and review all 6 verified benchmark charts. *(Self-contained single file in [`web/index.html`](web/index.html) with zero external CDNs.)*

> **Scope Note:** Shadowgate is an **experimental reference implementation and benchmark lab** — not a drop-in production gateway or hosted product. It was built to measure real LLM serving tradeoffs (hybrid routing, shadow eval, alert-storm stampedes, Little's Law queueing, and local MLX batching) reproducibly on a single machine with raw numbers.

---

## Why Shadowgate Exists

Most "local vs. cloud LLM" benchmarks stop at single-prompt `tokens/sec`. Production breaks somewhere else:
- **Queueing latency** under concurrent bursts (Little's Law),
- **Cache stampedes** when 15 pods fire the same alert simultaneously,
- **Silent schema drift** or infinite reasoning loops on small local models,
- **Transient cloud `HTTP 429/503` outages** during traffic spikes.

Shadowgate measures these failure modes directly on a strict 4-field incident triage task (`severity`, `category`, `component`, `action`) spanning backend API, infrastructure/K8s, CI/CD, and Firebase Crashlytics logs.

---

## Architecture

```text
POST /v1/infer (FastAPI + pooled httpx.AsyncClient)
   │
   ▼
[1. Selective Normalize Cache] ── HIT (0.01ms, $0) ───────────────────────────┐
   │  strips timestamps, UUIDs, K8s pod hashes, stack hex pointers            │
   │  preserves SLA metrics (crash_rate, status=500, exit=137, 0x8badf00d)    │
   ▼  MISS                                                                    │
[2. Singleflight (asyncio.shield)] ── duplicate in-flight? ──► await leader   │
   │  leader only                                                             │
   ▼                                                                          │
[3. Hybrid Pre-Router + Cap=3 + Bidirectional Fallback]                       │
   ├─► Hard log (Crashlytics / 5xx upstream cascade / >=10 lines) ──► Frontier SSE
   ├─► Clean log & local_inflight < 3 ──────────────────────────────► Local MLX ($0)
   ├─► Clean log & local_inflight >= 3 (Queue Overflow) ────────────► Frontier SSE
   └─► Any local JSON error OR cloud 429/503 ───────────────────────► Fallback other side
   │                                                                          │
   ▼                                                                          ▼
[4. SQLite WAL (asyncio.to_thread) + Bounded Async Shadow Mode (Semaphore)] ◄─┘
```

---

## Verified Benchmark Results

All experiments were executed live on **Apple M4 Pro (24 GB Unified Memory, ~273 GB/s)** running `mlx-community/Qwen3-8B-4bit` (`mlx-lm 0.32.2`) + `gemini-3.5-flash-lite`. Every raw JSON result is committed in [`benchmark/`](benchmark/).

### 1. Accuracy, Reliability & Cost — 200 Logs (`20 Dev + 180 Unseen Holdout`)

Three domain-general routing rules were tuned strictly on the 20-case dev set and frozen before running **540 live calls** on 180 unseen holdout logs (100% unique normalized SHA-256 hashes).

| Policy | Exact Match (4/4) | Action Accuracy | Valid JSON | Local Share | API Cost vs. Frontier |
|---|---:|---:|---:|---:|---:|
| `frontier_only` | **84.0%** (168/200) | **98.0%** | 99.0% (198/200) | 0.0% | baseline |
| `hybrid` | **74.5%** (149/200) | **95.5%** | **100.0% (200/200)** | 60.0% | **-58.3%** (`-59.5%` holdout) |
| `local_only` | 65.5% (131/200) | 92.0% | 99.5% (199/200) | 100.0% | **-100%** ($0) |

- **Higher schema reliability than either backend alone:** Bidirectional fallback caught 1 local malformed JSON and 1 cloud `HTTP 503` — yielding **200/200 (100%) valid JSON** with zero user-facing errors.
- **Honest domain breakdown (180 holdout):** `backend_infra` (**Hybrid 90% > Frontier 86%**), `backend_api` (87% / 98%), `ci_cd` (77% / 93%), `mobile_crashlytics` (Local 34% / Hybrid 43% / Frontier 53% — *every* model frequently confused native `EXC_BAD_ACCESS` segfaults with `memory_oom`, though operational `action` accuracy remained 96–98%).

### 2. Concurrency, Stampede Protection & Batching

| Experiment | Setup | Baseline | Shadowgate Optimization | Measured Impact |
|---|---|---:|---:|---:|
| **4-Shot + KV Prefix Cache** | Dev 20, local 8B | 45% exact · 1.50s p50 | **60% exact · 1.22s p50** | **+15 pts & -19% latency** *(thinking mode: 27.4s p95 / 46.8s loop at `t=0`)* |
| **Alert Storm (Stampede)** | 30 reqs (6×5 copies), `c=15` | No cache: 30 GPU · 19.68s p95<br>Cache only: 20 GPU · 17.03s p95 | **Cache + Singleflight:** 6 GPU · **4.95s p95** | **-80% LLM calls · 5.2× RPS** (`1.16 → 6.05 req/s`) |
| **Queue Overflow (`cap=3`)** | 20 unique logs, `c=8`, cache OFF | `local_only`: 6.89s p50 · 7.68s p95 | **Hybrid + Overflow:** **1.19s p50 · 2.47s p95** | **-83% p50 · -68% p95 · 2.4× RPS** (`3.14 req/s`) |
| **MLX Decode Batching** | 20 unique logs, `c=8`, cache OFF | `dc=1, pc=1`: 1.09 rps · 7.81s p95 | `dc=8, pc=4`: **1.33 rps** · 8.94s p95 | **+22% RPS** *(capped by prefill-heavy ~900 in / 21 out ratio)* |

---

## When NOT to Use This

- **Low volume without privacy constraints:** At 5,000 logs/day, a $0.10/1M-token cloud API costs ~$5–10/month — don't manage local GPUs.
- **Strict zero-cloud privacy (regulated PII / HIPAA):** A *public-cloud* Hybrid still routes ~40% of traffic externally. For strict zero-egress privacy, use `local_only`, an all-VPC two-tier self-hosted setup (e.g., 8B + 70B), an enterprise Zero-Data-Retention VPC endpoint, or add a PII classifier to pin sensitive logs locally.
- **Where Shadowgate Hybrid shines:** High-volume or mid/flagship API tiers, bursty alert storms, resilience against cloud `429/503` outages, predictable tail latency, and data-driven **Shadow Mode** migrations from frontier APIs to open-weight models.

---

## Quickstart

### 1. Install dependencies (Python 3.12+ & [`uv`](https://docs.astral.sh/uv/))

```bash
uv sync
cp .env.example .env
# Optional: add GEMINI_API_KEY in .env (not required for local_only)
```

### 2. Start the local MLX server (Apple Silicon)

`mlx-lm` is installed via `uv tool` so `pyproject.toml` stays hardware-agnostic — on Linux CUDA, swap in vLLM or SGLang with the same OpenAI-compatible base URL.

```bash
uv tool install mlx-lm
mlx_lm.server \
  --model mlx-community/Qwen3-8B-4bit \
  --host 127.0.0.1 --port 8080 \
  --decode-concurrency 8 --prompt-concurrency 4
```

### 3. Run the Shadowgate gateway

```bash
uv run uvicorn shadowgate.main:app --host 127.0.0.1 --port 8000
```

Send a triage request (`policy`: `hybrid` | `local_only` | `frontier_only` | `shadow`):

```bash
curl -s http://127.0.0.1:8000/v1/infer \
  -H "Content-Type: application/json" \
  -d '{
    "policy": "hybrid",
    "log": "Kubernetes Event | pod=orders-worker-7c9d4f8b9-x2k9p\n2026-12-21T11:02:10Z Reason: OOMKilled | Exit Code: 137 | Restarts: 14 in 10m"
  }' | python3 -m json.tool
```

Inspect live latency, cache/singleflight, overflow, and shadow agreement metrics:

```bash
curl -s http://127.0.0.1:8000/metrics | python3 -m json.tool
curl -s http://127.0.0.1:8000/metrics/shadow | python3 -m json.tool
```

### 4. Run tests & reproducible benchmarks

```bash
# Unit test suite (14 tests: normalize cache, singleflight, routing, overflow, bidirectional fallback, evaluator)
uv run python -m unittest discover -s tests -v

# Re-run 180-case unseen holdout policy benchmark
uv run python benchmark/run_policy_eval.py --dataset benchmark/dataset_holdout.jsonl --policies local_only hybrid frontier_only

# Concurrency queueing curve & Alert Storm benchmarks
uv run python benchmark/run_load.py --policy local_only --concurrency 1 4 8 15
uv run python benchmark/run_storm.py
```

---

## Repository Layout

```text
src/shadowgate/
  main.py          # FastAPI gateway, lifespan httpx pool, /v1/infer, /metrics, /metrics/shadow
  providers.py     # Async OpenAI-compatible SSE client measuring TTFT, TTFC, decode_ms, tok/s, USD
  router.py        # Policies (frontier_only, local_only, shadow, hybrid), Singleflight, cap=3 overflow, fallback
  cache.py         # Selective log normalizer (SHA-256), LRU/TTL MemoryCache, fail-open RedisCache
  schemas.py       # Strict Pydantic v2 TriageOutput (extra="forbid") + telemetry models
  storage.py       # SQLite WAL + busy_timeout isolated from event loop via asyncio.to_thread()
  evaluator.py     # Deterministic 4-field exact/partial scorer
benchmark/         # 20 dev + 180 unique holdout JSONL datasets, load/storm runners, raw JSON results
tests/             # 14 unit tests covering cache normalization, routing, overflow, fallback, evaluator
web/index.html     # Self-contained interactive 2D pipeline X-Ray, cost simulator & 6 benchmark charts
.github/workflows/ # Automated GitHub Pages deployment for web/
```

## License

[MIT](LICENSE)
