from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shadowgate.schemas import InferenceResult

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inference_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    case_id TEXT,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    ttft_ms REAL,
    ttfc_ms REAL,
    decode_ms REAL,
    total_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    tokens_per_sec REAL,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    json_valid INTEGER NOT NULL DEFAULT 0,
    parsed_json TEXT,
    raw_content TEXT NOT NULL DEFAULT '',
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_inference_runs_provider ON inference_runs(provider);
CREATE INDEX IF NOT EXISTS idx_inference_runs_case_id ON inference_runs(case_id);

CREATE TABLE IF NOT EXISTS shadow_comparisons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    case_id TEXT,
    primary_run_id INTEGER NOT NULL,
    shadow_run_id INTEGER,
    primary_provider TEXT NOT NULL,
    shadow_provider TEXT NOT NULL,
    exact_agree INTEGER NOT NULL DEFAULT 0,
    severity_agree INTEGER NOT NULL DEFAULT 0,
    category_agree INTEGER NOT NULL DEFAULT 0,
    component_agree INTEGER NOT NULL DEFAULT 0,
    action_agree INTEGER NOT NULL DEFAULT 0,
    latency_delta_ms REAL,
    cost_saved_usd REAL NOT NULL DEFAULT 0.0,
    shadow_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_shadow_comparisons_case_id ON shadow_comparisons(case_id);
"""


class TelemetryStore:
    """SQLite telemetry store with explicit async/blocking isolation via asyncio.to_thread."""

    def __init__(self, db_path: str | Path = "shadowgate.db") -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def _insert_sync(self, result: InferenceResult, case_id: str | None) -> int:
        m = result.metrics
        parsed_json = result.parsed.model_dump_json() if result.parsed else None
        json_valid = 1 if (result.parsed is not None and result.error is None) else 0
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO inference_runs (
                    created_at, case_id, provider, model,
                    ttft_ms, ttfc_ms, decode_ms, total_ms,
                    prompt_tokens, completion_tokens, cached_tokens,
                    tokens_per_sec, cost_usd, json_valid,
                    parsed_json, raw_content, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    case_id,
                    m.provider,
                    m.model,
                    m.ttft_ms,
                    m.ttfc_ms,
                    m.decode_ms,
                    m.total_ms,
                    m.prompt_tokens,
                    m.completion_tokens,
                    m.cached_tokens,
                    m.tokens_per_sec,
                    m.cost_usd,
                    json_valid,
                    parsed_json,
                    result.raw_content,
                    result.error or result.parse_error,
                ),
            )
            return int(cur.lastrowid)

    def _summary_sync(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    provider,
                    model,
                    COUNT(*) AS requests,
                    SUM(json_valid) AS valid_json_count,
                    ROUND(AVG(ttft_ms), 2) AS avg_ttft_ms,
                    ROUND(AVG(ttfc_ms), 2) AS avg_ttfc_ms,
                    ROUND(AVG(total_ms), 2) AS avg_total_ms,
                    ROUND(AVG(tokens_per_sec), 1) AS avg_tok_per_sec,
                    ROUND(SUM(cost_usd), 6) AS total_cost_usd
                FROM inference_runs
                GROUP BY provider, model
                ORDER BY provider
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def _insert_shadow_sync(
        self,
        *,
        case_id: str | None,
        primary_run_id: int,
        shadow_run_id: int | None,
        primary_provider: str,
        shadow_provider: str,
        exact_agree: bool,
        field_agreements: dict[str, bool],
        latency_delta_ms: float | None,
        cost_saved_usd: float,
        shadow_error: str | None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO shadow_comparisons (
                    created_at, case_id, primary_run_id, shadow_run_id,
                    primary_provider, shadow_provider,
                    exact_agree, severity_agree, category_agree, component_agree, action_agree,
                    latency_delta_ms, cost_saved_usd, shadow_error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    case_id,
                    primary_run_id,
                    shadow_run_id,
                    primary_provider,
                    shadow_provider,
                    int(exact_agree),
                    int(field_agreements.get("severity", False)),
                    int(field_agreements.get("category", False)),
                    int(field_agreements.get("component", False)),
                    int(field_agreements.get("action", False)),
                    round(latency_delta_ms, 2) if latency_delta_ms is not None else None,
                    round(cost_saved_usd, 6),
                    shadow_error,
                ),
            )
            return int(cur.lastrowid)

    def _shadow_summary_sync(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS comparisons,
                    SUM(CASE WHEN shadow_error IS NOT NULL THEN 1 ELSE 0 END) AS shadow_errors,
                    ROUND(AVG(exact_agree), 4) AS exact_agree_rate,
                    ROUND(AVG(severity_agree), 4) AS severity_agree_rate,
                    ROUND(AVG(category_agree), 4) AS category_agree_rate,
                    ROUND(AVG(component_agree), 4) AS component_agree_rate,
                    ROUND(AVG(action_agree), 4) AS action_agree_rate,
                    ROUND(AVG(latency_delta_ms), 2) AS avg_latency_delta_ms,
                    ROUND(SUM(cost_saved_usd), 6) AS total_potential_cost_saved_usd
                FROM shadow_comparisons
                """
            ).fetchone()
            return dict(row) if row else {"comparisons": 0}

    async def record(self, result: InferenceResult, case_id: str | None = None) -> int:
        # Never block the FastAPI event loop with synchronous SQLite disk I/O.
        return await asyncio.to_thread(self._insert_sync, result, case_id)

    async def summary(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._summary_sync)

    async def record_shadow_comparison(
        self,
        *,
        case_id: str | None,
        primary_run_id: int,
        shadow_run_id: int | None,
        primary_provider: str,
        shadow_provider: str,
        exact_agree: bool,
        field_agreements: dict[str, bool],
        latency_delta_ms: float | None,
        cost_saved_usd: float,
        shadow_error: str | None = None,
    ) -> int:
        return await asyncio.to_thread(
            self._insert_shadow_sync,
            case_id=case_id,
            primary_run_id=primary_run_id,
            shadow_run_id=shadow_run_id,
            primary_provider=primary_provider,
            shadow_provider=shadow_provider,
            exact_agree=exact_agree,
            field_agreements=field_agreements,
            latency_delta_ms=latency_delta_ms,
            cost_saved_usd=cost_saved_usd,
            shadow_error=shadow_error,
        )

    async def shadow_summary(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._shadow_summary_sync)
