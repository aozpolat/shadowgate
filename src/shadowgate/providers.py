from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from dotenv import load_dotenv
from pydantic import ValidationError

from shadowgate.schemas import (
    TRIAGE_SYSTEM_PROMPT,
    InferenceResult,
    ProviderMetrics,
    TriageResult,
)

# Reference list pricing in USD per 1M tokens: (input_per_1m, output_per_1m).
# Local models cost $0 in API fees; cloud models use list rates for fair cost modeling.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    model: str
    api_key: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float | None = None
    timeout_s: float = 60.0


class OpenAICompatibleProvider:
    """Async SSE streaming client for any OpenAI-compatible /chat/completions server."""

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._external_client = client

    async def infer(
        self,
        log_text: str,
        system_prompt: str = TRIAGE_SYSTEM_PROMPT,
    ) -> InferenceResult:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": log_text},
            ],
            **self.config.extra_body,
        }
        if self.config.top_p is not None:
            payload["top_p"] = self.config.top_p

        if self._external_client is not None:
            return await self._stream_request(self._external_client, url, headers, payload)

        async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
            return await self._stream_request(client, url, headers, payload)

    async def _stream_request(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> InferenceResult:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0

        t_start = time.perf_counter()
        t_first_token: float | None = None
        t_first_content: float | None = None

        try:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    total_ms = (time.perf_counter() - t_start) * 1000
                    return InferenceResult(
                        metrics=ProviderMetrics(
                            provider=self.config.name,
                            model=self.config.model,
                            total_ms=round(total_ms, 2),
                        ),
                        error=f"HTTP {resp.status_code}: {body[:400]}",
                    )

                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue

                    chunk = json.loads(data_str)

                    usage = chunk.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens") or prompt_tokens
                        completion_tokens = usage.get("completion_tokens") or completion_tokens
                        details = usage.get("prompt_tokens_details") or {}
                        cached_tokens = details.get("cached_tokens") or cached_tokens

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    content_piece = delta.get("content") or ""
                    reasoning_piece = (
                        delta.get("reasoning")
                        or delta.get("reasoning_content")
                        or ""
                    )

                    now = time.perf_counter()
                    if (content_piece or reasoning_piece) and t_first_token is None:
                        t_first_token = now
                    if content_piece and t_first_content is None:
                        t_first_content = now

                    if content_piece:
                        content_parts.append(content_piece)
                    if reasoning_piece:
                        reasoning_parts.append(reasoning_piece)

        except Exception as exc:
            total_ms = (time.perf_counter() - t_start) * 1000
            return InferenceResult(
                metrics=ProviderMetrics(
                    provider=self.config.name,
                    model=self.config.model,
                    total_ms=round(total_ms, 2),
                ),
                error=f"{type(exc).__name__}: {exc}",
            )

        t_end = time.perf_counter()
        total_ms = (t_end - t_start) * 1000
        ttft_ms = (t_first_token - t_start) * 1000 if t_first_token is not None else None
        ttfc_ms = (t_first_content - t_start) * 1000 if t_first_content is not None else None
        decode_ms = (t_end - t_first_token) * 1000 if t_first_token is not None else None

        tokens_per_sec: float | None = None
        if decode_ms and decode_ms > 0 and completion_tokens > 0:
            tokens_per_sec = round(completion_tokens / (decode_ms / 1000), 1)

        raw_content = "".join(content_parts).strip()
        reasoning = "".join(reasoning_parts).strip()

        parsed: TriageResult | None = None
        parse_error: str | None = None
        try:
            parsed = TriageResult.model_validate_json(raw_content)
        except ValidationError as exc:
            parse_error = str(exc.errors()[0]["msg"])

        metrics = ProviderMetrics(
            provider=self.config.name,
            model=self.config.model,
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
            ttfc_ms=round(ttfc_ms, 2) if ttfc_ms is not None else None,
            decode_ms=round(decode_ms, 2) if decode_ms is not None else None,
            total_ms=round(total_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            tokens_per_sec=tokens_per_sec,
            cost_usd=round(estimate_cost_usd(self.config.model, prompt_tokens, completion_tokens), 6),
        )

        return InferenceResult(
            raw_content=raw_content,
            reasoning=reasoning,
            parsed=parsed,
            parse_error=parse_error,
            metrics=metrics,
        )


def build_default_providers(client: httpx.AsyncClient | None = None) -> dict[str, OpenAICompatibleProvider]:
    """Build configured local MLX and frontier Gemini providers from .env."""
    load_dotenv()
    local_base_url = os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1")
    local_model = os.getenv("LOCAL_MODEL", "mlx-community/Qwen3-8B-4bit")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()

    providers: dict[str, OpenAICompatibleProvider] = {
        "local_nothink": OpenAICompatibleProvider(
            ProviderConfig(
                name="local_nothink",
                base_url=local_base_url,
                model=local_model,
                max_tokens=256,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            ),
            client=client,
        ),
        "local_think": OpenAICompatibleProvider(
            ProviderConfig(
                name="local_think",
                base_url=local_base_url,
                model=local_model,
                max_tokens=2048,
                temperature=0.6,
                top_p=0.95,
                extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            ),
            client=client,
        ),
    }

    if gemini_api_key:
        providers["gemini"] = OpenAICompatibleProvider(
            ProviderConfig(
                name="gemini",
                base_url=GEMINI_OPENAI_BASE_URL,
                model=gemini_model,
                api_key=gemini_api_key,
                max_tokens=1024,
            ),
            client=client,
        )

    return providers
