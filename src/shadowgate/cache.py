from __future__ import annotations

import hashlib
import os
import re
import time
from collections import OrderedDict
from typing import Protocol

from shadowgate.schemas import TriageResult

# Volatile identity/time patterns that change across identical incident occurrences.
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_VOLATILE_KV_RE = re.compile(
    r"\b(req_id|request_id|job_id|trace_id|batch_id|user_id|pid|tid|udid)=[^\s,;\"']+",
    re.IGNORECASE,
)
_RUN_COMMIT_RE = re.compile(r"\b(Run #\d+|Commit:\s*[0-9a-fA-F]{6,40})\b")
_K8S_POD_RE = re.compile(r"\b([a-z][a-z0-9-]+)-[a-f0-9]{8,10}-[a-z0-9]{5}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
# Preserve well-known Apple/OS exception codes (watchdog/Jetsam) while normalizing stack addresses.
_PRESERVED_HEX = {"8badf00d", "dead10cc", "baadca11", "bad22222"}
_HEX_ADDR_RE = re.compile(r"\b0x([0-9a-fA-F]{6,16})\b")
_WHITESPACE_RE = re.compile(r"\s+")


def _replace_hex(match: re.Match[str]) -> str:
    digits = match.group(1).lower().lstrip("0")
    if digits in _PRESERVED_HEX:
        return match.group(0)
    return "<HEX>"


def normalize_log(log_text: str) -> str:
    """Strip volatile IDs/timestamps/addresses while preserving semantic metrics (rates, codes, ports)."""
    text = _ISO_TS_RE.sub("<TS>", log_text)
    text = _UUID_RE.sub("<UUID>", text)
    text = _VOLATILE_KV_RE.sub(lambda m: f"{m.group(1).lower()}=<ID>", text)
    text = _RUN_COMMIT_RE.sub("<RUN_META>", text)
    text = _K8S_POD_RE.sub(r"\1-<POD>", text)
    text = _IPV4_RE.sub("<IP>", text)
    text = _HEX_ADDR_RE.sub(_replace_hex, text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def build_cache_key(log_text: str, policy: str) -> str:
    normalized = normalize_log(log_text)
    digest = hashlib.sha256(f"{policy}\n{normalized}".encode("utf-8")).hexdigest()[:32]
    return f"shadowgate:v1:{policy}:{digest}"


class CacheBackend(Protocol):
    async def get(self, key: str) -> TriageResult | None: ...
    async def set(self, key: str, value: TriageResult, ttl_s: int = 300) -> None: ...
    async def close(self) -> None: ...


class MemoryCache:
    """Bounded LRU + TTL in-memory cache with zero external dependencies."""

    def __init__(self, max_entries: int = 2048) -> None:
        self.max_entries = max_entries
        self._store: OrderedDict[str, tuple[float, str]] = OrderedDict()

    async def get(self, key: str) -> TriageResult | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, payload = item
        if time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return TriageResult.model_validate_json(payload)

    async def set(self, key: str, value: TriageResult, ttl_s: int = 300) -> None:
        self._store[key] = (time.monotonic() + ttl_s, value.model_dump_json())
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    async def close(self) -> None:
        self._store.clear()


class RedisCache:
    """Fail-open async Redis cache backend (activates only when REDIS_URL is configured)."""

    def __init__(self, redis_url: str, socket_timeout_s: float = 1.0) -> None:
        import redis.asyncio as aioredis  # type: ignore[import-not-found]

        self._client = aioredis.from_url(
            redis_url,
            decode_responses=True,
            socket_timeout=socket_timeout_s,
            socket_connect_timeout=socket_timeout_s,
        )

    async def get(self, key: str) -> TriageResult | None:
        try:
            payload = await self._client.get(key)
            if not payload:
                return None
            return TriageResult.model_validate_json(payload)
        except Exception:
            return None

    async def set(self, key: str, value: TriageResult, ttl_s: int = 300) -> None:
        try:
            await self._client.setex(key, ttl_s, value.model_dump_json())
        except Exception:
            return None

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except Exception:
            return None


def build_cache_from_env() -> CacheBackend:
    redis_url = os.getenv("REDIS_URL", "").strip()
    if redis_url:
        try:
            return RedisCache(redis_url)
        except ImportError:
            pass
    return MemoryCache()
