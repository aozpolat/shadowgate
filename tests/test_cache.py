import asyncio
import tempfile
import unittest
from pathlib import Path

from shadowgate.cache import MemoryCache, build_cache_key, normalize_log
from shadowgate.router import InferenceRouter
from shadowgate.schemas import TriageResult
from shadowgate.storage import TelemetryStore
from tests.test_router import FakeProvider


class BrokenCache:
    async def get(self, key: str) -> TriageResult | None:
        raise ConnectionError("Redis unreachable")

    async def set(self, key: str, value: TriageResult, ttl_s: int = 300) -> None:
        raise ConnectionError("Redis unreachable")

    async def close(self) -> None:
        return None


class CacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = TelemetryStore(Path(self._tmp.name) / "cache_test.db")
        self.store.init_db()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_normalize_collapses_volatile_noise_but_preserves_semantic_metrics(self) -> None:
        log_a = (
            "2026-12-21T18:41:00Z ERROR api-gateway req_id=c9912 status=500 "
            "pod=orders-worker-7c9d4f8b9-x2k9p dial tcp 10.0.4.18:6432 0x104a8c310"
        )
        log_b = (
            "2026-12-23T09:12:44Z ERROR api-gateway req_id=ff881 status=500 "
            "pod=orders-worker-9a1b2c3d4-q7m2n dial tcp 10.0.9.42:6432 0x109ff1024"
        )
        self.assertEqual(build_cache_key(log_a, "hybrid"), build_cache_key(log_b, "hybrid"))

        # CRITICAL SAFETY CHECK: different crash_rate MUST NOT collide!
        low_crash = "Firebase Crashlytics - iOS | crash_rate=0.08% | events=182"
        high_crash = "Firebase Crashlytics - iOS | crash_rate=2.90% | events=14200"
        self.assertNotEqual(build_cache_key(low_crash, "hybrid"), build_cache_key(high_crash, "hybrid"))

        # Preserve Apple watchdog code 0x000000008badf00d while normalizing stack pointer 0x103c12a08.
        watchdog = normalize_log("Exception Codes: 0x000000008badf00d frame 0x103c12a08")
        self.assertIn("0x000000008badf00d", watchdog)
        self.assertIn("<HEX>", watchdog)

    async def test_router_cache_hit_and_negative_cache_protection(self) -> None:
        triage = TriageResult(
            severity="high", category="ci_build", component="ci_pipeline", action="create_ticket"
        )
        local = FakeProvider("local_nothink", parsed=triage)
        frontier = FakeProvider("gemini", parsed=triage, cost_usd=0.0001)
        cache = MemoryCache()
        router = InferenceRouter({"local_nothink": local, "gemini": frontier}, self.store, cache=cache)

        log_1 = "2026-12-21T10:00:00Z xcodebuild Run #101 ARCHIVE FAILED"
        log_2 = "2026-12-23T11:30:00Z xcodebuild Run #299 ARCHIVE FAILED"

        out1 = await router.route(log_1, policy="hybrid")
        out2 = await router.route(log_2, policy="hybrid")

        self.assertFalse(out1.cache_hit)
        self.assertTrue(out2.cache_hit)
        self.assertEqual(out2.served_by, "cache")
        self.assertEqual(out2.result.parsed, triage)
        self.assertEqual(local.calls, 1)  # 2nd call never hit LLM!
        self.assertEqual(router.cache_hits, 1)
        self.assertEqual(router.cache_misses, 1)

        # Errors must never be cached.
        bad_local = FakeProvider("local_nothink", parsed=None, error="HTTP 500")
        bad_router = InferenceRouter({"local_nothink": bad_local}, self.store, cache=MemoryCache())
        await bad_router.route("transient failure", policy="local_only")
        await bad_router.route("transient failure", policy="local_only")
        self.assertEqual(bad_local.calls, 2)

    async def test_cache_ttl_eviction_and_fail_open_on_redis_outage(self) -> None:
        triage = TriageResult(severity="low", category="auth", component="auth_service", action="ignore")
        cache = MemoryCache(max_entries=1)
        await cache.set("k1", triage, ttl_s=1)
        await cache.set("k2", triage, ttl_s=1)
        self.assertIsNone(await cache.get("k1"))  # evicted by max_entries=1
        self.assertEqual(await cache.get("k2"), triage)

        # Broken Redis cache must fail-open cleanly without breaking inference.
        local = FakeProvider("local_nothink", parsed=triage)
        router = InferenceRouter({"local_nothink": local}, self.store, cache=BrokenCache())
        out = await router.route("401 JWT expired", policy="local_only")
        self.assertFalse(out.cache_hit)
        self.assertEqual(out.result.parsed, triage)
        self.assertEqual(local.calls, 1)

    async def test_singleflight_coalesces_concurrent_cache_stampede(self) -> None:
        triage = TriageResult(
            severity="critical", category="memory_oom", component="infra", action="page_oncall"
        )
        storm_logs = [
            f"2026-12-23T21:55:0{i}Z pod=orders-worker-7c9d4f8b9-x2k{i}p req_id=r{i}00 OOMKilled"
            for i in range(5)
        ]

        # Without singleflight: all 5 miss cache simultaneously -> 5 LLM calls (stampede!).
        local_no_sf = FakeProvider("local_nothink", parsed=triage, delay_s=0.12)
        router_no_sf = InferenceRouter(
            {"local_nothink": local_no_sf},
            self.store,
            cache=MemoryCache(),
            enable_singleflight=False,
        )
        await asyncio.gather(*(router_no_sf.route(log, policy="local_only") for log in storm_logs))
        self.assertEqual(local_no_sf.calls, 5)

        # With singleflight: 1 leader calls LLM, 4 followers coalesce onto the same result!
        local_sf = FakeProvider("local_nothink", parsed=triage, delay_s=0.12)
        router_sf = InferenceRouter(
            {"local_nothink": local_sf},
            self.store,
            cache=MemoryCache(),
            enable_singleflight=True,
        )
        outcomes = await asyncio.gather(*(router_sf.route(log, policy="local_only") for log in storm_logs))
        self.assertEqual(local_sf.calls, 1)
        self.assertEqual(router_sf.coalesced_hits, 4)
        self.assertEqual(sum(1 for o in outcomes if o.coalesced), 4)
        self.assertTrue(all(o.result.parsed == triage for o in outcomes))


if __name__ == "__main__":
    unittest.main()
