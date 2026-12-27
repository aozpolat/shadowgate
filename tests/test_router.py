import asyncio
import tempfile
import time
import unittest
from pathlib import Path

from shadowgate.router import InferenceRouter, classify_hybrid_target
from shadowgate.schemas import InferenceResult, ProviderMetrics, TriageResult
from shadowgate.storage import TelemetryStore


class FakeProvider:
    def __init__(
        self,
        name: str,
        parsed: TriageResult | None = None,
        *,
        delay_s: float = 0.0,
        cost_usd: float = 0.0,
        error: str | None = None,
        parse_error: str | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self.name = name
        self.parsed = parsed
        self.delay_s = delay_s
        self.cost_usd = cost_usd
        self.error = error
        self.parse_error = parse_error
        self.raise_exc = raise_exc
        self.calls = 0

    async def infer(self, log_text: str) -> InferenceResult:
        self.calls += 1
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.raise_exc is not None:
            raise self.raise_exc
        return InferenceResult(
            raw_content=self.parsed.model_dump_json() if self.parsed else "bad",
            parsed=self.parsed,
            parse_error=self.parse_error,
            error=self.error,
            metrics=ProviderMetrics(
                provider=self.name,
                model=f"{self.name}-model",
                ttft_ms=50.0,
                ttfc_ms=50.0,
                total_ms=round(self.delay_s * 1000, 2) or 100.0,
                cost_usd=self.cost_usd,
            ),
        )


class RouterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test.db"
        self.store = TelemetryStore(self.db_path)
        self.store.init_db()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_shadow_is_non_blocking_and_records_agreement(self) -> None:
        triage_ok = TriageResult(
            severity="critical", category="database", component="database", action="page_oncall"
        )
        triage_diff = TriageResult(
            severity="high", category="database", component="database", action="create_ticket"
        )
        frontier = FakeProvider("gemini", parsed=triage_ok, delay_s=0.02, cost_usd=0.00012)
        local = FakeProvider("local_nothink", parsed=triage_diff, delay_s=0.25, cost_usd=0.0)
        router = InferenceRouter({"gemini": frontier, "local_nothink": local}, self.store)

        t0 = time.perf_counter()
        outcome = await router.route("db pool exhausted", policy="shadow", case_id="case_015")
        elapsed = time.perf_counter() - t0

        # Primary must return immediately without waiting for the 250ms shadow.
        self.assertLess(elapsed, 0.15)
        self.assertEqual(outcome.served_by, "gemini")
        self.assertTrue(outcome.shadow_scheduled)
        self.assertFalse(outcome.shadow_dropped)

        await router.shutdown()
        summary = await self.store.shadow_summary()
        self.assertEqual(summary["comparisons"], 1)
        self.assertEqual(summary["exact_agree_rate"], 0.0)
        self.assertEqual(summary["category_agree_rate"], 1.0)
        self.assertEqual(summary["component_agree_rate"], 1.0)
        self.assertEqual(summary["action_agree_rate"], 0.0)
        self.assertAlmostEqual(summary["total_potential_cost_saved_usd"], 0.00012, places=6)

    async def test_shadow_backpressure_drops_when_semaphore_full(self) -> None:
        triage = TriageResult(severity="low", category="auth", component="auth_service", action="ignore")
        frontier = FakeProvider("gemini", parsed=triage, delay_s=0.01)
        local = FakeProvider("local_nothink", parsed=triage, delay_s=0.30)
        router = InferenceRouter(
            {"gemini": frontier, "local_nothink": local},
            self.store,
            max_concurrent_shadows=1,
        )

        out1 = await router.route("log 1", policy="shadow")
        await asyncio.sleep(0.02)  # let shadow #1 acquire the semaphore
        out2 = await router.route("log 2", policy="shadow")

        self.assertTrue(out1.shadow_scheduled)
        self.assertFalse(out2.shadow_scheduled)
        self.assertTrue(out2.shadow_dropped)
        self.assertEqual(router.dropped_shadows, 1)

        await router.shutdown()
        self.assertEqual(local.calls, 1)

    async def test_shadow_exception_is_isolated_from_primary(self) -> None:
        triage = TriageResult(severity="low", category="auth", component="auth_service", action="ignore")
        frontier = FakeProvider("gemini", parsed=triage)
        local = FakeProvider("local_nothink", raise_exc=RuntimeError("MLX crashed"))
        router = InferenceRouter({"gemini": frontier, "local_nothink": local}, self.store)

        outcome = await router.route("log", policy="shadow")
        self.assertEqual(outcome.served_by, "gemini")
        self.assertIsNone(outcome.result.error)

        await router.shutdown()
        summary = await self.store.shadow_summary()
        self.assertEqual(summary["comparisons"], 1)
        self.assertEqual(summary["shadow_errors"], 1)

    async def test_hybrid_falls_back_to_frontier_on_invalid_json(self) -> None:
        triage = TriageResult(severity="high", category="ci_build", component="ci_pipeline", action="create_ticket")
        frontier = FakeProvider("gemini", parsed=triage, cost_usd=0.0001)
        local = FakeProvider("local_nothink", parsed=None, parse_error="Invalid JSON")
        router = InferenceRouter({"gemini": frontier, "local_nothink": local}, self.store)

        outcome = await router.route("xcode build failed", policy="hybrid")
        self.assertEqual(outcome.served_by, "gemini")
        self.assertTrue(outcome.fallback_triggered)
        self.assertEqual(outcome.result.parsed, triage)

    async def test_hybrid_pre_routes_crashlytics_and_cascades_directly_to_frontier(self) -> None:
        self.assertEqual(
            classify_hybrid_target("Firebase Crashlytics - iOS\nFatal Exception"),
            ("frontier", "hybrid_frontier_crashlytics"),
        )
        self.assertEqual(
            classify_hybrid_target("ERROR api-gateway status=502 upstream closed"),
            ("frontier", "hybrid_frontier_gateway_cascade"),
        )
        self.assertEqual(
            classify_hybrid_target("ERROR api-gateway status=503 no healthy upstream"),
            ("frontier", "hybrid_frontier_gateway_cascade"),
        )
        self.assertEqual(
            classify_hybrid_target("\n".join(f"line {i}" for i in range(10))),
            ("frontier", "hybrid_frontier_long_log"),
        )
        self.assertEqual(
            classify_hybrid_target("GitHub Actions: xcodebuild ARCHIVE FAILED"),
            ("local", "hybrid_local_default"),
        )

        triage = TriageResult(
            severity="critical", category="client_bug", component="third_party", action="page_oncall"
        )
        frontier = FakeProvider("gemini", parsed=triage, cost_usd=0.0001)
        local = FakeProvider("local_nothink", parsed=triage)
        router = InferenceRouter({"gemini": frontier, "local_nothink": local}, self.store)

        outcome = await router.route("Firebase Crashlytics - iOS\nSIGSEGV", policy="hybrid")
        self.assertEqual(outcome.served_by, "gemini")
        self.assertEqual(outcome.reason, "hybrid_frontier_crashlytics")
        self.assertFalse(outcome.fallback_triggered)
        self.assertEqual(local.calls, 0)
        self.assertEqual(frontier.calls, 1)

    async def test_hybrid_overflows_to_frontier_when_local_gpu_saturated(self) -> None:
        triage = TriageResult(
            severity="high", category="ci_build", component="ci_pipeline", action="create_ticket"
        )
        local = FakeProvider("local_nothink", parsed=triage, delay_s=0.15)
        frontier = FakeProvider("gemini", parsed=triage, delay_s=0.02, cost_usd=0.0001)
        router = InferenceRouter(
            {"gemini": frontier, "local_nothink": local},
            self.store,
            max_local_inflight=2,
        )

        outcomes = await asyncio.gather(
            *(router.route(f"xcodebuild ARCHIVE FAILED #{i}", policy="hybrid") for i in range(4))
        )
        self.assertEqual(local.calls, 2)
        self.assertEqual(frontier.calls, 2)
        self.assertEqual(router.overflow_routed, 2)
        self.assertEqual(router.local_inflight, 0)
        self.assertEqual(sum(1 for o in outcomes if o.overflow_triggered), 2)

    async def test_hybrid_bidirectional_fallback_to_local_on_frontier_429(self) -> None:
        triage = TriageResult(
            severity="critical", category="client_bug", component="third_party", action="page_oncall"
        )
        frontier = FakeProvider("gemini", parsed=None, error="HTTP 429: rate limit exceeded")
        local = FakeProvider("local_nothink", parsed=triage)
        router = InferenceRouter({"gemini": frontier, "local_nothink": local}, self.store)

        outcome = await router.route("Firebase Crashlytics - iOS\nSIGSEGV", policy="hybrid")
        self.assertEqual(outcome.served_by, "local_nothink")
        self.assertEqual(outcome.reason, "hybrid_fallback_local")
        self.assertTrue(outcome.fallback_triggered)
        self.assertEqual(outcome.result.parsed, triage)
        self.assertEqual(frontier.calls, 1)
        self.assertEqual(local.calls, 1)


if __name__ == "__main__":
    unittest.main()
