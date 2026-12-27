import unittest

from shadowgate.evaluator import evaluate_case, percentile, summarize_provider
from shadowgate.schemas import InferenceResult, ProviderMetrics, TriageResult


class EvaluatorTests(unittest.TestCase):
    def _sample_case(self, case_id: str = "case_001", difficulty: str = "easy") -> dict:
        return {
            "id": case_id,
            "difficulty": difficulty,
            "domain": "mobile_crashlytics",
            "log": "sample log",
            "expected": {
                "severity": "medium",
                "category": "client_bug",
                "component": "mobile_client",
                "action": "create_ticket",
            },
        }

    def test_exact_match_and_partial_miss(self) -> None:
        case = self._sample_case()
        ok_res = InferenceResult(
            raw_content="{}",
            parsed=TriageResult(**case["expected"]),
            metrics=ProviderMetrics(provider="local_nothink", model="qwen", ttft_ms=100, ttfc_ms=100, total_ms=500),
        )
        ev_ok = evaluate_case(case, ok_res)
        self.assertTrue(ev_ok.json_valid)
        self.assertTrue(ev_ok.exact_match)

        bad_res = InferenceResult(
            raw_content="{}",
            parsed=TriageResult(severity="high", category="client_bug", component="mobile_client", action="create_ticket"),
            metrics=ProviderMetrics(provider="local_nothink", model="qwen", ttft_ms=120, ttfc_ms=120, total_ms=600),
        )
        ev_bad = evaluate_case(case, bad_res)
        self.assertTrue(ev_bad.json_valid)
        self.assertFalse(ev_bad.exact_match)
        self.assertFalse(ev_bad.field_matches["severity"])
        self.assertTrue(ev_bad.field_matches["action"])

    def test_parse_error_counts_as_invalid_json(self) -> None:
        case = self._sample_case()
        err_res = InferenceResult(
            raw_content="not json",
            parse_error="Invalid JSON",
            metrics=ProviderMetrics(provider="local_nothink", model="qwen", total_ms=300),
        )
        ev = evaluate_case(case, err_res)
        self.assertFalse(ev.json_valid)
        self.assertFalse(ev.exact_match)
        self.assertEqual(ev.error, "Invalid JSON")

    def test_percentile_and_summary(self) -> None:
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50), 30.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95), 48.0)

        c1 = self._sample_case("c1", "easy")
        c2 = self._sample_case("c2", "hard")
        r1 = InferenceResult(
            parsed=TriageResult(**c1["expected"]),
            metrics=ProviderMetrics(provider="p", model="m", ttft_ms=100, ttfc_ms=100, total_ms=400, cost_usd=0.001),
        )
        r2 = InferenceResult(
            parse_error="bad",
            metrics=ProviderMetrics(provider="p", model="m", total_ms=800, cost_usd=0.002),
        )
        summary = summarize_provider([evaluate_case(c1, r1), evaluate_case(c2, r2)])
        self.assertEqual(summary["exact_match"], 1)
        self.assertEqual(summary["json_valid"], 1)
        self.assertEqual(summary["by_difficulty"]["easy"]["rate"], 1.0)
        self.assertEqual(summary["by_difficulty"]["hard"]["rate"], 0.0)
        self.assertEqual(summary["total_cost_usd"], 0.003)


if __name__ == "__main__":
    unittest.main()
