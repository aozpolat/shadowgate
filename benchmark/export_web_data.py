"""Bundle all verified Week 1-3 benchmark JSON outputs into a single frontend-ready artifact."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BENCH = Path(__file__).parent
OUT = BENCH / "web_export.json"


def load_json(name: str) -> dict[str, Any]:
    return json.loads((BENCH / name).read_text())


def compute_combined_200(dev: dict[str, Any], hold180: dict[str, Any]) -> dict[str, Any]:
    policies = ["local_only", "hybrid", "frontier_only"]
    fc200 = sum(c["cost_usd"] for c in dev["cases"]["frontier_only"] + hold180["cases"]["frontier_only"])
    out: dict[str, Any] = {}
    for pol in policies:
        cases = dev["cases"][pol] + hold180["cases"][pol]
        n = len(cases)
        cost = sum(c["cost_usd"] for c in cases)
        local_n = sum(1 for c in cases if c["provider"] == "local_nothink")
        out[pol] = {
            "total": n,
            "exact_match": sum(1 for c in cases if c["exact_match"]),
            "exact_match_rate": round(sum(1 for c in cases if c["exact_match"]) / n, 4),
            "json_valid": sum(1 for c in cases if c["json_valid"]),
            "json_valid_rate": round(sum(1 for c in cases if c["json_valid"]) / n, 4),
            "local_served": local_n,
            "local_share": round(local_n / n, 4),
            "total_cost_usd": round(cost, 6),
            "cost_cut_pct": round((1 - cost / fc200) * 100, 1) if fc200 > 0 else 0.0,
            "field_accuracy": {
                f: round(sum(1 for c in cases if c["field_matches"][f]) / n, 4)
                for f in ("severity", "category", "component", "action")
            },
        }
    return out


def compute_domain_breakdown(hold180: dict[str, Any]) -> dict[str, Any]:
    domains = ["mobile_crashlytics", "backend_api", "ci_cd", "backend_infra"]
    out: dict[str, Any] = {}
    for dom in domains:
        out[dom] = {}
        for pol in ("local_only", "hybrid", "frontier_only"):
            sub = [c for c in hold180["cases"][pol] if c["domain"] == dom]
            hits = sum(1 for c in sub if c["exact_match"])
            out[dom][pol] = {
                "hits": hits,
                "total": len(sub),
                "rate": round(hits / len(sub), 4) if sub else 0.0,
            }
    return out


def main() -> None:
    w1_v1 = load_json("results_week1.json")
    w1_v2 = load_json("results_week1_v2.json")
    w1_t06 = load_json("results_week1_think_t06.json")
    w2_4shot = load_json("results_week2_nothink_4shot.json")
    w2_dev = load_json("results_week2_policies.json")
    w3_hold180 = load_json("results_week3_holdout_180.json")
    w3_conc = load_json("results_week3_concurrency.json")
    w3_storm = load_json("results_week3_storm.json")
    w3_ovf = load_json("results_week3_overflow.json")
    w3_dc1 = load_json("results_week3_batch_dc1.json")
    w3_dc8 = load_json("results_week3_batch_dc8.json")

    export = {
        "meta": {
            "project": "Shadowgate",
            "hardware": "Apple M4 Pro · 24 GB Unified Memory · macOS",
            "local_model": "mlx-community/Qwen3-8B-4bit (mlx-lm 0.32.2)",
            "frontier_model": "gemini-3.5-flash-lite (OpenAI-compatible SSE)",
            "dataset_counts": {"dev": 20, "holdout": 180, "total": 200},
        },
        "thinking_ablation_dev20": {
            "local_nothink_0shot_v2": w1_v2["summaries"]["local_nothink"],
            "local_think_t00_v2": w1_v2["summaries"]["local_think"],
            "local_think_t06": w1_t06["summaries"]["local_think"],
            "local_nothink_4shot": w2_4shot["summaries"]["local_nothink"],
            "gemini_0shot_v1": w1_v1["summaries"]["gemini"],
            "gemini_0shot_v2": w1_v2["summaries"]["gemini"],
        },
        "policy_dev20": w2_dev["summaries"],
        "policy_holdout180": w3_hold180["summaries"],
        "policy_combined200": compute_combined_200(w2_dev, w3_hold180),
        "domain_breakdown_holdout180": compute_domain_breakdown(w3_hold180),
        "concurrency_curve": w3_conc,
        "alert_storm_singleflight": w3_storm,
        "queue_overflow_c8": w3_ovf,
        "batching_ablation": {
            "dc1_pc1_off": w3_dc1["levels"],
            "dc8_pc4_on": w3_dc8["levels"],
        },
    }

    OUT.write_text(json.dumps(export, indent=2))
    print(f"Exported unified showcase data to {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
