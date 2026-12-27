"""Quick live TTFT/decode/parse smoke test across local MLX and Gemini providers."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

from shadowgate.providers import build_default_providers

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"


def load_case(case_id: str) -> dict:
    with DATASET_PATH.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] == case_id:
                return row
    raise SystemExit(f"Case not found: {case_id}")


async def main() -> None:
    case_id = sys.argv[1] if len(sys.argv) > 1 else "case_015"
    case = load_case(case_id)
    print(f"=== Smoke Test: {case['id']} ({case['difficulty']} / {case['domain']}) ===")
    print(f"Expected: {case['expected']}\n")

    async with httpx.AsyncClient(timeout=60.0) as client:
        providers = build_default_providers(client=client)
        for name, provider in providers.items():
            res = await provider.infer(case["log"])
            m = res.metrics
            print(f"[{name}] model={m.model}")
            if res.error:
                print(f"  ERROR: {res.error}\n")
                continue
            match = res.parsed.model_dump() == case["expected"] if res.parsed else False
            print(
                f"  TTFT={m.ttft_ms}ms | TTFC={m.ttfc_ms}ms | Decode={m.decode_ms}ms | "
                f"Total={m.total_ms}ms | Speed={m.tokens_per_sec} tok/s"
            )
            print(
                f"  Tokens: in={m.prompt_tokens} (cached={m.cached_tokens}) out={m.completion_tokens} | "
                f"EstCost=${m.cost_usd:.6f}"
            )
            if res.parsed:
                print(f"  Parsed: {res.parsed.model_dump()} | ExactMatch={match}")
            else:
                print(f"  PARSE_ERROR: {res.parse_error}")
                print(f"  Raw: {res.raw_content!r}")
            print()


if __name__ == "__main__":
    asyncio.run(main())
