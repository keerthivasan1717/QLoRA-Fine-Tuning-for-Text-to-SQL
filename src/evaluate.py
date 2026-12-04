"""Evaluate any OpenAI-compatible endpoint (llama.cpp or Groq) on the held-out SQL test set."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

from src.data_prep import SYSTEM_PROMPT
from src.eval_sql import canonical_ast_match, execution_match, is_valid_sqlite

load_dotenv()


def evaluate_endpoint(
    base_url: str,
    model: str,
    label: str,
    test_path: str | Path = "data/test.jsonl",
    api_key: str = "dummy",
    limit: int | None = None,
) -> dict:
    rows = [json.loads(line) for line in Path(test_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        rows = rows[:limit]

    valid_count = 0
    exec_match_count = 0
    ast_match_count = 0
    latencies: list[float] = []

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    with httpx.Client(timeout=25.0) as client:
        for idx, row in enumerate(rows, start=1):
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"},
                ],
                "temperature": 0.0,
                "max_tokens": 600,
            }
            for attempt in range(5):
                try:
                    t0 = time.perf_counter()
                    resp = client.post(f"{base_url.rstrip('/')}/chat/completions", headers=headers, json=payload)
                    if resp.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    latencies.append(time.perf_counter() - t0)
                    break
                except httpx.HTTPError:
                    time.sleep(2.0 * (attempt + 1))
            else:
                raise RuntimeError(f"Request failed after 5 attempts at index {idx}")

            pred = resp.json()["choices"][0]["message"]["content"]
            if is_valid_sqlite(row["context"], pred):
                valid_count += 1
            if execution_match(row["context"], pred, row["answer"]):
                exec_match_count += 1
            if canonical_ast_match(pred, row["answer"]):
                ast_match_count += 1

            if idx % 10 == 0:
                print(f"  [{label}] {idx}/{len(rows)} evaluated...", file=sys.stderr, flush=True)

    n = len(rows)
    return {
        "model": label,
        "n": n,
        "valid_sql_pct": round(100.0 * valid_count / n, 1),
        "exec_match_pct": round(100.0 * exec_match_count / n, 1),
        "ast_match_pct": round(100.0 * ast_match_count / n, 1),
        "mean_latency_s": round(sum(latencies) / n, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Text-to-SQL model on data/test.jsonl")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="local-model")
    parser.add_argument("--label", required=True)
    parser.add_argument("--api-key", default=os.getenv("GROQ_API_KEY", "dummy"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    res = evaluate_endpoint(
        base_url=args.base_url,
        model=args.model,
        label=args.label,
        api_key=args.api_key,
        limit=args.limit,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

