"""Interactive Text-to-SQL CLI with automatic SQLite schema validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_prep import SYSTEM_PROMPT
from src.eval_sql import clean_sql, is_valid_sqlite


def ask_sql(schema: str, question: str, base_url: str = "http://127.0.0.1:8080/v1") -> tuple[str, bool]:
    """Query llama-server and validate the generated SQL against `schema`."""
    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Schema:\n{schema.strip()}\n\nQuestion: {question.strip()}"},
        ],
        "temperature": 0.0,
        "max_tokens": 200,
    }
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
    sql = clean_sql(raw)
    return sql, is_valid_sqlite(schema, sql)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Text-to-SQL CLI with SQLite validation")
    parser.add_argument("--schema", required=True, help="CREATE TABLE SQL schema")
    parser.add_argument("--question", required=True, help="Natural language question")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    args = parser.parse_args()

    sql, valid = ask_sql(args.schema, args.question, base_url=args.base_url)
    status = "VALID SQLite" if valid else "WARNING: INVALID SQLite"
    print(f"[{status}]\n{sql}")


if __name__ == "__main__":
    main()

