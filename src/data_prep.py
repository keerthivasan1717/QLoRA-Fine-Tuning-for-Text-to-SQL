"""Prepare deduplicated train/val/test ChatML splits from b-mc2/sql-create-context."""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given a CREATE TABLE schema and a question, "
    "return ONLY the valid SQL query with no markdown fences or explanation."
)


def format_example(context: str, question: str, answer: str) -> dict:
    return {
        "context": context.strip(),
        "question": question.strip(),
        "answer": answer.strip(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Schema:\n{context.strip()}\n\nQuestion: {question.strip()}"},
            {"role": "assistant", "content": answer.strip()},
        ],
    }


def prepare_splits(
    output_dir: str | Path = "data",
    train_size: int = 3000,
    val_size: int = 300,
    test_size: int = 200,
    seed: int = 42,
) -> dict[str, int]:
    """Download, deduplicate, filter, and split sql-create-context into JSONL files."""
    ds = load_dataset("b-mc2/sql-create-context", split="train").shuffle(seed=seed)

    seen_keys: set[tuple[str, str]] = set()
    rows: list[dict] = []
    total_needed = train_size + val_size + test_size

    for item in ds:
        ctx = item["context"].strip()
        q = item["question"].strip()
        ans = item["answer"].strip()
        if len(ctx) + len(q) > 1200:
            continue
        key = (ctx.lower(), q.lower())
        if key in seen_keys:
            continue
        seen_keys.add(key)
        rows.append(format_example(ctx, q, ans))
        if len(rows) >= total_needed:
            break

    splits = {
        "train": rows[:train_size],
        "val": rows[train_size : train_size + val_size],
        "test": rows[train_size + val_size : total_needed],
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row) + "\n")

    return {name: len(data) for name, data in splits.items()}


if __name__ == "__main__":
    counts = prepare_splits()
    print(f"Prepared splits: {counts}")

