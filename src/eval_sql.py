"""SQLite execution validation and sqlglot canonical AST matching."""

from __future__ import annotations

import re
import sqlite3

import sqlglot

CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def clean_sql(raw: str) -> str:
    """Strip markdown fences and trailing whitespace/semicolons."""
    text = raw.strip()
    m = CODE_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    return text.rstrip(";").strip()


def is_valid_sqlite(schema_sql: str, pred_sql: str) -> bool:
    """Return True if `pred_sql` compiles and executes cleanly against `schema_sql`."""
    sql = clean_sql(pred_sql)
    if not sql:
        return False
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_sql)
        conn.execute(sql).fetchall()
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def canonical_ast_match(pred_sql: str, gold_sql: str) -> bool:
    """Compare normalized SQLite ASTs via sqlglot."""
    p = clean_sql(pred_sql)
    g = clean_sql(gold_sql)
    if not p or not g:
        return False
    try:
        p_norm = sqlglot.transpile(p, read="sqlite", write="sqlite")[0].lower()
        g_norm = sqlglot.transpile(g, read="sqlite", write="sqlite")[0].lower()
        return p_norm == g_norm
    except Exception:
        return p.lower() == g.lower()

