"""SQLite execution validation, deterministic synthetic execution match, and sqlglot AST match."""

from __future__ import annotations

import re
import sqlite3

import sqlglot

CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[]?(\w+)[`\"\]]?\s*\((.*?)\)",
    re.IGNORECASE | re.DOTALL,
)
LITERAL_RE = re.compile(r"['\"]([^'\"]{1,40})['\"]")
NUM_LITERAL_RE = re.compile(r"(?<![A-Za-z_])(\d+(?:\.\d+)?)\b")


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


def _populate_synthetic_db(conn: sqlite3.Connection, schema_sql: str, gold_sql: str) -> None:
    """Insert deterministic synthetic rows (including literals from gold_sql) into each table."""
    str_literals = LITERAL_RE.findall(gold_sql) or ["alpha", "beta", "gamma"]
    num_literals = [float(x) if "." in x else int(x) for x in NUM_LITERAL_RE.findall(gold_sql)] or [1, 2, 10]

    for table_match in CREATE_TABLE_RE.finditer(schema_sql):
        table_name = table_match.group(1)
        cols_raw = table_match.group(2)
        col_defs = [c.strip() for c in cols_raw.split(",") if c.strip()]
        col_names: list[str] = []
        col_types: list[str] = []
        for cdef in col_defs:
            upper = cdef.upper()
            if upper.startswith(("PRIMARY ", "FOREIGN ", "UNIQUE ", "CHECK ", "CONSTRAINT ")):
                continue
            parts = cdef.split()
            if len(parts) >= 2:
                col_names.append(parts[0].strip('`"[]'))
                col_types.append(parts[1].upper())

        if not col_names:
            continue

        placeholders = ", ".join("?" for _ in col_names)
        insert_sql = f'INSERT INTO "{table_name}" ({", ".join(col_names)}) VALUES ({placeholders})'
        for row_idx in range(6):
            values = []
            for c_idx, ctype in enumerate(col_types):
                if any(k in ctype for k in ("INT", "NUM", "REAL", "FLOAT", "DEC", "BOOL")):
                    if row_idx < len(num_literals):
                        values.append(num_literals[(row_idx + c_idx) % len(num_literals)])
                    else:
                        values.append(row_idx + c_idx + 1)
                else:
                    if row_idx < len(str_literals):
                        values.append(str_literals[(row_idx + c_idx) % len(str_literals)])
                    else:
                        values.append(f"val_{row_idx}_{c_idx}")
            try:
                conn.execute(insert_sql, values)
            except sqlite3.Error:
                pass


def execution_match(schema_sql: str, pred_sql: str, gold_sql: str) -> bool:
    """Return True if `pred_sql` and `gold_sql` produce identical result sets on populated SQLite."""
    p = clean_sql(pred_sql)
    g = clean_sql(gold_sql)
    if not p or not g:
        return False

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_sql)
        _populate_synthetic_db(conn, schema_sql, g)
        gold_rows = conn.execute(g).fetchall()
        pred_rows = conn.execute(p).fetchall()
        # Normalize row tuples to strings for order-insensitive comparison
        gold_norm = sorted(tuple(str(x) for x in r) for r in gold_rows)
        pred_norm = sorted(tuple(str(x) for x in r) for r in pred_rows)
        return gold_norm == pred_norm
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
