"""Unit tests for SQL cleaning, SQLite validation, and sqlglot AST matching."""

from src.eval_sql import canonical_ast_match, clean_sql, execution_match, is_valid_sqlite


def test_clean_sql_strips_markdown_fences():
    raw = "```sql\nSELECT COUNT(*) FROM users;\n```"
    assert clean_sql(raw) == "SELECT COUNT(*) FROM users"


def test_is_valid_sqlite_catches_bad_column():
    schema = "CREATE TABLE users (id INT, name TEXT);"
    assert is_valid_sqlite(schema, "SELECT name FROM users")
    assert not is_valid_sqlite(schema, "SELECT nonexistent_col FROM users")


def test_execution_match_handles_equivalent_queries():
    schema = "CREATE TABLE users (id INT, name TEXT);"
    assert execution_match(schema, "SELECT name FROM users WHERE id = 1", 'SELECT name FROM users WHERE 1 = id')
    assert not execution_match(schema, "SELECT id FROM users", "SELECT name FROM users")


def test_canonical_ast_match_ignores_case_and_whitespace():
    assert canonical_ast_match("select  name  from users;", "SELECT name FROM users")
    assert not canonical_ast_match("SELECT id FROM users", "SELECT name FROM users")

