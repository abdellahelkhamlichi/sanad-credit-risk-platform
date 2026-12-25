"""DuckDB warehouse: clean loan table built from the raw extract."""

from __future__ import annotations

from pathlib import Path

import duckdb

from sanad.config import path, root


def sql(name: str) -> str:
    return (root() / "sql" / name).read_text()


def connect(read_only: bool = False, file: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    file = file or path("warehouse")
    if file != ":memory:":
        Path(file).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(file), read_only=read_only and file != ":memory:")


def build(con: duckdb.DuckDBPyConnection, raw_glob: str | None = None) -> dict:
    glob = raw_glob or str(path("raw", "*.parquet"))
    n_raw = con.execute("SELECT count(*) FROM read_parquet(?, union_by_name=true)", [glob]).fetchone()[0]
    con.execute(sql("01_loans.sql"), {"raw_glob": glob})
    n, first, last, co, pif = con.execute(
        "SELECT count(*), min(approval_date), max(approval_date), count(*) FILTER (WHERE cause=1),"
        " count(*) FILTER (WHERE cause=2) FROM loans"
    ).fetchone()
    return dict(raw_rows=n_raw, loans=n, first_approval=str(first), last_approval=str(last),
                charge_offs=co, paid_in_full=pif, live=n - co - pif)
