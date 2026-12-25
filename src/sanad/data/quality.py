"""Data contract. Each rule is a SQL predicate that must hold; hard failures stop the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import duckdb

# name, predicate describing a BAD row, tolerated share, is a failure blocking?
RULES: list[tuple[str, str, float, bool]] = [
    ("approval date present", "approval_date IS NULL", 0, True),
    ("exit after approval", "exit_date < approval_date", 0, True),
    ("exit not after extract date", "exit_date > data_as_of", 0, True),
    ("resolved loans have an exit date", "cause IN (1,2) AND exit_date IS NULL", 0, True),
    ("live loans have no exit date", "cause = 0 AND exit_date IS NOT NULL", 0, True),
    ("amount within the 7(a) legal range (<= $5M)", "amount <= 0 OR amount > 5000000", 0, True),
    ("guarantee share between 0 and 100%", "guarantee_pct < 0 OR guarantee_pct > 1", 0.001, True),
    ("known outcome code", "cause NOT IN (0,1,2)", 0, True),
    ("charge-off amount recorded", "cause = 1 AND coalesce(loss_amount,0) <= 0", 0.001, True),
    ("charge-off not above 150% of approval", "cause = 1 AND loss_amount > 1.5 * amount", 0.001, False),
    ("sector known", "sector IS NULL OR sector = 'Other'", 0.01, False),
    ("business age answered", "business_age = 'Unknown'", 0.10, False),
    ("recorded term is a whole number of years", "term_recorded % 12 <> 0", 0.05, False),
]


@dataclass
class Check:
    rule: str
    bad_rows: int
    share: float
    tolerated: float
    passed: bool
    blocking: bool


class DataContractError(RuntimeError):
    pass


def run(con: duckdb.DuckDBPyConnection, raise_on_error: bool = True) -> list[dict]:
    n = con.execute("SELECT count(*) FROM loans").fetchone()[0]
    out = []
    for name, bad, tol, blocking in RULES:
        k = con.execute(f"SELECT count(*) FROM loans WHERE {bad}").fetchone()[0]
        out.append(asdict(Check(name, k, k / max(n, 1), tol, k / max(n, 1) <= tol, blocking)))
    failed = [c["rule"] for c in out if c["blocking"] and not c["passed"]]
    if failed and raise_on_error:
        raise DataContractError(f"blocking data rules failed: {failed}")
    return out
