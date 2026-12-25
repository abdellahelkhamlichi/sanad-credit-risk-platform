"""REST API. Run with `sanad serve`; interactive documentation at /docs."""

from __future__ import annotations

import json
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from sanad import __version__
from sanad.api.schemas import ECL, Loan, Score
from sanad.config import path
from sanad.serving import Scorer, UnknownCategory

app = FastAPI(title="SANAD", version=__version__,
              description="Credit risk platform demo on public SBA loans. Not for real lending decisions.")


@lru_cache
def scorer() -> Scorer:
    return Scorer()


def evidence(name: str) -> dict:
    return json.loads(path("artifacts", "evidence", f"{name}.json").read_text())


@app.get("/health")
def health() -> dict:
    s = scorer()
    return {"status": "ok", "model_version": s.version, "champion": s.pd.kind, "as_of": str(s.as_of.date())}


@app.post("/v1/score")
def score(loan: Loan) -> Score:
    try:
        return Score(**scorer().score(loan.model_dump()))
    except UnknownCategory as e:
        raise HTTPException(422, str(e)) from e


@app.post("/v1/ecl")
def ecl(loan: Loan) -> ECL:
    try:
        return ECL(**scorer().ecl(loan.model_dump()))
    except UnknownCategory as e:
        raise HTTPException(422, str(e)) from e


@app.get("/v1/portfolio/summary")
def portfolio() -> dict:
    e = evidence("ecl")
    return {k: e[k] for k in ("as_of", "totals", "by_stage", "by_program", "scenarios")}


@app.get("/v1/monitoring/latest")
def monitoring() -> dict:
    m = evidence("monitoring")
    last = m["months"][-1]
    return {"model_as_of": m["model_as_of"], "reference": m["reference"], **last}
