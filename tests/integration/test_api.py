import statistics
import time

import pytest
from fastapi.testclient import TestClient

from sanad import registry
from sanad.api.main import app

client = TestClient(app)
LOAN = dict(amount=50_000, guarantee_pct=0.5, jobs=3, program="Express", sector="48-49", naics4="4841", state="FL",
            business_age="New", franchise=False, approval_date="2024-02-15", term_months=120)


def test_health():
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["model_version"]


def test_score():
    r = client.post("/v1/score", json=LOAN).json()
    assert 0 < r["pd_12m"] < 1 and 1 <= r["risk_decile"] <= 10 and len(r["reasons"]) <= 3


def test_term_never_changes_the_pd():
    a, b = (client.post("/v1/score", json=LOAN | {"term_months": t}).json()["pd_12m"] for t in (120, 57))
    assert a == b


def test_ecl_is_consistent():
    r = client.post("/v1/ecl", json=LOAN).json()
    assert r["ecl_net_of_guarantee"] == pytest.approx(0.5 * r["ecl_gross"])
    assert 0 < r["ecl_gross"] < r["exposure"] and r["by_scenario"]["severe"] > r["by_scenario"]["baseline"]


@pytest.mark.parametrize("bad", [{"amount": -5}, {"amount": 9e6}, {"sector": "zz"}, {"approval_date": "2030-01-01"},
                                 {"guarantee_pct": 1.4}, {"surprise": 1}])
def test_invalid_input_is_refused(bad):
    assert client.post("/v1/score", json=LOAN | bad).status_code == 422


def test_portfolio_and_monitoring():
    p = client.get("/v1/portfolio/summary").json()
    assert sum(s["ecl"] for s in p["by_stage"]) == pytest.approx(p["totals"]["ecl"])
    assert client.get("/v1/monitoring/latest").json()["cumulative"]["status"]


def test_latency():
    client.post("/v1/score", json=LOAN)
    t = []
    for _ in range(60):
        s = time.perf_counter()
        client.post("/v1/score", json=LOAN)
        t.append(time.perf_counter() - s)
    assert statistics.quantiles(t, n=20)[-1] < 0.2           # p95 under 200 ms


def test_registry_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "path", lambda key, *p: tmp_path.joinpath(*p))
    registry.save("v", {"a": 1}, {})
    (tmp_path / "models" / "v" / "bundle.json").write_text('{"a": 2}')
    with pytest.raises(registry.CorruptModel):
        registry.load("v")
