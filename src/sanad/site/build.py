"""Build the public demo: one HTML file with the published results inside. No server, no loan-level data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sanad import registry
from sanad.config import cfg, path, root
from sanad.data import macro


def _r(o, digits=5):
    if isinstance(o, dict):
        return {k: _r(v, digits) for k, v in o.items()}
    if isinstance(o, list):
        return [_r(v, digits) for v in o]
    return float(f"{o:.{digits}g}") if isinstance(o, float) else o


def payload() -> dict:
    ev = {f.stem: json.loads(f.read_text()) for f in path("artifacts", "evidence").glob("*.json")}
    b, man = registry.load()
    champ = ev["backtest"]["decision"]["champion"]
    folds = [dict(year=int(f["as_of"][:4]), card=f["scorecard"]["auc"], gbm=f["gbm"]["auc"], events=f[champ]["events"],
                  ae=f[champ]["ae"], lo=f[champ]["ae_low"], hi=f[champ]["ae_high"]) for f in ev["backtest"]["folds"]]
    seg = [{k: s[k] for k in ("dimension", "value", "actual", "expected", "ratio", "low", "high")}
           for s in ev["backtest"]["segments"] if s["dimension"] in ("size_band", "program")]
    months = [{k: m[k] for k in ("month", "actual", "expected", "score_psi", "data_gap")}
              | {"cum": m["cumulative"]["ratio"], "low": m["cumulative"]["low"], "high": m["cumulative"]["high"]}
              for m in ev["monitoring"]["months"]]
    life = [c for c in ev["lifetime"]["cohorts"] if not c["used_to_fit_fade"]]
    e = ev["ecl"]
    now = pd.Timestamp(b["as_of"])
    dates = [min(pd.Timestamp(y, 6, 30), now) for y in range(2010, now.year + 1)]
    prime = macro.monthly()["prime"]
    approvals = [dict(year=d.year, age=(now - d).days / 30.44, prime=float(prime.loc[:d].iloc[-1])) for d in dates]
    card = b["scorecard"]
    return _r(dict(
        version=man["version"], as_of=b["as_of"], stats=ev["data"]["stats"], leakage=ev["leakage"], folds=folds,
        decision=ev["backtest"]["decision"], segments=seg, months=months, lifetime=life, severity=ev["severity"],
        staging=ev["staging"], macro=ev["macro"],
        ecl={k: e[k] for k in ("totals", "by_stage", "scenarios", "sensitivity", "shocks")},
        weights={k: v["weight"] for k, v in cfg()["scenarios"].items()},
        card=dict(ranker=card["ranker"], calibrator=card["calibrator"]), prime=b["engine"]["prime"], approvals=approvals,
        rates={k: v for k, v in b["segment_rates"].items() if k != "smr_naics4"}), 6)


def build(out: Path | None = None) -> Path:
    out = out or root() / "site" / "index.html"
    html = (Path(__file__).parent / "template.html").read_text()
    data = json.dumps(payload(), separators=(",", ":")).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("/*DATA*/null", data))
    return out
