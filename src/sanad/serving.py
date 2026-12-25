"""Everything needed to score one loan from the registered model bundle, without the warehouse."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sanad import registry
from sanad.features import CATEGORICAL, SEGMENTS, add_static
from sanad.ifrs9 import staging
from sanad.ifrs9.ecl import ECLEngine
from sanad.macro.satellite import Satellite
from sanad.models.lifetime import LifeTables
from sanad.models.pd_model import PDModel
from sanad.models.severity import Severity

LABELS = {
    "age_months": "Loan age", "log_amount": "Loan amount", "guarantee_pct": "Guarantee share", "log_jobs": "Jobs supported",
    "franchise": "Franchise", "prime_change": "Rise in interest rates since approval",
    "smr_sector": "Recent charge-offs in the sector", "smr_state": "Recent charge-offs in the state",
    "smr_program": "Recent charge-offs in the loan programme", "smr_naics4": "Recent charge-offs in the industry",
    "smr_vintage": "Performance of loans approved the same year", "business_age": "Business age",
    "program": "Loan programme", "sector": "Sector",
}


class UnknownCategory(ValueError):
    pass


class Scorer:
    def __init__(self, version: str | None = None):
        b, self.manifest = registry.load(version)
        self.version, self.as_of = self.manifest["version"], pd.Timestamp(b["as_of"])
        self.pd, self.card = PDModel.from_dict(b["pd"]), PDModel.from_dict(b["scorecard"])
        self.rates, self.deciles = b["segment_rates"], np.array(b["score_deciles"])
        e = b["engine"]
        self.engine = ECLEngine(
            LifeTables.from_dict(b["tables"]), Severity.from_dict(b["severity"]), Satellite(**b["satellite"]),
            history=pd.Series(e["history"].values(), index=pd.PeriodIndex(e["history"].keys(), freq="Q")),
            reference_u=e["reference_u"], prime=e["prime"], stage3_pd=e["stage3_pd"])

    def frame(self, loan: dict, at_origination=False) -> pd.DataFrame:
        df = pd.DataFrame([{**loan, "franchise": int(loan["franchise"]), "loan_id": 0}])
        df["approval_date"] = pd.to_datetime(df["approval_date"])
        age = (self.as_of - df["approval_date"].iloc[0]).days / 30.44
        if age < 0:
            raise UnknownCategory(f"approval_date is after the model's reference date ({self.as_of.date()})")
        df["age_months"], df["term_recorded"] = age, df["term_months"]
        for c in CATEGORICAL:
            known = self.card.ranker.levels[c]
            if df[c].iloc[0] not in known:
                raise UnknownCategory(f"unknown {c} '{df[c].iloc[0]}'; expected one of {sorted(known)}")
        df = add_static(df, self.as_of)
        for col, seg in SEGMENTS.items():
            key = str(df["approval_date"].dt.year.iloc[0]) if col == "smr_vintage" else df[seg].iloc[0]
            df[col] = 1.0 if at_origination else float(self.rates[col].get(key, 1.0))
        if at_origination:
            df["prime_change"] = 0.0
        return df

    def score(self, loan: dict) -> dict:
        df = self.frame(loan)
        p = float(self.pd.predict(df)[0])
        reasons = [r | {"label": LABELS[r["feature"]]} for r in self.pd.ranker.reasons(df)[0]] if self.pd.kind == "gbm" else []
        return dict(model_version=self.version, as_of=self.as_of.date(), pd_12m=p, reasons=reasons,
                    risk_decile=int(np.searchsorted(self.deciles, p) + 1), scorecard_points=int(self.card.ranker.points(df)[0]))

    def ecl(self, loan: dict) -> dict:
        df = self.frame(loan)
        df["pd12"] = self.pd.predict(df)
        # segment history is not in the bundle: neutral segment rates stand for the origination view
        df["pd12_orig"] = self.pd.predict(self.frame(loan, at_origination=True))
        past = df["age_months"] - df["term_recorded"]
        df["stage"] = staging.allocate((df["pd12"] * self.engine.forward_factor()).clip(upper=1), df["pd12_orig"], past,
                                       df["term_recorded"] % 12 != 0)
        r = self.engine.run(df).iloc[0]
        return dict(model_version=self.version, stage=int(df["stage"].iloc[0]), pd_12m=float(df["pd12"].iloc[0]),
                    pd_12m_expected_at_origination=float(df["pd12_orig"].iloc[0]), pd_lifetime=float(r["pd_life"]),
                    exposure=float(r["ead"]), ecl_gross=float(r["ecl"]), ecl_net_of_guarantee=float(r["ecl_net"]),
                    by_scenario={k[4:]: float(r[k]) for k in r.index if k.startswith("ecl_") and k != "ecl_net"})
