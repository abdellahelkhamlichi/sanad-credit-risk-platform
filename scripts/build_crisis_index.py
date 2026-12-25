"""Rebuild data/reference/crisis_exposure.csv from the historical SBA loan file (approvals 1990-2014).

The current FOIA extract starts in FY2010, after the financial crisis. Charge-offs from 1999 to 2011 come from an
older public extract of the same programme (899,164 loans, "SBAnational.csv"; Li, Mickel & Taylor, 2018,
Journal of Statistics Education). Only quarterly aggregates are stored in this repository.

Known bias: that file keeps resolved loans only and has no pay-off date. Exposure is therefore approximate.
It is used for the *shape* of the crisis (relative intensity), never for levels, and stops in 2011.

    python scripts/build_crisis_index.py path/to/SBAnational.csv
"""

import sys

import numpy as np
import pandas as pd

SHA256 = "4f35d46eaf8d6cece821762f2615c3ca1157266f7d724aa5151a7ea61ea18814"


def parse(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%d-%b-%y", errors="coerce")
    return d.where(d.dt.year < 2020, d - pd.DateOffset(years=100))


def exposure(start: pd.Series, end: pd.Series, event: pd.Series) -> pd.DataFrame:
    """Loans at risk and charge-offs by calendar quarter and loan age in quarters."""
    d = pd.DataFrame({"s": start.dt.year * 4 + start.dt.quarter - 1, "e": end.dt.year * 4 + end.dt.quarter - 1,
                      "event": event.astype(int)})
    g = d[d.e >= d.s].groupby(["s", "e"], as_index=False).agg(n=("event", "size"), co=("event", "sum"))
    rows = []
    for s, x in g.groupby("s"):
        e, n, c = x.e.to_numpy(), x.n.to_numpy(), x.co.to_numpy()
        rows += [(q, q - s, int(n[e >= q].sum()), int(c[e == q].sum())) for q in np.arange(s, e.max() + 1)]
    out = pd.DataFrame(rows, columns=["q", "age_q", "at_risk", "charge_offs"])
    out["quarter"] = [f"{q // 4}Q{q % 4 + 1}" for q in out.q]
    return out[["quarter", "age_q", "at_risk", "charge_offs"]]


if __name__ == "__main__":
    h = pd.read_csv(sys.argv[1], low_memory=False,
                    usecols=["ApprovalDate", "Term", "ChgOffDate", "MIS_Status"])
    h["start"], h["co"] = parse(h.ApprovalDate), parse(h.ChgOffDate)
    h = h[(h.start >= "1990-01-01") & ~((h.MIS_Status == "CHGOFF") & h.co.isna())]
    maturity = h.start + pd.to_timedelta(h.Term.clip(lower=1) * 30.44, unit="D")
    end = h.co.where(h.co.notna(), maturity.clip(upper=pd.Timestamp("2014-12-31")))
    out = exposure(h.start, end, h.co.notna())
    out = out[out.quarter.between("1999Q1", "2011Q4") & out.age_q.between(2, 48)]
    out.to_csv("data/reference/crisis_exposure.csv", index=False)
    print(out.groupby(out.quarter.str[:4])[["at_risk", "charge_offs"]].sum())
