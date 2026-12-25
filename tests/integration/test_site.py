"""The scorecard rewritten in JavaScript for the web page must agree with the Python one."""

import json
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from sanad import registry
from sanad.config import root
from sanad.serving import Scorer

HTML = root() / "site" / "index.html"


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_browser_scorecard_equals_python(tmp_path):
    html = HTML.read_text()
    data = re.search(r"^const D=(.*);$", html, re.M)[1]
    code = re.search(r"^const scoreLoan=.*?^globalThis\.scoreLoan=scoreLoan;", html, re.M | re.S)[0]
    code = code.replace("const R", "const _R")
    d, s, rng = json.loads(data), Scorer(), np.random.default_rng(0)
    pick = {k: sorted(s.card.ranker.levels[k]) for k in ("sector", "program", "business_age")}
    states = sorted(d["rates"]["smr_state"])
    loans = [dict(amount=float(rng.integers(5, 5000) * 1000), guarantee_pct=float(rng.integers(50, 90)) / 100,
                  jobs=int(rng.integers(0, 200)), year=int(rng.integers(2011, 2026)), franchise=int(rng.integers(0, 2)),
                  state=str(rng.choice(states)), **{k: str(rng.choice(v)) for k, v in pick.items()}) for _ in range(200)]
    js = f"const D={data};const R=D.card.ranker;{code}\nconsole.log(JSON.stringify({json.dumps(loans)}.map(scoreLoan)))"
    (tmp_path / "t.js").write_text(js)
    got = json.loads(subprocess.run(["node", str(tmp_path / "t.js")], capture_output=True, text=True, check=True).stdout)
    for loan, g in zip(loans, got, strict=True):
        df = s.frame(loan | dict(approval_date=pd.Timestamp(loan["year"], 6, 30), naics4=None, term_months=120))
        assert g["pd"] == pytest.approx(s.card.predict(df)[0], rel=1e-3)
        assert g["points"] == s.card.ranker.points(df)[0]


def test_page_shows_the_registered_model():
    assert registry.load()[1]["version"] in HTML.read_text()


def test_page_contains_no_loan_level_data():
    assert HTML.stat().st_size < 200_000
