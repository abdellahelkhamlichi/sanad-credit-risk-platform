import pytest

from sanad.config import cfg
from sanad.data import download, macro, quality


def test_contract_holds_on_sample(con):
    checks = quality.run(con)
    assert all(c["passed"] for c in checks if c["blocking"])


def test_contract_blocks_bad_data(con):
    con.execute("BEGIN")
    try:
        con.execute("UPDATE loans SET amount = -1 WHERE loan_id = 1")
        with pytest.raises(quality.DataContractError):
            quality.run(con)
    finally:
        con.execute("ROLLBACK")


def test_download_rejects_a_tampered_file(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "path", lambda key, *p: tmp_path.joinpath(*p))
    for name in cfg()["source"]["files"]:
        (tmp_path / name).write_bytes(b"not the real file")
    with pytest.raises(download.HashMismatch):
        download.download()


def test_macro_table_is_complete():
    m = macro.monthly()
    assert m[["unrate", "prime"]].notna().all().all()
    assert m.loc["2009-10-31", "unrate"] == 10.0          # peak of the financial crisis
    assert m.loc["2008-12-31", "prime"] == 3.25


def test_scenario_weights_sum_to_one():
    assert sum(s["weight"] for s in cfg()["scenarios"].values()) == pytest.approx(1)
