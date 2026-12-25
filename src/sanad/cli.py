"""Command line: sanad download | run | report | site | replay | serve"""

from __future__ import annotations

import argparse
import json

import pandas as pd


def replay_next() -> None:
    """Advance the simulated calendar by one month; run once a day by cron or GitHub Actions."""
    from sanad.config import cfg, path
    from sanad.data import warehouse
    from sanad.models import pd_model
    from sanad.monitoring import drift, replay

    f = path("artifacts", "replay_state.json")
    start = cfg()["pd"]["backtest_dates"][-1]
    state = json.loads(f.read_text()) if f.exists() else {"next": start, "months": []}
    end = pd.Timestamp(cfg()["data_as_of"])
    if pd.Timestamp(state["next"]) >= end:
        state = {"next": start, "months": []}
        print("end of history reached: starting again")
    if not path("warehouse").exists():
        from sanad.data.download import download

        download()
        fresh = warehouse.connect()
        warehouse.build(fresh)
        fresh.close()
    con = warehouse.connect(read_only=True)
    store = pd_model.SnapshotStore(con)
    bt = json.loads(path("artifacts", "evidence", "backtest.json").read_text())
    model = pd_model.fit_at(store, start, bt["decision"]["champion"])
    ref = store(pd_model.years_back(start, 1))
    row = replay.step(con, model, ref, model.predict(ref), state["next"], replay.seasonality(con, start),
                      drift.training_ranges(pd_model.training_set(store, pd_model.years_back(start, 2))))
    state["months"] = replay.cumulative([*state["months"], row])
    state["next"] = str((pd.Timestamp(state["next"]) + pd.offsets.MonthEnd(1)).date())
    f.write_text(json.dumps(state, indent=1))
    c = row["cumulative"]
    print(f"{row['month']}: {row['actual']} charge-offs, {row['expected']:.0f} expected; score PSI {row['score_psi']:.3f}"
          f" ({row['score_status']}); cumulative A/E {c['ratio']:.2f} -> {c['status']}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="sanad", description=__doc__)
    p.add_argument("command", choices=["download", "run", "report", "site", "replay", "serve"])
    a = p.parse_args(argv)
    if a.command == "download":
        from sanad.data.download import download

        download()
    elif a.command == "run":
        from sanad.pipeline import run

        run()
    elif a.command == "report":
        from sanad.report import write

        write()
    elif a.command == "site":
        from sanad.site.build import build

        print(build())
    elif a.command == "replay":
        replay_next()
    else:
        import uvicorn

        uvicorn.run("sanad.api.main:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
