"""End-to-end run: data -> features -> models -> validation -> IFRS 9 -> monitoring -> evidence files."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from sanad import features, leakage, registry
from sanad.config import cfg, path
from sanad.data import download, macro, quality, warehouse
from sanad.ifrs9 import staging
from sanad.ifrs9.ecl import ECLEngine
from sanad.macro import satellite
from sanad.models import lifetime, metrics, pd_model
from sanad.models.severity import Severity, charge_offs
from sanad.models.severity import evaluate as evaluate_severity
from sanad.monitoring import drift, replay

SHOCK_PEAKS = [3.5, 4.2, 5, 6, 7, 8, 9, 10]


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, float | np.floating):
        return None if not np.isfinite(o) else float(o)
    return o


def _round(o):
    """Ten significant digits: evidence files then stay identical from one machine to another."""
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    return float(f"{o:.10g}") if isinstance(o, float) else o


def write(name: str, obj) -> None:
    f = path("artifacts", "evidence", f"{name}.json")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(_round(_clean(obj)), indent=1))


_START = time.time()


def say(msg) -> None:
    print(f"[{time.time() - _START:6.0f}s] {msg}", flush=True)


def size_band(amount):
    return pd.cut(amount, [0, 50e3, 150e3, 350e3, 1e6, 5e6], labels=["≤50k", "50–150k", "150–350k", "350k–1M", ">1M"])


def segment_performance(df: pd.DataFrame, p) -> list[dict]:
    d = df.assign(p=p, size_band=size_band(df["amount"]).astype(str))
    out = []
    for c in ("program", "size_band", "business_age", "sector"):
        for k, g in d.groupby(c):
            if len(g) >= 2000:
                out.append(dict(dimension=c, value=k, n=len(g), auc=metrics.auc(g.y12.astype(int), g.p),
                                **drift.actual_vs_expected(int(g.y12.sum()), g.p.sum())))
    return out


def loss_check(con, t, df, p) -> dict:
    """Twelve-month gross loss predicted on date t against what was charged off afterwards, in dollars."""
    s = Severity().fit(charge_offs(con, until=pd.Timestamp(t).date()))
    mid = df.assign(age_months=df["age_months"] + 6)
    return dict(as_of=t, predicted=float((p * s.predict(mid) * df["amount"]).sum()), actual=float(df["loss12"].sum()),
                exposure=float(df["amount"].sum()))


def recorded(con) -> pd.DataFrame:
    return con.execute("SELECT loan_id, term_recorded, exit_date, cause, loss_amount FROM loans").df().set_index("loan_id")


def stage_book(con, df, model) -> pd.DataFrame:
    df = df.copy()
    df["pd12"] = model.predict(df)
    df["pd12_orig"] = model.predict(features.origination_view(con, df))
    df["term_recorded"] = recorded(con)["term_recorded"].reindex(df["loan_id"]).to_numpy()
    return df


def run() -> None:
    c, now = cfg(), cfg()["data_as_of"]
    say("download and verify source files")
    download.download()
    con = warehouse.connect()
    book_stats = warehouse.build(con)
    checks = quality.run(con)
    write("data", dict(stats=book_stats, checks=checks))
    say(f"warehouse: {book_stats['loans']:,} loans, {book_stats['charge_offs']:,} charge-offs")
    features.build_segment_history(con)
    store = pd_model.SnapshotStore(con)

    say("leakage study")
    write("leakage", leakage.study(con, store))

    say("walk-forward backtest")
    losses, kept, calib, segs = [], {}, {}, {}

    def on_fold(t, te, preds, row):
        kept[t] = preds
        losses.append(loss_check(con, t, te, preds["gbm"]))
        calib[t] = {k: metrics.calibration_table(te["y12"], p) for k, p in preds.items()}
        say(f"  {t}: scorecard {row['scorecard']['auc']:.3f}, challenger {row['gbm']['auc']:.3f}")

    folds, decision = pd_model.backtest(store, on_fold)
    champion = decision["champion"]
    last = c["pd"]["backtest_dates"][-1]
    if champion != "gbm":
        losses = [loss_check(con, t, store(t), kept[t][champion]) for t in kept]
    segs = segment_performance(store(last), kept[last][champion])
    write("backtest", dict(folds=folds, decision=decision, calibration=calib, losses=losses, segments=segs))
    say(f"champion: {champion} ({decision})")

    say("severity, macro, lifetime")
    cut = pd.Timestamp(c["severity"]["test_from"]) - pd.Timedelta(days=1)
    tr = charge_offs(con, until=cut.date())
    write("severity", evaluate_severity(charge_offs(con, after=cut.date()), Severity().fit(tr), tr))
    old, new = satellite.indices(con)
    sat = satellite.fit(old, new)
    u = macro.quarterly()["unrate"]
    write("macro", dict(satellite=vars(sat), test=satellite.out_of_time(new, sat),
                        index=[dict(quarter=str(q), index=v, unemployment=u[q], period=k)
                               for k, d in (("2001-2011", old), ("2012-", new)) for q, v in d["index"].items()]))
    ex = recorded(con)
    cohort_dates = [t for t in c["pd"]["backtest_dates"] if t <= "2019-06-30"]
    fade_fit = [(t, store(t), kept[t][champion]) for t in cohort_dates[:3]]
    fade = lifetime.estimate_fade(con, fade_fit, now)
    life = []
    for t in cohort_dates:
        df, p = store(t), kept[t][champion]
        tab = lifetime.LifeTables.fit(con, t, fade["fade"])
        seg, age, yrs = lifetime.segment(df), (df["age_months"] / 3).astype(int).to_numpy(), 7
        m = tab.marginal(seg, age, p, 4 * yrs).sum(0).cumsum()[3::4]
        naive = tab.marginal(seg, age, p, 4 * yrs, ignore_prepayment=True).sum(0).cumsum()[3::4]
        x = ex.loc[df["loan_id"]]
        mo = ((pd.to_datetime(x.exit_date) - pd.Timestamp(t)).dt.days / 30.44).to_numpy()
        act = [int(((x.cause.to_numpy() == 1) & (mo <= 12 * y)).sum()) for y in range(1, yrs + 1)]
        life.append(dict(as_of=t, loans=len(df), actual=act, predicted=m.tolist(), ignoring_prepayment=naive.tolist(),
                         used_to_fit_fade=t in cohort_dates[:3]))
    write("lifetime", dict(fade=fade, cohorts=life))

    say("staging check on the last fully observed year")
    prev_model = pd_model.fit_at(store, last, champion)
    prev = stage_book(con, store(last), prev_model)
    prev["stage"] = staging.allocate(prev.pd12, prev.pd12_orig)        # recorded maturity not usable in a backtest
    g = prev.groupby("stage").agg(loans=("y12", "size"), charge_offs=("y12", "sum"), rate=("y12", "mean"),
                                  predicted=("pd12", "mean"))
    write("staging", dict(as_of=last, by_stage=g.reset_index().to_dict("records"),
                          capture=float(g.charge_offs.get(2, 0) / g.charge_offs.sum())))

    say("monitoring replay")
    ref_t = pd_model.years_back(last, 1)
    ref = store(ref_t)
    season = replay.seasonality(con, last)
    months = pd.date_range(last, pd.Timestamp(now) - pd.offsets.MonthEnd(1), freq="ME")
    ref_p = prev_model.predict(ref)
    ranges = drift.training_ranges(pd_model.training_set(store, pd_model.years_back(last, 2)))
    rows = replay.cumulative([replay.step(con, prev_model, ref, ref_p, t, season, ranges) for t in months])
    write("monitoring", dict(model_as_of=last, reference=ref_t, seasonality=season.tolist(), months=rows))
    say(f"  cumulative actual/expected: {rows[-1]['cumulative']['ratio']:.2f}")

    say("fit production models")
    final = pd_model.fit_at(store, now, champion)
    demo_card = pd_model.fit_at(store, now, "scorecard") if champion != "scorecard" else final
    sev = Severity().fit(charge_offs(con))
    tables = lifetime.LifeTables.fit(con, now, fade["fade"])
    book = stage_book(con, features.snapshot(con, now), final)
    cal_q = pd.period_range(pd.Period(now, "Q") - 3, pd.Period(now, "Q"), freq="Q")
    engine = dict(history=u.loc[: pd.Period(now, "Q")].iloc[-8:], reference_u=float(u.reindex(cal_q - sat.lag).mean()),
                  prime=float(macro.monthly()["prime"].iloc[-1]), stage3_pd=staging.stage3_pd(con))
    say("expected credit loss on the live book")
    main = ECLEngine(tables, sev, sat, **engine)

    def stages(factor):
        return staging.allocate((book["pd12"] * factor).clip(upper=1), book["pd12_orig"],
                                book["age_months"] - book["term_recorded"], book["term_recorded"] % 12 != 0)

    book["stage"] = stages(main.forward_factor())
    res = main.run(book)
    book = book.join(res)
    keep = ["loan_id", "amount", "guarantee_pct", "program", "sector", "state", "business_age", "age_months",
            "term_recorded", "pd12", "pd12_orig", "stage", *res.columns]
    book[keep].to_parquet(path("artifacts", "ecl_book.parquet"), index=False)
    con.register("_b", book[keep])
    con.execute("CREATE OR REPLACE TABLE ecl_results AS SELECT * FROM _b")
    con.unregister("_b")

    say("sensitivities")
    sens = {}
    for name, s in (("no link (as since 2012)", 0.0), ("half", 0.5), ("crisis link (used)", 1.0)):
        alt = ECLEngine(tables, sev, sat, **engine, beta_scale=s)
        r = alt.run(book.assign(stage=stages(alt.forward_factor()))) if s != 1.0 else res
        sens[name] = dict(gross=float(r.ecl.sum()), net=float(r.ecl_net.sum()))
    lifetime_all = main.run(book.assign(stage=book["stage"].clip(lower=2)))
    shocks, saved = [], cfg()["scenarios"]
    try:
        for peak in SHOCK_PEAKS:
            base = saved["baseline"]["unemployment"][0]
            ramp = [base + (peak - base) * min(1, (k + 1) / 6) for k in range(8)]
            cfg()["scenarios"] = {"baseline": saved["baseline"] | {"weight": 0.0},
                                  "shock": {"weight": 1.0, "unemployment": ramp}}
            shifted = book.assign(stage=stages(main.forward_factor()))
            r = main.run(shifted)
            shocks.append(dict(peak=peak, path=ramp, gross=float(r.ecl.sum()), net=float(r.ecl_net.sum()),
                               by_stage=r.ecl.groupby(shifted["stage"]).sum().to_dict(),
                               loans_by_stage=shifted["stage"].value_counts().to_dict()))
    finally:
        cfg()["scenarios"] = saved

    def agg(by):
        x = book.assign(size_band=size_band(book["amount"]).astype(str)).groupby(by)
        return x.agg(loans=("ead", "size"), ead=("ead", "sum"), pd12=("pd12", "mean"), pd_life=("pd_life", "mean"),
                     ecl=("ecl", "sum"), ecl_net=("ecl_net", "sum"), ecl12=("ecl12", "sum")).reset_index().to_dict("records")

    write("ecl", dict(as_of=now, by_stage=agg("stage"), by_program=agg("program"), by_sector=agg("sector"),
                      by_state=agg("state"), by_size=agg("size_band"), by_age=agg("business_age"),
                      scenarios={n: dict(weight=s["weight"], path=s["unemployment"], gross=float(book[f"ecl_{n}"].sum()))
                                 for n, s in saved.items()},
                      totals=dict(loans=len(book), ead=float(book.ead.sum()), ecl=float(book.ecl.sum()),
                                  ecl_net=float(book.ecl_net.sum()), ecl12=float(book.ecl12.sum()),
                                  all_lifetime=float(lifetime_all.ecl.sum())),
                      sensitivity=sens, shocks=shocks, engine={k: engine[k] for k in ("reference_u", "prime", "stage3_pd")}
                      | dict(forward_factor=main.forward_factor())))

    say("explanations and registry")
    evidence = dict(champion=champion, decision=decision, last_year=folds[-1][champion], monitoring=rows[-1]["cumulative"])
    if champion == "gbm":
        smp = book.sample(20_000, random_state=c["seed"])
        contrib = np.abs(final.ranker.contributions(smp)).mean(0)
        imp = dict(zip(final.ranker.features, (contrib / contrib.sum()).tolist(), strict=True))
    else:
        imp = {k: v / sum(final.ranker.iv.values()) for k, v in final.ranker.iv.items()}
    write("importance", dict(sorted(imp.items(), key=lambda kv: -kv[1])))
    snap_rates = {f: features.segment_rates(con, now, s).to_dict() for f, s in features.SEGMENTS.items()}
    bundle = _clean(dict(as_of=now, pd=final.to_dict(), scorecard=demo_card.to_dict(), severity=sev.to_dict(),
                         tables=tables.to_dict(), satellite=vars(sat), segment_rates=snap_rates,
                         engine=dict(history={str(k): v for k, v in engine["history"].items()},
                                     reference_u=engine["reference_u"], prime=engine["prime"], stage3_pd=engine["stage3_pd"]),
                         score_deciles=np.quantile(book.pd12, np.linspace(0.1, 0.9, 9)).tolist()))
    man = registry.save(f"{now}-{champion}", bundle, _clean(evidence))
    say(f"registered model {man['version']}")
    con.close()
