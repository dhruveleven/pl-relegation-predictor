"""Stages:  python model/backtest.py check | tune | test

check  sanity tests            tune  choose settings on 2002-2017
test   score the locked settings on 2018-2025 (run once)
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # parallelism is across seasons instead
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import relegation_model as rm

HERE = rm.ROOT / "model"
RES = HERE / "results"
TUNE, TEST = range(2002, 2018), range(2018, 2026)
# half-life (days), ridge sd, shots-on-target weight. The score is flat for sd above 1 (checked up to 4), so it stops there.
GRID = list(product([200, 300, 450, 700], [0.25, 0.4, 0.6, 1.0], [0.0, 0.15, 0.3, 0.5]))
DRIFTS = [0.0, 0.05, 0.1, 0.15, 0.2]
WORKERS = 8
FEATURES = {"logit_points": ["points_from_17th", "goal_diff"],
            "logit_full": ["points_from_17th", "goal_diff", "sot_share", "prev_ppg", "promoted", "remaining_opp_ppg"]}


def log(msg):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(HERE / "progress.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def snapshot():
    s = pd.read_csv(rm.DATA / f"snapshot_md{rm.MD}.csv")
    return s[s.season_start < 2026].copy()


def tune_season(season):
    todo = rm.split(season)[2]
    res = todo.result.map({"H": 0, "D": 1, "A": 2}).to_numpy()
    out = []
    for hl, sd, w in GRID:
        p = rm.outcome_probs(rm.fit(season, hl, sd, w), todo)
        out.append((season, hl, sd, w, -np.log(p[np.arange(len(res)), res]).mean()))
    return out


def sim_season(args):
    season, cfg, drifts = args
    _, known, todo = rm.split(season)
    f = rm.fit(season, cfg["half_life"], cfg["sd"], cfg["sot_weight"])
    return pd.concat([rm.simulate(f, known, todo, d, seed=season).assign(season_start=season, drift=d) for d in drifts])


def run(fn, jobs, name):
    out = []
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            out.append(fu.result())
            j = futs[fu]
            log(f"  {name}: season {j if isinstance(j, int) else j[0]} done ({i}/{len(jobs)})")
    return out


def to_three(p):
    """Shift the log-odds so a season's probabilities add up to 3."""
    z = np.log(p / (1 - p))
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-z - mid))).sum() < 3 else (lo, mid)
    return 1 / (1 + np.exp(-z - lo))


def logit_predict(s, train_seasons, season, cols):
    tr, te = s[s.season_start.isin(train_seasons)], s[s.season_start == season]
    mdl = make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / 0.3)).fit(tr[cols], tr.relegated)
    return pd.Series(to_three(mdl.predict_proba(te[cols])[:, 1]), te.index)


def score(df, models):
    rows = []
    for m in models:
        top = df.groupby("season_start")[m].rank(ascending=False, method="first") <= 3
        rows.append({"model": m, "correct": int(df.relegated[top].sum()), "of": int(df.relegated.sum()),
                     "log_loss": logloss(df[m], df.relegated).mean(), "brier": ((df[m] - df.relegated) ** 2).mean()})
    return pd.DataFrame(rows)


def check():
    log("CHECK sanity tests")
    t0 = time.time()
    f = rm.fit(2015, 300, 0.25, 0.5)
    log(f"  one fit: {time.time() - t0:.2f}s, home advantage x{np.exp(f['theta'][1]):.2f} goals, rho {f['rho']:.2f}")
    _, known, todo = rm.split(2015)
    n_known = pd.concat([known.home_team, known.away_team]).value_counts()
    log(f"  2015/16: {len(known)} known + {len(todo)} to play, games per team {n_known.min()}-{n_known.max()}")
    p = rm.outcome_probs(f, todo)
    t0 = time.time()
    s = rm.simulate(f, known, todo)
    log(f"  one simulation run (10,000 seasons): {time.time() - t0:.1f}s")
    assert np.allclose(p.sum(1), 1) and abs(s.p_relegated.sum() - 3) < 1e-9
    # With parameter uncertainty removed, simulated points must match the exact match probabilities.
    exact = {t: 0.0 for t in s.team}
    for (h, a), q in zip(zip(todo.home_team, todo.away_team), p):
        exact[h] += 3 * q[0] + q[1]
        exact[a] += 3 * q[2] + q[1]
    s0 = rm.simulate({**f, "cov": np.eye(len(f["theta"])) * 1e-14}, known, todo, sims=20_000)
    gap = (s0.exp_points - s0.points_now - s0.team.map(exact)).abs().max()
    log(f"  simulator vs exact expected points: largest gap {gap:.3f}")
    assert gap < 0.2
    c, h, att, dfn = rm.strengths(f, f["theta"])
    r = pd.Series({t: att[0, f["ix"][t]] + dfn[0, f["ix"][t]] for t in s.team}).sort_values(ascending=False)
    log("  2015/16 strongest: " + ", ".join(r.index[:4]) + " | weakest: " + ", ".join(r.index[-4:]))
    log("CHECK passed")


def tune():
    log(f"TUNE {len(GRID)} settings x {len(TUNE)} seasons (test seasons are not touched)")
    d = pd.DataFrame(sum(run(tune_season, list(TUNE), "match model"), []),
                     columns=["season_start", "half_life", "sd", "sot_weight", "match_log_loss"])
    d.to_csv(RES / "tuning_by_season.csv", index=False)
    g = d.groupby(["half_life", "sd", "sot_weight"], as_index=False).match_log_loss.mean().sort_values("match_log_loss")
    g.to_csv(RES / "tuning_match_model.csv", index=False)
    b = g.iloc[0]
    cfg = {"half_life": int(b.half_life), "sd": float(b.sd), "sot_weight": float(b.sot_weight)}
    m = rm.load()
    base = []
    for s in TUNE:
        fr = m[(m.division == "E0") & (m.season_start < s)].result.value_counts(normalize=True)
        base.append(-np.log(rm.split(s)[2].result.map(fr)).mean())
    log(f"  best: {cfg}, match log loss {b.match_log_loss:.4f} (always guessing average rates: {np.mean(base):.4f})")
    for c in ("half_life", "sd", "sot_weight"):
        log(f"  best score by {c}: " + str(g.groupby(c).match_log_loss.min().round(4).to_dict()))
    s = snapshot()
    p = pd.concat(run(sim_season, [(y, cfg, DRIFTS) for y in TUNE], "simulation"))
    p = p.merge(s[["season_start", "team", "relegated"]], on=["season_start", "team"], validate="m:1")
    ll = logloss(p.p_relegated, p.relegated).groupby(p.drift).mean()
    cfg["drift"] = float(ll.idxmin())
    log(f"  relegation log loss by strength drift: {ll.round(4).to_dict()} -> {cfg['drift']}")
    d = s[s.season_start.isin(TUNE)].merge(p[p.drift == cfg["drift"]][["season_start", "team", "p_relegated"]], on=["season_start", "team"])
    d = d.rename(columns={"p_relegated": "simulation"})
    past = [y for y in range(2000, 2018)]
    for name, cols in FEATURES.items():
        d[name] = pd.concat([logit_predict(d, [y for y in past if y != t], t, cols) for t in TUNE])
    d["bottom3"] = (d.position_md16 >= 18).astype(float)
    log("  tuning-season scores (optimistic for the simulation, as it was tuned here):\n" +
        score(d, ["bottom3", "logit_points", "logit_full", "simulation"]).round(4).to_string(index=False))
    (RES / "locked_settings.json").write_text(json.dumps(cfg, indent=2))
    log("TUNE done, settings locked")


def test():
    cfg = json.loads((RES / "locked_settings.json").read_text())
    log(f"TEST locked settings {cfg} on {TEST[0]}-{TEST[-1]}")
    p = pd.concat(run(sim_season, [(y, cfg, [cfg["drift"]]) for y in TEST], "simulation"))
    s = snapshot()
    d = s.merge(p[["season_start", "team", "p_relegated", "exp_points"]], on=["season_start", "team"]).rename(columns={"p_relegated": "simulation"})
    for name, cols in FEATURES.items():  # refit each year on all earlier seasons only
        d[name] = np.nan
        for y in TEST:
            q = logit_predict(s, range(2000, y), y, cols)
            q.index = s.loc[q.index, "team"]
            sel = d.season_start == y
            d.loc[sel, name] = d.loc[sel, "team"].map(q)
    d["bottom3"] = (d.position_md16 >= 18).astype(float)
    models = ["bottom3", "logit_points", "logit_full", "simulation"]
    assert len(d) == 160 and d[models].notna().all().all()
    sc = score(d, models)
    sc.to_csv(RES / "test_scores.csv", index=False)
    log("  test scores (lower log loss and Brier are better):\n" + sc.round(4).to_string(index=False))
    rng = np.random.default_rng(1)
    seasons = np.array(list(TEST))
    for other in ("logit_points", "logit_full"):
        diff = (logloss(d.simulation, d.relegated) - logloss(d[other], d.relegated)).groupby(d.season_start).mean().loc[seasons].to_numpy()
        bs = rng.choice(diff, (10_000, len(diff))).mean(1)
        log(f"  simulation minus {other}: log loss {diff.mean():+.4f} (95% range {np.quantile(bs, .025):+.4f} to {np.quantile(bs, .975):+.4f}), better in {(diff < 0).sum()} of {len(diff)} seasons")
    for m in models[1:]:
        b = pd.cut(d[m], [-.01, .05, .2, .4, .6, .8, 1])
        c = d.groupby(b, observed=True).agg(teams=("relegated", "size"), predicted=(m, "mean"), actual=("relegated", "mean"))
        log(f"  calibration, {m}:\n" + c.round(2).to_string())
    for y, x in d.groupby("season_start"):
        gone = set(x[x.relegated == 1].team)
        pick = x.nlargest(3, "simulation")
        missed = x[(x.relegated == 1) & ~x.team.isin(pick.team)]
        log(f"  {y}/{(y + 1) % 100:02d} picks: " + ", ".join(f"{'OK' if t in gone else 'x'} {t} {q:.0%}" for t, q in zip(pick.team, pick.simulation)) +
            (" | missed: " + ", ".join(f"{t} {q:.0%}" for t, q in zip(missed.team, missed.simulation)) if len(missed) else ""))
    d[["season", "season_start", "team", "position_md16", "points", "relegated", "final_points", "exp_points"] + models].to_csv(
        RES / "test_predictions.csv", index=False, float_format="%.4f")
    log("TEST done")


if __name__ == "__main__":
    {"check": check, "tune": tune, "test": test}[sys.argv[1]]()
