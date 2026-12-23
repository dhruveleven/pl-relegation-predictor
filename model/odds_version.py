"""Betting-odds versions of both models:  python model/odds_version.py tune | test | predict

Same seasons, simulator and scoring as backtest.py; the only change is the odds.
Results go to model/results/odds/ and the original results are left alone.
"""
import sys

import backtest as bt  # first: sets the thread limit before numpy loads
import json
from itertools import product

import numpy as np
import pandas as pd

import relegation_model as rm

OUT = bt.RES / "odds"
GRID = list(product([60, 120, 200, 300, 450], [0.4, 1.0], [0.0, 0.15], [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]))
KEYS = ["half_life", "sd", "sot_weight", "odds_weight"]
COLS = bt.FEATURES["logit_full"] + ["market_rating"]
MODELS = ["bottom3", "logit_full", "logit_odds", "simulation", "simulation_odds"]


def tune_season(season):
    todo = rm.split(season)[2]
    res = todo.result.map({"H": 0, "D": 1, "A": 2}).to_numpy()
    r = np.arange(len(res))
    return [(season, *g, -np.log(rm.outcome_probs(rm.fit(season, *g), todo)[r, res]).mean()) for g in GRID]


def sim_season(args):
    season, cfg, drifts = args
    _, known, todo = rm.split(season)
    f = rm.fit(season, *[cfg[k] for k in KEYS])
    return pd.concat([rm.simulate(f, known, todo, d, seed=season).assign(season_start=season, drift=d) for d in drifts])


def market_rating(season, half_life=60):
    """Opponent- and venue-adjusted goal supremacy per team from odds of matches known at matchday 16."""
    known = rm.split(season)[1].dropna(subset=["mkt_home_goals"])
    teams = sorted(set(known.home_team) | set(known.away_team))
    assert len(teams) == 20 and len(known) >= 150, (season, len(known))
    ix = {t: i for i, t in enumerate(teams)}
    X = np.zeros((len(known), 21))
    r = np.arange(len(known))
    X[r, known.home_team.map(ix)], X[r, known.away_team.map(ix)], X[:, 20] = 1, -1, 1
    w = 0.5 ** ((known.date.max() - known.date).dt.days.to_numpy() / half_life)
    A = (X * w[:, None]).T @ X + np.eye(21) * 1e-6
    b = np.linalg.solve(A, X.T @ (w * (known.mkt_home_goals - known.mkt_away_goals).to_numpy()))
    return pd.DataFrame({"season_start": season, "team": teams, "market_rating": b[:20] - b[:20].mean()})


def snapshot():
    s = pd.read_csv(rm.DATA / f"snapshot_md{rm.MD}.csv")
    r = pd.concat([market_rating(y) for y in range(2000, 2027)])
    s = s.merge(r, on=["season_start", "team"], how="left", validate="1:1")
    assert s.market_rating.notna().all()
    s["bottom3"] = (s.position_md16 >= 18).astype(float)
    return s


def tune():
    bt.log(f"ODDS TUNE {len(GRID)} settings x {len(bt.TUNE)} seasons (test seasons are not touched)")
    d = pd.DataFrame(sum(bt.run(tune_season, list(bt.TUNE), "match model"), []), columns=["season_start", *KEYS, "match_log_loss"])
    d.to_csv(OUT / "tuning_by_season.csv", index=False)
    g = d.groupby(KEYS, as_index=False).match_log_loss.mean().sort_values("match_log_loss")
    g.to_csv(OUT / "tuning_match_model.csv", index=False)
    cfg = {k: float(g.iloc[0][k]) for k in KEYS}
    bt.log(f"  best: {cfg}, match log loss {g.iloc[0].match_log_loss:.4f}; best without odds {g[g.odds_weight == 0].match_log_loss.min():.4f}")
    for c in KEYS:
        bt.log(f"  best score by {c}: " + str(g.groupby(c).match_log_loss.min().round(4).to_dict()))
    s = snapshot()
    s = s[s.season_start < 2018]
    p = pd.concat(bt.run(sim_season, [(y, cfg, bt.DRIFTS) for y in bt.TUNE], "simulation"))
    p = p.merge(s[["season_start", "team", "relegated"]], on=["season_start", "team"], validate="m:1")
    ll = bt.logloss(p.p_relegated, p.relegated).groupby(p.drift).mean()
    cfg["drift"] = float(ll.idxmin())
    bt.log(f"  relegation log loss by drift: {ll.round(4).to_dict()} -> {cfg['drift']}")
    q = p[p.drift == cfg["drift"]][["season_start", "team", "p_relegated"]].rename(columns={"p_relegated": "simulation_odds"})
    d = s.merge(q, on=["season_start", "team"])
    for name, cols in (("logit_full", COLS[:-1]), ("logit_odds", COLS)):
        d[name] = np.nan
        for t in bt.TUNE:
            x = bt.logit_predict(s, [y for y in range(2000, 2018) if y != t], t, cols)
            x.index = s.loc[x.index, "team"]
            d.loc[d.season_start == t, name] = d.loc[d.season_start == t, "team"].map(x)
    bt.log("  tuning-season scores:\n" + bt.score(d, ["bottom3", "logit_full", "logit_odds", "simulation_odds"]).round(4).to_string(index=False))
    (OUT / "locked_settings.json").write_text(json.dumps(cfg, indent=2))
    bt.log("ODDS TUNE done, settings locked")


def test():
    cfg = json.loads((OUT / "locked_settings.json").read_text())
    bt.log(f"ODDS TEST {cfg}")
    s = snapshot()
    old = pd.read_csv(bt.RES / "test_predictions.csv")[["season_start", "team", "logit_full", "simulation"]]
    p = pd.concat(bt.run(sim_season, [(y, cfg, [cfg["drift"]]) for y in bt.TEST], "simulation"))
    d = s.merge(old, on=["season_start", "team"], validate="1:1").merge(
        p[["season_start", "team", "p_relegated"]].rename(columns={"p_relegated": "simulation_odds"}), on=["season_start", "team"])
    for name, cols in (("recheck", COLS[:-1]), ("logit_odds", COLS)):
        d[name] = np.nan
        for y in bt.TEST:
            x = bt.logit_predict(s, range(2000, y), y, cols)
            x.index = s.loc[x.index, "team"]
            d.loc[d.season_start == y, name] = d.loc[d.season_start == y, "team"].map(x)
    assert (d.recheck - d.logit_full).abs().max() < 1e-3, "original regression no longer reproduces"
    assert len(d) == 160 and d[MODELS].notna().all().all()
    sc = bt.score(d, MODELS)
    sc.to_csv(OUT / "test_scores.csv", index=False)
    bt.log("  test scores:\n" + sc.round(4).to_string(index=False))
    rng = np.random.default_rng(1)
    for new, ref in (("logit_odds", "logit_full"), ("simulation_odds", "simulation"), ("simulation_odds", "logit_odds"), ("simulation_odds", "logit_full")):
        diff = (bt.logloss(d[new], d.relegated) - bt.logloss(d[ref], d.relegated)).groupby(d.season_start).mean().to_numpy()
        bs = rng.choice(diff, (10_000, len(diff))).mean(1)
        bt.log(f"  {new} minus {ref}: {diff.mean():+.4f} (95% range {np.quantile(bs, .025):+.4f} to {np.quantile(bs, .975):+.4f}), better in {(diff < 0).sum()}/{len(diff)} seasons; by season {diff.round(3).tolist()}")
    for m in ("logit_odds", "simulation_odds"):
        b = pd.cut(d[m], [-.01, .05, .2, .4, .6, .8, 1])
        bt.log(f"  calibration, {m}:\n" + d.groupby(b, observed=True).agg(teams=("relegated", "size"), predicted=(m, "mean"), actual=("relegated", "mean")).round(2).to_string())
    big = d[(d.relegated == 1) | (d[MODELS[1:]].max(axis=1) > .5)]
    bt.log("  relegated teams and strong picks:\n" + big[["season", "team", "relegated"] + MODELS[1:]].round(2).to_string(index=False))
    d[["season", "season_start", "team", "position_md16", "points", "relegated", "market_rating"] + MODELS].to_csv(OUT / "test_predictions.csv", index=False, float_format="%.4f")
    bt.log("ODDS TEST done")


def predict():
    cfg = json.loads((OUT / "locked_settings.json").read_text())
    s = snapshot()
    now = s[s.season_start == 2026].copy()
    now["logit_odds"] = bt.logit_predict(s, range(2000, 2026), 2026, COLS)
    known = rm.split(2026)[1]
    fx = pd.read_csv(rm.DATA / "fixtures_remaining.csv")
    assert len(known) == 160 and len(fx) == 220
    sim = rm.simulate(rm.fit(2026, *[cfg[k] for k in KEYS]), known, fx, cfg["drift"], sims=20_000, seed=2026)
    old = pd.read_csv(bt.RES / "prediction_2026_27.csv")[["team", "regression", "simulation"]]
    d = now.merge(sim, on="team").rename(columns={"p_relegated": "simulation_odds"}).merge(old, on="team")
    d["market_rank"] = d.market_rating.rank(ascending=False).astype(int)
    d = d.sort_values("logit_odds", ascending=False).rename(columns={"logit_odds": "regression_odds"})
    cols = ["team", "position_md16", "points", "market_rank", "regression", "regression_odds", "simulation", "simulation_odds", "exp_points"]
    assert len(d) == 20 and abs(d.regression_odds.sum() - 3) < 1e-6 and abs(d.simulation_odds.sum() - 3) < 1e-6
    d[cols].to_csv(OUT / "prediction_2026_27.csv", index=False, float_format="%.4f")
    bt.log("ODDS PREDICT 2026/27\n" + d[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"tune": tune, "test": test, "predict": predict}[sys.argv[1]]()
