"""Predict 2026/27 relegation with the locked settings:  python model/predict.py"""
import json

import numpy as np
import pandas as pd

import backtest as bt
import relegation_model as rm

SEASON = 2026


def main():
    cfg = json.loads((bt.RES / "locked_settings.json").read_text())
    s = pd.read_csv(rm.DATA / f"snapshot_md{rm.MD}.csv")
    cols = bt.FEATURES["logit_full"]
    now = s[s.season_start == SEASON].copy()
    now["regression"] = bt.logit_predict(s, range(2000, SEASON), SEASON, cols)

    _, known, todo = rm.split(SEASON)
    fixtures = pd.read_csv(rm.DATA / "fixtures_remaining.csv")
    assert len(known) == 160 and len(todo) == 0 and len(fixtures) == 220
    f = rm.fit(SEASON, cfg["half_life"], cfg["sd"], cfg["sot_weight"])
    sim = rm.simulate(f, known, fixtures, cfg["drift"], sims=20_000, seed=SEASON)
    d = now.merge(sim, on="team").rename(columns={"p_relegated": "simulation"})
    assert (d.points == d.points_now).all() and abs(d.regression.sum() - 3) < 1e-6 and abs(d.simulation.sum() - 3) < 1e-6
    d = d.sort_values("regression", ascending=False)
    d[["team", "position_md16", "points", "goal_diff", "regression", "simulation", "exp_points", "exp_position"] + cols[2:]].to_csv(
        bt.RES / "prediction_2026_27.csv", index=False, float_format="%.4f")
    bt.log("PREDICT 2026/27\n" + d[["team", "position_md16", "points", "regression", "simulation", "exp_points", "exp_position"]].round(3).to_string(index=False))

    # What drives each regression score: feature effect on the log-odds, relative to an average team.
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    tr = s[s.season_start < SEASON]
    sc = StandardScaler().fit(tr[cols])
    m = LogisticRegression(alpha=1 / 0.3).fit(sc.transform(tr[cols]), tr.relegated)
    e = pd.DataFrame(sc.transform(d[cols]) * m.coef_[0], columns=cols, index=d.team)
    bt.log("log-odds effects (positive = more risk)\n" + e.head(8).round(2).to_string())
    bt.log("raw features\n" + d.set_index("team")[cols].head(8).round(2).to_string())


if __name__ == "__main__":
    main()
