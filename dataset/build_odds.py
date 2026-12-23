"""Add pre-match betting odds as dataset/odds.csv (one row per match in matches.csv).

Usage:  python dataset/build_odds.py [--cache DIR]     (same cache as build_dataset.py)

Uses the market-average 1X2 odds where published, otherwise the mean of the bookmakers listed.
Closing odds are not used, because older seasons do not have them.
"""
import argparse
import io
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

import build_dataset as bd

BOOKS = ["B365", "BW", "BF", "BFD", "BV", "PP", "SKB", "BS", "GB", "IW", "LB", "PS", "P", "SB", "SJ", "SO", "SY", "VC", "WH", "BMGM", "CL", "1XB"]
RHO = -0.05


def load(cache, year, div):
    code = f"{year % 100:02d}{(year + 1) % 100:02d}"
    text = bd.decode(bd.fetch(f"https://football-data.co.uk/mmz4281/{code}/{div}.csv", cache / f"{code}_{div}.csv"))
    d = pd.read_csv(io.StringIO(text), usecols=range(len(text.splitlines()[0].split(","))), index_col=False)
    d = d.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    num = d.apply(pd.to_numeric, errors="coerce")
    out = pd.DataFrame({"match_id": [f"{year}-{div}-{h}-{a}".replace(" ", "_") for h, a in
                                     zip(d.HomeTeam.str.strip(), d.AwayTeam.str.strip())]}, index=d.index)
    for s in "HDA":
        books = [b + s for b in BOOKS if all(b + x in num for x in "HDA")]
        mean = num[books].where(num[books] > 1).mean(axis=1) if books else pd.Series(np.nan, d.index)
        avg = next((num[p + s] for p in ("Avg", "BbAv") if p + s in num), pd.Series(np.nan, d.index))
        out[f"odds_{s}"] = avg.where(avg > 1).fillna(mean)
    return out


def probs(lh, la):
    g = np.arange(13)
    ph = np.exp(g * np.log(lh)[:, None] - lh[:, None] - gammaln(g + 1))
    pa = np.exp(g * np.log(la)[:, None] - la[:, None] - gammaln(g + 1))
    P = ph[:, :, None] * pa[:, None, :]
    P[:, 0, 0] *= 1 - lh * la * RHO
    P[:, 0, 1] *= 1 + lh * RHO
    P[:, 1, 0] *= 1 + la * RHO
    P[:, 1, 1] *= 1 - RHO
    P /= P.sum((1, 2), keepdims=True)
    hw = np.tril(P, -1).sum((1, 2))
    return np.column_stack([hw, 1 - hw - np.trace(P, axis1=1, axis2=2)])


def implied_goals(ph, pa):
    """Expected goals for each side whose Poisson win probabilities match the market's."""
    target = np.column_stack([ph, pa])
    x = 0.25 + 0.9 * (ph - pa)[:, None] * np.array([1, -1])  # start from the favourite, so big mismatches converge
    f = lambda z: probs(np.exp(z[:, 0]), np.exp(z[:, 1])) - target
    for _ in range(40):
        r = f(x)
        if np.abs(r).max() < 1e-9:
            break
        J = np.stack([(f(x + np.eye(2)[i] * 1e-5) - r) / 1e-5 for i in (0, 1)], axis=2)
        x = np.clip(x - np.clip(np.linalg.solve(J, r[:, :, None])[:, :, 0], -0.5, 0.5), np.log(0.02), np.log(7))
    return np.exp(x), np.abs(f(x)).max(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "pl_relegation_cache")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    jobs = [(y, d) for y in range(bd.FIRST, bd.CURRENT + 1) for d in bd.DIVS]
    with ThreadPoolExecutor(4) as ex:
        o = pd.concat(ex.map(lambda j: load(a.cache, *j), jobs), ignore_index=True)
    m = pd.read_csv(bd.OUT / "matches.csv", low_memory=False)
    o = m[["match_id", "season_start", "division", "home_goals", "away_goals", "result"]].merge(o, on="match_id", how="left", validate="1:1")
    inv = 1 / o[["odds_H", "odds_D", "odds_A"]]
    margin = inv.sum(axis=1, min_count=3)
    bad = margin.notna() & ~margin.between(1.0, 1.25)
    print("rows with implausible margin, treated as missing:", int(bad.sum()))
    ok = margin.notna() & ~bad
    for s in "HDA":
        o[f"p_{s}"] = (inv[f"odds_{s}"] / margin).where(ok)
    lam, err = implied_goals(o.p_H[ok].to_numpy(), o.p_A[ok].to_numpy())
    assert err.max() < 1e-6, f"conversion error {err.max()}"
    o.loc[ok, ["mkt_home_goals", "mkt_away_goals"]] = lam
    cov = ok.groupby([o.season_start, o.division]).mean().unstack()
    print("share of matches with odds, where below 100%:\n", cov[(cov < 1).any(axis=1)].round(3).to_string())
    c = o[ok]
    print("average goals: market", c[["mkt_home_goals", "mkt_away_goals"]].mean().round(2).tolist(), "actual", c[["home_goals", "away_goals"]].mean().round(2).tolist())
    print("average probability H/D/A:", c[["p_H", "p_D", "p_A"]].mean().round(3).tolist(), "actual", c.result.value_counts(normalize=True)[["H", "D", "A"]].round(3).tolist())
    keep = ["match_id", "odds_H", "odds_D", "odds_A", "p_H", "p_D", "p_A", "mkt_home_goals", "mkt_away_goals"]
    o.loc[~ok, keep[1:]] = np.nan
    o[keep].to_csv(bd.OUT / "odds.csv", index=False, float_format="%.4f")
    print("saved odds.csv", len(o), "rows;", o[o.match_id == "2026-E0-Arsenal-Coventry"][keep].round(3).to_dict("records"))


if __name__ == "__main__":
    main()
