"""Team-strength model (Dixon-Coles style) and season simulator.

Everything is computed "as of" the point where each team has played 16 games.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"
MD = 16
WINDOW_YEARS = 4          # how far back training matches go
RHOS = np.linspace(-0.2, 0.1, 31)


@lru_cache(None)
def load():
    m = pd.read_csv(DATA / "matches.csv", parse_dates=["date"], low_memory=False)
    t = pd.read_csv(DATA / "team_matches.csv", usecols=["match_id", "venue", "team_game_no"])
    if (DATA / "odds.csv").exists():
        o = pd.read_csv(DATA / "odds.csv", usecols=["match_id", "mkt_home_goals", "mkt_away_goals"])
        m = m.merge(o, on="match_id", how="left", validate="1:1")
    for v in ("home", "away"):
        m = m.merge(t[t.venue == v][["match_id", "team_game_no"]].rename(columns={"team_game_no": f"{v}_no"}), on="match_id")
    return m


def split(season):
    """Return (training matches, known PL matches this season, PL matches still to play)."""
    m = load()
    pl = m[(m.season_start == season) & (m.division == "E0")]
    is_known = (pl.home_no <= MD) & (pl.away_no <= MD)
    known, todo = pl[is_known], pl[~is_known]
    cutoff = known.date.max()
    past = m[(m.season_start < season) & (m.date > cutoff - pd.DateOffset(years=WINDOW_YEARS))]
    champ = m[(m.season_start == season) & (m.division == "E1") & (m.date <= cutoff)]
    train = pd.concat([past, champ, known])
    assert train.date.max() <= cutoff and not set(train.match_id) & set(todo.match_id), "leakage"
    return train, known, todo


def fit(season, half_life, sd, sot_weight, odds_weight=0.0):
    """Weighted, regularised Poisson regression for attack and defence, solved by Newton's method.

    The target blends goals with shots on target converted at the league's average rate.
    With odds_weight > 0 that is blended again with the goals implied by pre-match odds, where available.
    Teams shrink towards the average of their group: established PL, promoted, or everyone else.
    """
    train, known, _ = split(season)
    cutoff = known.date.max()
    teams = sorted(set(train.home_team) | set(train.away_team))
    ix = {t: i for i, t in enumerate(teams)}
    n, k = len(teams), 6
    h, a = train.home_team.map(ix).to_numpy(), train.away_team.map(ix).to_numpy()
    goals = train[["home_goals", "away_goals"]].to_numpy(float)
    sot = train[["home_sot", "away_sot"]].astype(float)
    grp = [train.season_start, train.division]
    rate = (train.home_goals + train.away_goals).groupby(grp).transform("sum") / sot.sum(axis=1).groupby(grp).transform("sum")
    proxy = sot.to_numpy() * rate.to_numpy()[:, None]
    proxy = np.where(np.isfinite(proxy), proxy, goals)
    y2 = (1 - sot_weight) * goals + sot_weight * proxy
    if odds_weight:
        mkt = train[["mkt_home_goals", "mkt_away_goals"]].to_numpy(float)
        y2 = np.where(np.isfinite(mkt), (1 - odds_weight) * y2 + odds_weight * mkt, y2)
    w = 0.5 ** ((cutoff - train.date).dt.days.to_numpy() / half_life)

    m = load()
    now = set(known.home_team) | set(known.away_team)
    prev = set(m[(m.season_start == season - 1) & (m.division == "E0")].home_team)
    est = np.array([t in now and t in prev for t in teams], float)
    pro = np.array([t in now and t not in prev for t in teams], float)

    N = len(train)
    X = np.zeros((2 * N, k + 2 * n))
    r = np.arange(N)
    for off, att, dfn in ((0, h, a), (N, a, h)):
        X[off + r, 0] = 1
        X[off + r, 2], X[off + r, 3] = est[att], pro[att]
        X[off + r, 4], X[off + r, 5] = -est[dfn], -pro[dfn]
        X[off + r, k + att] = 1
        X[off + r, k + n + dfn] = -1
    X[:N, 1] = 1  # home advantage
    y, ww = np.concatenate([y2[:, 0], y2[:, 1]]), np.concatenate([w, w])
    prec = np.concatenate([[1e-4, 1e-4], np.full(4, 1 / 0.5 ** 2), np.full(2 * n, 1 / sd ** 2)])
    th = np.zeros(X.shape[1])
    th[0] = np.log(np.average(y, weights=ww))
    for _ in range(30):
        mu = np.exp(X @ th)
        H = (X * (ww * mu)[:, None]).T @ X + np.diag(prec)
        step = np.linalg.solve(H, X.T @ (ww * (y - mu)) - prec * th)
        th += step
        if np.abs(step).max() < 1e-8:
            break
    else:
        raise RuntimeError(f"fit did not converge for {season}")

    # Dixon-Coles correction for low scores, estimated on actual goals.
    mu = np.exp(X @ th)
    lh, la = mu[:N, None], mu[N:, None]
    tau = np.ones((N, len(RHOS)))
    for gh, ga, f in ((0, 0, 1 - lh * la * RHOS), (0, 1, 1 + lh * RHOS), (1, 0, 1 + la * RHOS), (1, 1, 1 - RHOS + 0 * lh)):
        s = (goals[:, 0] == gh) & (goals[:, 1] == ga)
        tau[s] = f[s]
    rho = RHOS[np.argmax((w[:, None] * np.log(np.clip(tau, 1e-9, None))).sum(0))]
    return {"theta": th, "cov": np.linalg.inv(H), "rho": rho, "ix": ix, "n": n, "k": k, "est": est, "pro": pro}


def strengths(f, theta):
    """Attack and defence per team; theta may be one vector or a matrix of draws."""
    th, n, k = np.atleast_2d(theta), f["n"], f["k"]
    att = th[:, k:k + n] + th[:, [2]] * f["est"] + th[:, [3]] * f["pro"]
    dfn = th[:, k + n:] + th[:, [4]] * f["est"] + th[:, [5]] * f["pro"]
    return th[:, 0], th[:, 1], att, dfn


def outcome_probs(f, fixtures):
    """Home/draw/away probabilities for each fixture."""
    c, hm, att, dfn = strengths(f, f["theta"])
    h, a = fixtures.home_team.map(f["ix"]).to_numpy(), fixtures.away_team.map(f["ix"]).to_numpy()
    lh, la = np.exp(c + hm + att[0, h] - dfn[0, a]), np.exp(c + att[0, a] - dfn[0, h])
    g = np.arange(13)
    ph = np.exp(g * np.log(lh)[:, None] - lh[:, None] - gammaln(g + 1))
    pa = np.exp(g * np.log(la)[:, None] - la[:, None] - gammaln(g + 1))
    P = ph[:, :, None] * pa[:, None, :]
    r = f["rho"]
    P[:, 0, 0] *= 1 - lh * la * r
    P[:, 0, 1] *= 1 + lh * r
    P[:, 1, 0] *= 1 + la * r
    P[:, 1, 1] *= 1 - r
    P /= P.sum((1, 2), keepdims=True)
    d = np.trace(P, axis1=1, axis2=2)
    hw = np.tril(P, -1).sum((1, 2))
    return np.column_stack([hw, d, 1 - hw - d])


def simulate(f, known, fixtures, drift=0.0, sims=10_000, seed=0, full=False):
    """Play out the season `sims` times. Returns one row per team with P(relegated).

    With full=True, also returns every simulated final position and points total (sims x teams).
    """
    rng = np.random.default_rng(seed)
    teams = sorted(set(known.home_team) | set(known.away_team))
    tix = {t: i for i, t in enumerate(teams)}
    pts, gd, gf = (np.zeros((sims, 20)) for _ in range(3))

    def add(hi, ai, hg, ag):
        for j in range(len(hi)):
            x, y = hg[..., j], ag[..., j]
            pts[:, hi[j]] += 3 * (x > y) + (x == y)
            pts[:, ai[j]] += 3 * (y > x) + (x == y)
            gd[:, hi[j]] += x - y
            gd[:, ai[j]] += y - x
            gf[:, hi[j]] += x
            gf[:, ai[j]] += y
    add(known.home_team.map(tix).to_numpy(), known.away_team.map(tix).to_numpy(),
        known.home_goals.to_numpy(), known.away_goals.to_numpy())
    now = pts[0].copy()

    # Each simulated season uses its own draw of team strengths, so rating uncertainty carries through.
    L = np.linalg.cholesky(f["cov"])
    draws = f["theta"] + rng.standard_normal((sims, len(f["theta"]))) @ L.T
    c, hm, att, dfn = strengths(f, draws)
    att, dfn = att + rng.normal(0, drift, att.shape), dfn + rng.normal(0, drift, dfn.shape)
    h, a = fixtures.home_team.map(f["ix"]).to_numpy(), fixtures.away_team.map(f["ix"]).to_numpy()
    lh = np.exp((c + hm)[:, None] + att[:, h] - dfn[:, a])
    la = np.exp(c[:, None] + att[:, a] - dfn[:, h])
    hg, ag = rng.poisson(lh), rng.poisson(la)
    r, todo = f["rho"], np.ones(lh.shape, bool)
    top = 1 + abs(r) * np.maximum(1, np.maximum(lh * la, np.maximum(lh, la)))
    while todo.any():  # rejection sampling applies the low-score correction exactly
        tau = np.ones(lh.shape)
        tau = np.where((hg == 0) & (ag == 0), 1 - lh * la * r, tau)
        tau = np.where((hg == 0) & (ag == 1), 1 + lh * r, tau)
        tau = np.where((hg == 1) & (ag == 0), 1 + la * r, tau)
        tau = np.where((hg == 1) & (ag == 1), 1 - r, tau)
        todo &= rng.random(lh.shape) * top > tau
        hg[todo], ag[todo] = rng.poisson(lh[todo]), rng.poisson(la[todo])
    add(fixtures.home_team.map(tix).to_numpy(), fixtures.away_team.map(tix).to_numpy(), hg, ag)

    score = pts * 1e6 + gd * 1e3 + gf + rng.random(pts.shape) * 0.5
    rank = (-score).argsort(1).argsort(1) + 1
    out = pd.DataFrame({"team": teams, "points_now": now, "p_relegated": (rank >= 18).mean(0),
                         "exp_points": pts.mean(0), "exp_position": rank.mean(0)})
    return (out, rank, pts) if full else out
