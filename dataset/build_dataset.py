"""Build the relegation dataset from football-data.co.uk and the FPL fixtures feed.

Usage:  python build_dataset.py [--cache DIR] [--matchday 16]

Downloads are cached in --cache (default: a temp folder); delete it to refresh.
Betting odds and points deductions are deliberately excluded.
"""
import argparse
import http.client
import io
import json
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
FIRST, CURRENT = 1999, 2026  # season start years; 1999 only supplies "previous season" features
DIVS = {"E0": "Premier League", "E1": "Championship"}
SEASON_GAMES = {"E0": 380, "E1": 552}
FPL_NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Hull City": "Hull",
             "Ipswich Town": "Ipswich", "Coventry City": "Coventry"}
STATS = {"FTHG": "home_goals", "FTAG": "away_goals", "FTR": "result",
         "HTHG": "ht_home_goals", "HTAG": "ht_away_goals", "HTR": "ht_result",
         "Referee": "referee", "HS": "home_shots", "AS": "away_shots",
         "HST": "home_sot", "AST": "away_sot", "HF": "home_fouls", "AF": "away_fouls",
         "HC": "home_corners", "AC": "away_corners", "HY": "home_yellows", "AY": "away_yellows",
         "HR": "home_reds", "AR": "away_reds", "HxG": "home_xg", "AxG": "away_xg"}
TEXT = {"result", "ht_result", "referee"}


def label(year):
    return f"{year}/{(year + 1) % 100:02d}"


def fetch(url, path):
    for attempt in range(4):
        if path.exists():
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            path.write_bytes(urllib.request.urlopen(req, timeout=10).read())
        except (OSError, http.client.HTTPException):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    return path.read_bytes()


def decode(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def load_division(cache, year, div):
    code = f"{year % 100:02d}{(year + 1) % 100:02d}"
    raw = fetch(f"https://football-data.co.uk/mmz4281/{code}/{div}.csv", cache / f"{code}_{div}.csv")
    # Some old files have rows with extra trailing commas, so read only the header's columns.
    text = decode(raw)
    n_cols = len(text.splitlines()[0].split(","))
    df = pd.read_csv(io.StringIO(text), usecols=range(n_cols), index_col=False)
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    dates = df["Date"].astype(str).str.strip()
    out = pd.DataFrame({
        "season": label(year), "season_start": year, "division": div,
        "date": [pd.to_datetime(d, format="%d/%m/%Y" if len(d) == 10 else "%d/%m/%y") for d in dates],
        "home_team": df["HomeTeam"].str.strip().values, "away_team": df["AwayTeam"].str.strip().values})
    for src, dst in STATS.items():
        col = df[src].values if src in df else None
        out[dst] = col if dst in TEXT else pd.to_numeric(pd.Series(col, index=out.index, dtype=object), errors="coerce")
    return out


def to_team_rows(m):
    """Two rows per match, one from each team's side."""
    pairs = ["goals", "shots", "sot", "corners", "fouls", "yellows", "reds", "xg"]
    sides = []
    for me, opp in (("home", "away"), ("away", "home")):
        t = m[["match_id", "season", "season_start", "division", "date"]].copy()
        t["team"], t["opponent"], t["venue"] = m[f"{me}_team"], m[f"{opp}_team"], me
        for p in pairs:
            t[f"{p}_for"], t[f"{p}_against"] = m[f"{me}_{p}"], m[f"{opp}_{p}"]
        sides.append(t)
    t = pd.concat(sides).sort_values(["season_start", "division", "team", "date"], ignore_index=True)
    gd = t["goals_for"] - t["goals_against"]
    t["points"] = (gd > 0) * 3 + (gd == 0) * 1
    g = t.groupby(["season_start", "division", "team"])
    t.insert(5, "team_game_no", g.cumcount() + 1)
    t["cum_points"] = g["points"].cumsum()
    t["cum_goal_diff"] = gd.groupby([t["season_start"], t["division"], t["team"]]).cumsum()
    return t


def table(t):
    """League table (points, goal difference, goals scored) from team rows."""
    k = ["season", "season_start", "division", "team"]
    r = t.assign(win=t.points == 3, draw=t.points == 1, loss=t.points == 0).groupby(k, as_index=False).agg(
        played=("points", "size"), wins=("win", "sum"), draws=("draw", "sum"), losses=("loss", "sum"),
        goals_for=("goals_for", "sum"), goals_against=("goals_against", "sum"), points=("points", "sum"))
    r["goal_diff"] = r.goals_for - r.goals_against
    r = r.sort_values(["season_start", "division", "points", "goal_diff", "goals_for"],
                      ascending=[True, True, False, False, False], ignore_index=True)
    r["position"] = r.groupby(["season_start", "division"]).cumcount() + 1
    return r


def snapshot(t, final, fixtures, n):
    """One row per PL team-season using only its first n games, plus the season's outcome."""
    pl = t[(t.division == "E0") & (t.season_start > FIRST)]
    first, rest = pl[pl.team_game_no <= n], pl[pl.team_game_no > n]
    s = table(first).drop(columns="division").rename(columns={"position": f"position_md{n}"})
    key = ["season_start", "team"]
    s["points_from_17th"] = s.points - s.groupby("season_start").points.transform(lambda p: p.nlargest(17).iloc[-1])
    agg = first.groupby(key).agg(
        home_games=("venue", lambda v: (v == "home").sum()),
        shots_for_pg=("shots_for", "mean"), shots_against_pg=("shots_against", "mean"),
        sot_for_pg=("sot_for", "mean"), sot_against_pg=("sot_against", "mean"),
        corners_for_pg=("corners_for", "mean"), corners_against_pg=("corners_against", "mean"),
        reds=("reds_for", "sum"))
    agg["sot_share"] = agg.sot_for_pg / (agg.sot_for_pg + agg.sot_against_pg)
    last5 = first[first.team_game_no > n - 5]
    agg["last5_points"] = last5.groupby(key).points.sum()
    agg["last5_goal_diff"] = last5.groupby(key).goals_for.sum() - last5.groupby(key).goals_against.sum()
    s = s.merge(agg.reset_index(), on=key)

    ppg = s.set_index(key).points / n

    def opp_ppg(rows):
        v = rows[key + ["opponent"]].merge(
            ppg.rename("p").reset_index().rename(columns={"team": "opponent"}), on=["season_start", "opponent"])
        return v.groupby(key).p.mean()
    s = s.merge(opp_ppg(first).rename("played_opp_ppg").reset_index(), on=key)
    # The current season's unplayed matches exist only in the fixture list.
    todo = pd.concat([fixtures.rename(columns={"home_team": "team", "away_team": "opponent"}),
                      fixtures.rename(columns={"away_team": "team", "home_team": "opponent"})])
    rest = pd.concat([rest[key + ["opponent"]], todo.assign(season_start=CURRENT)[key + ["opponent"]]])
    s = s.merge(opp_ppg(rest).rename("remaining_opp_ppg").reset_index(), on=key, how="left")

    prev = final[["season_start", "division", "team", "position", "points", "played", "goal_diff"]].copy()
    prev["season_start"] += 1
    prev["prev_ppg"], prev["prev_gd_pg"] = prev.points / prev.played, prev.goal_diff / prev.played
    prev = prev.rename(columns={"division": "prev_division", "position": "prev_position"})
    s = s.merge(prev[key + ["prev_division", "prev_position", "prev_ppg", "prev_gd_pg"]], on=key, how="left")
    s["promoted"] = (s.prev_division == "E1").astype(int)

    end = final[final.division == "E0"][key + ["points", "position", "relegated"]]
    s = s.merge(end.rename(columns={"points": "final_points", "position": "final_position"}), on=key, how="left")
    s.loc[s.season_start == CURRENT, ["final_points", "final_position"]] = pd.NA
    for c in ("final_points", "final_position"):
        s[c] = s[c].astype("Int64")
    return s.sort_values(["season_start", f"position_md{n}"], ignore_index=True)


def remaining_fixtures(cache, matches):
    base = "https://fantasy.premierleague.com/api/"
    teams = json.loads(fetch(base + "bootstrap-static/", cache / "fpl_teams.json"))["teams"]
    names = {t["id"]: FPL_NAMES.get(t["name"], t["name"]) for t in teams}
    fx = json.loads(fetch(base + "fixtures/", cache / "fpl_fixtures.json"))
    f = pd.DataFrame([{"season": label(CURRENT), "matchday": x["event"], "kickoff_utc": x["kickoff_time"],
                       "home_team": names[x["team_h"]], "away_team": names[x["team_a"]]} for x in fx])
    cur = matches[(matches.season_start == CURRENT) & (matches.division == "E0")]
    played = set(zip(cur.home_team, cur.away_team))
    f = f[[p not in played for p in zip(f.home_team, f.away_team)]]
    f["matchday"] = f["matchday"].astype("Int64")
    return f.sort_values(["kickoff_utc", "home_team"], ignore_index=True)


def validate(matches, final, snap, fixtures, n):
    problems = []

    def check(ok, msg):
        print(("PASS  " if ok else "FAIL  ") + msg)
        if not ok:
            problems.append(msg)
    done = matches[matches.season_start < CURRENT]
    counts = done.groupby(["season_start", "division"]).size()
    check(all(c == SEASON_GAMES[d] for (_, d), c in counts.items()), "every past season has its full match count")
    check(len(counts) == 2 * (CURRENT - FIRST), "no season is missing")
    check(not matches.duplicated(["season_start", "division", "home_team", "away_team"]).any(), "no duplicate matches")
    sign = (matches.home_goals - matches.away_goals).map(lambda d: "H" if d > 0 else "A" if d < 0 else "D")
    check((sign == matches.result).all(), "result agrees with the score")
    ok = [pd.Timestamp(y, 7, 1) <= d <= pd.Timestamp(y + 1, 8, 1) for y, d in zip(matches.season_start, matches.date)]
    check(all(ok), "every date falls inside its season")
    pl = matches[(matches.division == "E0") & (matches.season_start > FIRST)]
    core = [c for c in STATS.values() if not c.endswith("_xg")]
    blanks = pl[core].isna().sum()
    check(blanks.sum() == 0, f"no blanks in PL stats since 2000/01 {blanks[blanks > 0].to_dict()}")
    cur = matches[(matches.season_start == CURRENT) & (matches.division == "E0")]
    check(len(cur) + len(fixtures) == 380, f"{len(cur)} played + {len(fixtures)} remaining = 380")
    check(set(fixtures.home_team) == set(cur.home_team) | set(cur.away_team), "fixture and result team names match")
    check((snap.played == n).all() and (snap.groupby("season_start").size() == 20).all(), f"20 teams x {n} games per snapshot")
    outcome = ["final_points", "final_position", "relegated"]
    check(snap.drop(columns=outcome).notna().all().all(), "no blank features in the snapshot")
    check(snap[snap.season_start < CURRENT][outcome].notna().all().all(), "every past team-season has an outcome")
    check(snap.prev_division.notna().all(), "every PL team has a previous season")
    check((snap.groupby("season_start").promoted.sum() == 3).all(), "3 promoted teams each season")
    past = final[(final.division == "E0") & (final.season_start < CURRENT)]
    gone = past[past.relegated == 1]
    check((gone.groupby("season_start").size() == 3).all(), "3 relegated teams each season")
    odd = gone[gone.position < 18]
    check(odd.empty, f"relegated teams are the bottom 3 on points won {odd[['season', 'team', 'position']].values.tolist()}")

    old = OUT.parent / "data"
    diff = 0
    for f in sorted(old.glob("season-*.csv")):
        a = pd.read_csv(f, encoding="utf-8")
        y = 2000 + int(f.stem[-4:-2])
        b = pl[pl.season_start == y]
        ka = set(zip(a.Date, a.HomeTeam, a.AwayTeam, a.FTHG, a.FTAG, a.HST, a.AST))
        kb = set(zip(b.date.dt.strftime("%Y-%m-%d"), b.home_team, b.away_team, b.home_goals, b.away_goals, b.home_sot, b.away_sot))
        if ka != kb:
            diff += len(ka - kb)
            print("      differs from", f.name, "original:", sorted(ka - kb)[:3], "new:", sorted(kb - ka)[:3])
    print(f"INFO  rows in the original data/ files that differ from the new download: {diff}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "pl_relegation_cache")
    ap.add_argument("--matchday", type=int, default=16)
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)

    jobs = [(y, d) for y in range(FIRST, CURRENT + 1) for d in DIVS]
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(lambda j: load_division(a.cache, *j), jobs))
    m = pd.concat(parts, ignore_index=True).sort_values(["season_start", "division", "date", "home_team"], ignore_index=True)
    for c in STATS.values():
        if c not in TEXT and not c.endswith("_xg"):
            m[c] = m[c].astype("Int64")
    m.insert(0, "match_id", [f"{y}-{d}-{h}-{w}".replace(" ", "_") for y, d, h, w in
                             zip(m.season_start, m.division, m.home_team, m.away_team)])

    t = to_team_rows(m)
    final = table(t)
    # Relegated = in the PL this season and not in it the next one (known fact, not inferred from points).
    pl_teams = final[final.division == "E0"].groupby("season_start").team.agg(set)
    final["relegated"] = pd.array(
        [int(tm not in pl_teams[y + 1]) if d == "E0" and y < CURRENT else pd.NA
         for y, d, tm in zip(final.season_start, final.division, final.team)], dtype="Int64")
    fixtures = remaining_fixtures(a.cache, m)
    snap = snapshot(t, final, fixtures, a.matchday)

    problems = validate(m, final, snap, fixtures, a.matchday)
    if problems:
        raise SystemExit("Not saved: validation failed.")
    final["season_complete"] = (final.season_start < CURRENT).astype(int)
    outputs = {"matches": m, "team_matches": t, "league_tables": final,
               f"snapshot_md{a.matchday}": snap, "fixtures_remaining": fixtures}
    for name, df in outputs.items():
        df.to_csv(OUT / f"{name}.csv", index=False, date_format="%Y-%m-%d", float_format="%.4f", encoding="utf-8")
        print(f"saved {name}.csv  {df.shape[0]} rows x {df.shape[1]} cols")


if __name__ == "__main__":
    main()
