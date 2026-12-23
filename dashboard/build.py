"""Build dashboard/index.html from the models:  python dashboard/build.py

Exports the regression (so the page can recalculate live), the 20,000 simulated seasons and
the backtest, then drops them into template.html as one self-contained file.
"""
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))
import backtest as bt  # noqa: E402
import odds_version as ov  # noqa: E402
import relegation_model as rm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

CLUBS = {  # code, latitude, longitude of the home ground (approximate)
    "Arsenal": ("ARS", 51.555, -0.108), "Aston Villa": ("AVL", 52.509, -1.885), "Bournemouth": ("BOU", 50.735, -1.838),
    "Brentford": ("BRE", 51.491, -0.289), "Brighton": ("BHA", 50.862, -0.084), "Chelsea": ("CHE", 51.482, -0.191),
    "Coventry": ("COV", 52.448, -1.496), "Crystal Palace": ("CRY", 51.398, -0.086), "Everton": ("EVE", 53.425, -3.003),
    "Fulham": ("FUL", 51.475, -0.222), "Hull": ("HUL", 53.746, -0.368), "Ipswich": ("IPS", 52.055, 1.145),
    "Leeds": ("LEE", 53.778, -1.572), "Liverpool": ("LIV", 53.431, -2.961), "Man City": ("MCI", 53.483, -2.200),
    "Man United": ("MUN", 53.463, -2.291), "Newcastle": ("NEW", 54.976, -1.622), "Nott'm Forest": ("NFO", 52.940, -1.133),
    "Sunderland": ("SUN", 54.914, -1.388), "Tottenham": ("TOT", 51.604, -0.066)}


def map_dots():
    """Grid of points inside England and Wales (Natural Earth, public domain). Cached in map_dots.json."""
    f = HERE / "map_dots.json"
    if not f.exists():
        url = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_map_subunits.geojson"
        geo = json.loads(urllib.request.urlopen(url, timeout=40).read())
        rings = []
        for x in geo["features"]:
            if x["properties"].get("SUBUNIT", x["properties"].get("NAME")) in ("England", "Wales"):
                g = x["geometry"]
                rings += [p[0] for p in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]])]
        assert rings, "map outline not found"

        def inside(lon, lat):
            hit = False
            for ring in rings:
                for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
                    if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
                        hit = not hit
            return hit
        dots = [[round(lo, 3), round(la, 3)] for la in np.arange(49.9, 55.9, 0.095) for lo in np.arange(-5.8, 1.9, 0.155) if inside(lo, la)]
        f.write_text(json.dumps(dots, separators=(",", ":")))
    return json.loads(f.read_text())


def main():
    s = ov.snapshot()
    now = s[s.season_start == 2026].copy()
    saved = pd.read_csv(ov.OUT / "prediction_2026_27.csv").set_index("team")

    tr = s[s.season_start < 2026]
    sc = StandardScaler().fit(tr[ov.COLS])
    lr = LogisticRegression(alpha=1 / 0.3).fit(sc.transform(tr[ov.COLS]), tr.relegated)
    z = sc.transform(now[ov.COLS])
    p = bt.to_three(1 / (1 + np.exp(-(z @ lr.coef_[0] + lr.intercept_[0]))))
    assert np.abs(p - saved.regression_odds.loc[now.team].to_numpy()).max() < 1e-3, "regression differs from the saved prediction"

    cfg = json.loads((ov.OUT / "locked_settings.json").read_text())
    known, fx = rm.split(2026)[1], pd.read_csv(rm.DATA / "fixtures_remaining.csv")
    sim, rank, pts = rm.simulate(rm.fit(2026, *[cfg[k] for k in ov.KEYS]), known, fx, cfg["drift"], sims=20_000, seed=2026, full=True)
    assert np.abs(sim.set_index("team").p_relegated - saved.simulation_odds).max() < 1e-3, "simulation differs from the saved prediction"

    teams = []
    for r in now.sort_values("position_md16").itertuples():
        i = list(sim.team).index(r.team)
        code, lat, lon = CLUBS[r.team]
        lo, hi = int(pts[:, i].min()), int(pts[:, i].max())
        teams.append({"name": r.team, "code": code, "lat": lat, "lon": lon, "pos": int(r.position_md16), "pts": int(r.points),
                      "gd": int(r.goal_diff), "sot": round(r.sot_share * 100), "l5": int(r.last5_points),
                      "sim": round(float(sim.p_relegated[i]), 4), "reg": round(float(saved.regression_odds[r.team]), 4),
                      "avg": round(float(pts[:, i].mean()), 1), "x": [round(float(v), 5) for v in getattr_row(now, r.Index)],
                      "ranks": np.bincount(rank[:, i], minlength=21)[1:].tolist(),
                      "ptsLo": lo, "ptsHist": np.bincount(pts[:, i].astype(int) - lo, minlength=hi - lo + 1).tolist()})

    t = pd.read_csv(ov.OUT / "test_predictions.csv")
    past = []
    for y, g in t.groupby("season"):
        pick = g.nlargest(3, "logit_odds")
        gone = g[g.relegated == 1]
        past.append({"season": y, "picks": [[a, round(b, 2), int(c)] for a, b, c in zip(pick.team, pick.logit_odds, pick.relegated)],
                     "missed": [[a, round(b, 2)] for a, b in zip(gone.team, gone.logit_odds) if a not in set(pick.team)]})
    assert sum(c for y in past for *_, c in y["picks"]) == 19

    data = {"teams": teams, "past": past[::-1], "dots": map_dots(),
            "safe": round(float(np.sort(pts, axis=1)[:, 3].mean()), 1),
            "model": {"cols": ov.COLS, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(), "b": float(lr.intercept_[0])}}
    html = (HERE / "template.html").read_text(encoding="utf-8")
    assert html.count("/*DATA*/null") == 1
    (HERE / "index.html").write_text(html.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))), encoding="utf-8", newline="\n")
    print(f"built index.html, {(HERE / 'index.html').stat().st_size // 1024} KB; {len(data['dots'])} map dots; 17th place averages {data['safe']} points")


def getattr_row(df, index):
    return df.loc[index, ov.COLS].astype(float)


if __name__ == "__main__":
    main()
