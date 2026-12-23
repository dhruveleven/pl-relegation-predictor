# Premier League relegation dataset

Goal: predict the three teams relegated in 2026/27, using data up to matchday 16 (last match 21 Dec 2026).

| File | One row per | Use it for |
|---|---|---|
| `matches.csv` | match (Premier League `E0` + Championship `E1`, 1999/00 to 2026/27) | fitting team ratings / a goals model |
| `team_matches.csv` | team per match, with running points and goal difference | form and rolling features |
| `league_tables.csv` | team per season | final tables and actual relegations |
| `snapshot_md16.csv` | Premier League team-season after 16 games, 2000/01 on | training and backtesting; 2026/27 rows are the ones to predict |
| `fixtures_remaining.csv` | unplayed 2026/27 match (220) | simulating the rest of the season |
| `odds.csv` | match, joined on `match_id` | pre-match odds, margin-free probabilities (`p_H/D/A`) and the goals they imply (`mkt_*_goals`) |

Rebuild: `.venv/Scripts/python dataset/build_dataset.py --cache <new empty folder>`.
Then run `dataset/build_odds.py` with the same cache folder for the odds.
The script stops without saving if any validation check fails. `--matchday N` builds a snapshot at another point,
but needs every current team to have played at least N games.

## Column notes
- `*_for` / `*_against`: from that team's side. `_pg`: per game. `sot`: shots on target. `xg`: expected goals. `ppg`: points per game.
- `points_from_17th`: points minus those of the 17th-placed (last safe) team at that stage.
- `sot_share`: team's share of all shots on target in its matches.
- `played_opp_ppg` / `remaining_opp_ppg`: average points per game, after 16 games, of opponents already faced / still to face.
- `prev_*`: the team's previous season. For promoted teams this is the Championship, so do not compare it directly with Premier League values.
- `relegated`: 1 if the team was not in the next Premier League season. Blank for 2026/27.
- **Do not use `final_points` or `final_position` as features**: they are outcomes.

## Known limits
- Points deductions are not applied, so some tables differ from the official ones (e.g. Everton and Nott'm Forest 2023/24).
  The `relegated` label is unaffected, as it comes from who actually played in the next season.
- Betting odds are in `odds.csv` only, not in the other files. They are pre-match odds, not closing odds.
- **Shots on target changed definition in 2013/14**: about 55% of Premier League shots counted as on target before, about 33% since.
  Never compare raw `sot` values across that point; use shares such as `sot_share`, or scale within a season.
- xG exists only for 2026/27, so it cannot be used as a trained feature.
- 1999/00 is there only for previous-season features; its Championship matches have no shots, cards or referee.
- One 2018/19 Championship match has no statistics, and 2012/13 Championship referees are missing.
- Ties are broken by goal difference then goals scored; head-to-head is not used.

Sources: football-data.co.uk (results, statistics), Fantasy Premier League API (remaining fixtures).
