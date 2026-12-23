# Premier League relegation predictor, 2026/27

Predicts which three teams will be relegated, using data up to matchday 16 (21 December 2026).

**[Try the live dashboard](https://dhruveleven.github.io/pl-relegation-predictor/dashboard/)**

## Prediction

| Team | Position | Points | Regression + odds (headline) | Simulation + odds |
|---|---|---|---|---|
| **Ipswich** | 19 | 12 | **85%** | 70% |
| **Crystal Palace** | 18 | 12 | **65%** | 55% |
| **Coventry** | 15 | 16 | **60%** | 50% |
| Sunderland | 16 | 14 | 31% | 38% |
| Fulham | 17 | 13 | 17% | 34% |
| Man United | 20 | 11 | 16% | 22% |

All 20 teams: `model/results/odds/prediction_2026_27.csv`.

## Dashboard

[![Relegation Watch dashboard](dashboard/linkedin.png)](https://dhruveleven.github.io/pl-relegation-predictor/dashboard/)

Open it at https://dhruveleven.github.io/pl-relegation-predictor/dashboard/, or download `dashboard/index.html` to use it offline.
Pick any team, switch between the two models, see what drives each prediction, and add points to see the chance recalculated.
To rebuild it from the models: `.venv\Scripts\python dashboard\build.py`.

## How it works
- **Regression:** learns from past teams' situations after 16 games (gap to safety, goal difference, shots on target share,
  last season, promotion, remaining opponents, market rating).
- **Simulation:** rates each team's attack and defence (Dixon-Coles style), then plays the remaining 220 matches 20,000 times.

## Backtest
Settings were chosen on 2002/03 to 2017/18 and scored on 2018/19 to 2025/26.

| Model | Relegated teams picked | Log loss (lower is better) |
|---|---|---|
| Current bottom three | 18 of 24 | - |
| Regression | 19 of 24 | 0.168 |
| Regression + odds | 19 of 24 | 0.165 |
| Simulation | 18 of 24 | 0.170 |
| Simulation + odds | 18 of 24 | 0.166 |

The differences between models are small enough to be luck. The gain over the current table is in the probabilities, not the picks.
The odds versions were added after the first test results had been seen.

## Limits
Points deductions, injuries, transfers and manager changes are not modelled directly.

## Run it
Windows, Python 3.12:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python model\predict.py
.venv\Scripts\python model\odds_version.py predict
```

Backtests: `model/backtest.py check|tune|test` and `model/odds_version.py tune|test`.
Data details and rebuild steps: `dataset/README.md`.

## Data
Results, statistics and odds: football-data.co.uk. Remaining fixtures: Fantasy Premier League API.
Map outline: Natural Earth (public domain).
For analysis and learning only, not betting advice.
