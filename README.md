# Next-game points prediction

Predicts how many points an NBA player will score in their next game, and checks honestly whether a
trained model beats simple averages.

**Result: it does, by a small and consistent margin.** Trained on 195,288 player-games from 2016-17 to
2023-24, then tested on the whole 2024-25 season, which played no part in building it:

| average miss in points (MAE) | every player (25,697 games) | regulars, 20+ minutes (15,751) | 10 chosen stars (708) |
|---|---|---|---|
| **trained model** | **4.51** | **5.13** | **6.30** |
| last 10 games | 4.75 | 5.38 | 6.63 |
| last 20 games | 4.72 | 5.34 | 6.53 |
| season average so far | 4.69 | 5.31 | 6.38 |
| recency-weighted average (the strongest) | 4.66 | 5.27 | 6.44 |
| **model's gain over the last 20 games** | **4.6%** | **3.9%** | **3.5%** |
| **model's gain over the strongest average** | **3.3%** | **2.6%** | **2.2%** |

"Games" are player-games: one player in one game. The gains over every player and regulars are well clear
of chance (95% interval for the 3.3%: 2.8% to 3.8%). For the 10 stars, the gain over the season average
(1.3%) could be chance. Full numbers: [results/metrics.md](results/metrics.md).

An earlier version trained on 1,436 games from those 10 players only tied the averages
([results/first-version.md](results/first-version.md)).

**New here? Read [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).** It explains every step in plain language.

## How it works

1. **Describe** each game using only what was known before tip-off: recent form, role, rest, opponent,
   and who is out on both teams.
2. **Forecast tonight's minutes** with a first model.
3. **Predict points** with a second model that uses that forecast.

## Run it

Needs Python 3.10 or newer. These work in PowerShell, macOS and Linux:

```
pip install -e ".[dev]"
python -m pytest
python -m nba_points.model --write
python -m nba_points.predict "Jayson Tatum" --opponent LAL --home --date 2025-04-16 --out "Jaylen Brown"
```

Training takes a minute or two. `--dev-only` compares models without scoring the test season. Edit
`players.txt` to change which players are reported separately.

## Layout

```
players.txt                     players reported separately
data/league.csv.gz              every player in every regular-season game, 2016-17 to 2024-25
src/nba_points/data.py          download and clean the box scores
src/nba_points/availability.py  who was out, and how much they usually contribute
src/nba_points/features.py      box scores -> one row per player and game, earlier games only
src/nba_points/model.py         minutes model, points model, model choice and scoring
src/nba_points/predict.py       predict one upcoming game
tests/test_points.py            data, leakage, arithmetic, time-split and input checks
results/                        metrics written by the training command
docs/WALKTHROUGH.md             how and why each step was done
```

## Data

ESPN box scores published by the [SportsDataverse](https://github.com/sportsdataverse) project.
`python -m nba_points.data` downloads them again. All 2,586 game logs in the first version's data, which
came from NBA.com, match this source on points and shots.

## Limits

- **Who is out comes from who actually sat**, on the assumption that it was known before tip-off. That is
  usually true, but late decisions make it slightly generous to the model. Without any availability
  information the model still beats the strongest average, by 1.6% instead of 3.3%.
- It only covers games the player appears in, so a prediction assumes they play.
- It doesn't know about minutes limits, starting lineups announced that night, or betting lines. A
  sportsbook's points line would be a much harder test than an average.
- A typical miss is still over 4 points. Most of a single game's score is chance.
- The data ends with the 2024-25 regular season, so later dates use old form.
