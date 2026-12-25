# Next-game points prediction

Predicts how many points an NBA player will score in their next game from earlier games and from who
is out, and checks honestly whether a trained model beats a simple average.

**Result: it doesn't.** Adding availability (injured, resting or suspended players on both teams) cut the
miss by only 0.03 points, and the season average is still slightly better.

Average miss in points (MAE) on later games the model never saw:

| predictor | the 10 training players (386 games) | 10 other players (355 games) |
|---|---|---|
| **trained model, with availability** | **6.22** | **6.54** |
| last 5 games | 6.49 | 7.07 |
| last 10 games | 6.31 | 6.69 |
| last 20 games | 6.25 | 6.51 |
| season average so far | 6.20 | 6.50 |

The same setup without availability missed by 6.25 on the first group. None of the model's differences
from the 20-game or season average are statistically meaningful. Even each player's true average over
those games, which nobody could know in advance, misses by 6.06 and 6.24, so there is little room to
improve. Full numbers: [results/metrics.md](results/metrics.md).

**New here? Read [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).** It explains every step in plain language.

## Data

1,436 regular-season game logs (2022-23 and 2023-24) for 10 players, listed in
[players.txt](players.txt). They are the 10 players with the most games in `data/nba.sqlite`; James
Harden, Stephen Curry and Tyrese Maxey tie for tenth on 130, and James is first alphabetically. They
were not picked by how well the model does on them.

The database holds 20 players and comes from the
[scouting agent project](https://github.com/deveish-s/nba-scouting-and-stats-analysis). Its source is
NBA.com box scores through the public
[NBA-Data-2010-2024](https://github.com/NocturneBear/NBA-Data-2010-2024) mirror.

`data/appearances.csv.gz` comes from the same mirror and lists who played in every NBA game in those two
seasons. Absences are worked out from it; [step 4 of the walkthrough](docs/WALKTHROUGH.md) explains how.
Rebuild it with `python -m nba_points.availability`.

## Run it

Needs Python 3.10 or newer. These work in PowerShell, macOS and Linux:

```
pip install -e ".[dev]"
python -m pytest
python -m nba_points.model --write
python -m nba_points.predict "Jayson Tatum" --opponent LAL --home --date 2024-04-16 --out "Jaylen Brown"
```

Training takes under a minute. `--write` refreshes `results/`; `--dev-only` compares models without
looking at the held-out games. To use other players, edit `players.txt` and run with `--write` again.

## Layout

```
players.txt                 who to train on
data/nba.sqlite             the game logs
data/appearances.csv.gz     who played in every NBA game, both seasons
src/nba_points/availability.py  who was out, and how much they usually contribute
src/nba_points/features.py  game logs -> one row per game, using earlier games only
src/nba_points/model.py     compare models, choose one, score the held-out games
src/nba_points/predict.py   predict one upcoming game
tests/test_points.py        leakage, arithmetic, date-split and input checks
results/                    metrics written by the training command
docs/WALKTHROUGH.md         how and why each step was done
```

## Limits

- Ten high-usage players and two seasons. The result says nothing about bench players.
- The logs only contain games the player appeared in, so a prediction assumes they play.
- **Absences come from who actually sat out**, on the assumption that this was known before tip-off. That
  is usually true, but late decisions make it slightly generous to the model. The official pre-game
  injury reports would be the strict version.
- The model doesn't know about minutes limits, players returning at less than full strength, or betting
  lines.
- Opponent strength is estimated only from these 10 players' games, so it is noisy.
- The data ends with the 2023-24 regular season, so predictions for later dates use old form.
