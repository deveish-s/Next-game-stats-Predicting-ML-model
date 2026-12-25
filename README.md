# Next-game points prediction

Predicts how many points an NBA player will score in their next game from their earlier games, and
checks honestly whether a trained model beats a simple average.

**Result: it doesn't.** On 386 held-out games the best model misses by 6.25 points on average. A
20-game rolling average also misses by 6.25, and the season average by 6.20.

| predictor | average miss (MAE) on held-out games | model's improvement |
|---|---|---|
| **trained model (ridge regression)** | **6.25** | |
| last 3 games | 6.99 | 10.5% |
| last 5 games | 6.49 | 3.7% |
| last 10 games | 6.31 | 1.0% |
| last 20 games | 6.25 | 0.0% |
| season average so far | 6.20 | -0.9% |

The gain over a 5-game average is real arithmetic but a weak claim: simply averaging more games gets
the same gain with no model. Even each player's true average over the test games, which nobody could
know in advance, misses by 6.06, so there is little room for any average-like model to improve.
Full numbers: [results/metrics.md](results/metrics.md).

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

## Run it

Needs Python 3.10 or newer. These work in PowerShell, macOS and Linux:

```
pip install -e ".[dev]"
python -m pytest
python -m nba_points.model --write
python -m nba_points.predict "Jayson Tatum" --opponent LAL --home --date 2024-04-16
```

Training takes a few seconds. `--write` refreshes `results/`; `--dev-only` compares models without
looking at the held-out games. To use other players, edit `players.txt` and run with `--write` again.

## Layout

```
players.txt                 who to train on
data/nba.sqlite             the game logs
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
- The model can't see injuries, teammates being out, or betting lines. Those are the inputs most
  likely to add something an average doesn't already know.
- Opponent strength is estimated only from these 10 players' games, so it is noisy.
- The data ends with the 2023-24 regular season, so predictions for later dates use old form.
