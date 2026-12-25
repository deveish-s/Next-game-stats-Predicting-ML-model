# Walkthrough: how the points model was built

Read this with the code open next to it. The numbers are from [results/metrics.md](../results/metrics.md).

## The short version

1. Take 1,436 past games for 10 players.
2. For each game, describe what was known **before** it started: recent scoring, minutes, shots, rest,
   opponent, home or away.
3. Train models to turn that description into a points prediction.
4. Choose the best model using older games only.
5. Score it on 386 newer games it never saw, next to simple averages.
6. Outcome: the model ties the 20-game average and is slightly worse than the season average.

## Step 1: Ask a question that can fail

"Predict next-game points" always produces some number. The useful question is whether a trained model
is better than what you could do on paper, which is averaging the player's recent games. Those averages
are the **baselines**. Without them, "misses by 6.25 points" means nothing.

The score is **MAE**, mean absolute error: how many points the prediction misses by, averaged over
games. Predicting 25 when the player scores 31 is a miss of 6.

## Step 2: Choose the data (`players.txt`)

The 10 players are the ones with the most games in the database. Choosing by amount of data matters:
picking players the model happens to do well on would make the result look better than it is.

## Step 3: Build features (`features.py`)

A **feature** is one input number. Each game becomes a row with 22 of them:

| group | features | why |
|---|---|---|
| scoring form | average of the last 3, 5, 10 and 20 games, season, all games, and a recency-weighted average | the strongest signal |
| spread | how much the last 10 games varied | steady or streaky |
| opportunity | recent minutes, shots, free throws, threes | points need shots |
| efficiency | true shooting over 20 games | points per shot |
| tonight | home or away, days of rest, back-to-back, game number in the season | context |
| opponent | whether these players usually beat their own form against this team | defense |

Two details:

- **The season average is blended.** One game into a season, an average means little, so it starts from
  the last 20 games and shifts to the season's own games as they arrive. The 20-game average counts as
  5 games in that blend.
- **A player's first 5 games are dropped**, because there is no history to describe. That leaves 1,386 rows.

## Step 4: Prevent leakage

**Leakage** is when a feature contains information from the game being predicted or a later one. The
model then looks brilliant in testing and fails in real use. It is the most common way projects like
this report a false result.

The defense is the `shift(1)` in `past()`: every column moves down one game before any averaging, so a
row can only see earlier games. Opponent numbers move by date instead, because two of our players can
face the same team on the same night.

A test proves it. It scrambles every box score from 1 February 2024 onwards, rebuilds the features, and
checks that no feature up to and including that date changed.

## Step 5: Split by time (`model.py`)

- **Development games**, before 15 January 2024: 1,000 rows. All choices are made here.
- **Test games**, from that date on: 386 rows. Used only for the final score.

A random split would be wrong. It would train on March games to predict February ones, which you can't
do in real life.

Within development, there are four rounds. Each trains on everything before a date and scores the
next stretch, so choosing a model also imitates predicting the future.

## Step 6: Train and choose

The models learn the **adjustment** to the player's season average instead of raw points. If they find
nothing useful, they fall back to the season average.

| model | idea | best development MAE |
|---|---|---|
| ridge regression | a weighted sum of the features, with large weights penalized | **6.531** |
| random forest | the average of 400 decision trees | 6.589 |
| gradient boosting | small trees, each correcting the previous ones | 6.595 |

Ridge won with the strongest penalty offered (`alpha=10000`). That is informative: the best version was
the one allowed to change the season average the least. More flexible models did worse because, with
about 1,000 rows, they learned noise (**overfitting**).

The season average itself scored 6.491 here, better than every model. The warning was visible before
the test games were used.

## Step 7: The final score

| predictor | test MAE |
|---|---|
| season average so far | 6.195 |
| last 20 games | 6.248 |
| **ridge model** | **6.251** |
| last 10 games | 6.313 |
| last 5 games | 6.492 |
| last 3 games | 6.985 |

**How sure is that?** Against the 20-game average, the 95% interval for the improvement runs from -3.2%
to +2.5%. It includes zero, so there is no evidence of a real difference. The interval comes from a
**bootstrap**: redraw the 10 players at random with repeats, recompute, and do it 5,000 times. Whole
players are redrawn because one player's games resemble each other.

**A caveat about history.** An earlier version used all 20 players. Models were compared there on
development games only. The choice to model the adjustment to the season average came from that stage.
The test games were not scored until the 10 players were fixed.

## Step 8: Why the model didn't win

- **Most of the miss is luck.** Even each player's own average over the test games, known only in
  hindsight, misses by 6.06. The season average is already at 6.20, so only a small gap was available.
- **The features mostly repeat each other.** Minutes, shots and recent points all say how much this
  player usually scores, which the average already says.
- **The new information is missing.** Whether a co-star is out tonight, or a minutes limit, would move a
  prediction. The game logs don't contain it.

## Step 9: What the tests cover (`tests/test_points.py`)

Leakage; averages against a hand calculation; training dates always before scored dates; no missing
values; the player list controlling the data; and bad input to the prediction command being rejected.

## Explaining it to someone

> I built a next-game points model on about 1,400 game logs. I split by date, wrote a test for leakage,
> and compared ridge, random forest and gradient boosting against rolling averages. The model beat short
> averages by a few percent but only tied a 20-game average, so in practice I'd use the average. Most of
> the error is game-to-game randomness, and the next thing I'd add is lineup and injury data.

Questions you may get:

- **Why report a model that didn't win?** Knowing that a simple rule is enough saves building and
  maintaining something more complex. The method that shows it is the same one that would show a win.
- **Why not quote the 3.7% gain over the 5-game average?** It's true, but a 20-game average gets the same
  gain with no model.
- **How does this relate to inspection data?** The setup carries over: predict the next reading from
  past readings, use only what was known at the time, split by date, and compare with a simple rule such
  as "same as last time" before trusting a model.
