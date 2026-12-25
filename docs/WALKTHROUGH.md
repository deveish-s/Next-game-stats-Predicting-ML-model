# Walkthrough: how the points model was built

Read this with the code open next to it. The numbers are from [results/metrics.md](../results/metrics.md).

## The short version

1. Take every player in every NBA regular-season game from 2016-17 to 2024-25.
2. For each one, describe what was known **before** the game: recent form, role, rest, opponent, and who
   is out on both teams.
3. Train one model to forecast tonight's minutes, and a second to turn everything into points.
4. Make every choice using seasons up to 2023-24.
5. Score 2024-25 once, next to simple averages.
6. Outcome: the model misses by 4.51 points. The strongest simple average misses by 4.66, so the model is
   3.3% better.

## Step 1: Ask a question that can fail

"Predict next-game points" always produces some number. The useful question is whether a trained model
beats what you could do on paper, which is averaging the player's earlier games. Those averages are the
**baselines**. Without them, "misses by 4.51 points" means nothing.

The main score is **MAE**, mean absolute error: how many points the prediction misses by, averaged over
games. Predicting 25 when the player scores 31 is a miss of 6. **RMSE** is reported too. It punishes big
misses more, and the model wins on both.

There are five baselines: the last 5, 10 and 20 games, the season so far, and a **recency-weighted**
average where a game counts half as much every 8 games back. The last one is the strongest.

## Step 2: Why the first version wasn't enough

The first version trained on 1,436 games from 10 stars. It tied a 20-game average, and adding who was
injured barely helped. Two things were holding it back:

- **Too few games.** Useful effects are small. A model needs many examples to tell them from luck.
- **It ignored minutes.** Points depend heavily on time on the court, and that changes from night to night.

## Step 3: Get more data (`data.py`)

The new source has box scores for the whole league. The code keeps regular-season games between NBA teams.
It drops playoffs, All-Star games and the NBA Cup final, which doesn't count in the statistics. It also
drops players listed as injured, and marks healthy players who never came off the bench as `unused`.

To check the new source, all 2,586 game logs from the first version (NBA.com data) were looked up in it.
Every one was there, with the same points and shots.

## Step 4: Build features (`features.py`, `availability.py`)

A **feature** is one input number. Each player-game becomes a row:

| group | examples | why |
|---|---|---|
| scoring form | averages over 3, 5, 10 and 20 games, season, career | the strongest signal |
| role | recent minutes, how often he starts, shots, free throws, games with this team | opportunity |
| efficiency | true shooting, points per minute | what he does with it |
| tonight | home or away, rest, back-to-back, how opponents fare against this team | context |
| who is out | usual points and minutes of missing teammates, missing teammates at his position, missing opponents | someone has to take those shots |

A player is **out** if he played for the team in its last 15 games but isn't listed for this one. How much
that matters is his own average in earlier games. A healthy player the coach didn't use counts as
available, because nobody could know that beforehand.

A player's first 5 games are dropped, because there is no history to describe.

## Step 5: Prevent leakage

**Leakage** is when a feature contains information from the game being predicted or a later one. The model
then looks brilliant in testing and fails in real use.

The defense is `shift(1)`: every column moves down one game before any averaging, so a row can only see
earlier games. Opponent numbers move by date instead, because many players face the same team on one night.

A test proves it. It scrambles every box score from 1 February 2025 onwards, rebuilds the features, and
checks that nothing up to and including that date changed.

**The one assumption:** who sat out is treated as known before tip-off. Teams publish injury reports and
inactive lists, so that is usually true, but late decisions make it slightly generous to the model.

## Step 6: Forecast tonight's minutes (`MinutesModel`)

If a team's starting center is out, his backup may go from 15 minutes to 30. An average of past games
can't see that coming. The first model can: it looks at role, rest and who is missing, and forecasts
minutes. In 2024-25 it missed by 4.60 minutes, against 5.13 for the average of the last 5 games.

The points model then gets the forecast, how far it is from the player's season average, and the forecast
times his points per minute.

**A trap avoided here.** If the minutes model forecast the same games it learned from, its forecasts would
look too good, and the points model would trust them too much. So each training season is forecast by a
model that never saw that season. This is called **out-of-fold** prediction.

## Step 7: Split by time and choose (`model.py`)

| seasons | used for |
|---|---|
| 2016-17 to 2021-22 | training only |
| 2022-23 and 2023-24 | choosing: each is predicted from the seasons before it |
| 2024-25 | the final score, once |

A random split would be wrong. It would train on March games to predict February ones, which you can't do
in real life.

Two kinds of points model were compared, each with three lists of inputs:

- **ridge regression:** a weighted sum of the features, with large weights penalized
- **gradient boosting:** many small decision trees, each correcting the ones before

Both learn the **adjustment** to the player's season average, not raw points. Best result per list on the
two choosing seasons:

| inputs | best model | MAE |
|---|---|---|
| form, availability and minutes forecast | ridge | **4.466** |
| form and availability | ridge | 4.480 |
| form only | ridge | 4.556 |
| *(strongest simple average)* | | 4.648 |

The simpler model won, narrowly. After the features are built, most of what's left to learn is a set of
small effects that add up, and a weighted sum handles that well.

**A shortcut not taken.** Scores are lopsided: a few huge games pull the average up. A model trained to
minimize the absolute miss would aim lower and get a better MAE without knowing anything more. These
models are trained on squared error, so they aim at the average, the same target the baselines have.

## Step 8: The final score, 2024-25

| predictor | every player | regulars, 20+ minutes | the 10 in `players.txt` |
|---|---|---|---|
| **model** | **4.506** | **5.132** | **6.303** |
| recency-weighted average | 4.660 | 5.271 | 6.443 |
| season average so far | 4.691 | 5.310 | 6.385 |
| last 20 games | 4.723 | 5.343 | 6.529 |
| last 10 games | 4.745 | 5.381 | 6.630 |
| last 5 games | 4.870 | 5.547 | 6.805 |

**How sure is that?** For every player, the gain over the strongest average is 3.3%, with a 95% interval of
2.8% to 3.8%. The interval comes from a **bootstrap**: redraw the players at random with repeats,
recompute, and do it 2,000 times. Whole players are redrawn because one player's games resemble each other.

For the 10 stars the gain over the recency-weighted average is 2.2% (1.0% to 3.4%). Over their season
average it is 1.3%, and that interval touches zero. Stars have steady minutes, so there is less for the
model to add, and their scores swing more, so every method misses by more.

**Where the gain comes from**, on every player in 2024-25:

| inputs | MAE | gain over the strongest average |
|---|---|---|
| form | 4.588 | 1.5% |
| + who is out | 4.519 | 3.0% |
| + minutes forecast | 4.506 | 3.3% |

About half comes from combining form features well and about half from knowing who is out. The separate
minutes forecast adds a little on top, because the points model can already see most of the same inputs.

## Step 9: What the tests cover (`tests/test_points.py`)

The data file is complete; other competitions and injured players are removed; no leakage; averages match a
hand calculation; who counts as out, on a made-up team and a known real absence; choices only use earlier
seasons; the minutes forecast never sees the minutes it predicts; and bad input is rejected.

## Explaining it to someone

> I built a model that predicts a player's next-game points. My first version used 1,400 games from ten
> stars and only tied a rolling average, so I worked out why: too little data, and no sense of how long a
> player would be on the court. I rebuilt it on 195,000 player-games from the whole league, added who was
> injured, and trained a first model to forecast minutes that feeds the points model. I chose everything on
> older seasons and tested once on 2024-25. It beat a 20-game average by 4.6% and the strongest average I
> could find by 3.3%.

Questions you may get:

- **Is 3.3% good?** It's small in points, about 0.15 per game, because most of a single game is chance. It
  is reliable: it holds across 25,697 player-games and on both error measures.
- **Which baseline should you quote?** Name it whenever you give a number. The gain is 4.6% over a 20-game
  average and 3.3% over the strongest one.
- **Did you look at the test season while building?** No model was scored on it until the choices were
  fixed. The one overlap is that the data file contains it, so the cleaning code was checked on it.
- **Is using who sat out cheating?** Only if it wasn't known beforehand. It usually is. Without it the model
  still wins, by 1.5%.
- **Why did the simple model win?** The features already do the hard work, and the remaining effects are
  small and mostly add up.
- **What would you do next?** Compare against sportsbook lines, which already include injuries and expected
  minutes.
- **How does this relate to inspection data?** The setup carries over: predict the next reading from past
  ones, use only what was known at the time, test on later data, and compare with a simple rule such as
  "same as last time" before trusting a model.
