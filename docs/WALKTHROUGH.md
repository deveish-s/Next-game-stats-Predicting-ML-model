# Walkthrough: how the points model was built

Read this with the code open next to it. The numbers are from [results/metrics.md](../results/metrics.md).

## The short version

1. Take 1,436 past games for 10 players.
2. For each game, describe what was known **before** it started: recent form, rest, home or away, and
   who is out on both teams.
3. Train models to turn that description into a points prediction.
4. Choose the best model using older games only.
5. Score it on newer games it never saw, next to simple averages.
6. Outcome: the model is level with a 20-game average and slightly worse than the season average.
   Adding who is out helped a little, not enough to change that.

## Step 1: Ask a question that can fail

"Predict next-game points" always produces some number. The useful question is whether a trained model
is better than what you could do on paper, which is averaging the player's recent games. Those averages
are the **baselines**. Without them, "misses by 6.22 points" means nothing.

The score is **MAE**, mean absolute error: how many points the prediction misses by, averaged over
games. Predicting 25 when the player scores 31 is a miss of 6.

## Step 2: Choose the data (`players.txt`)

The 10 players are the ones with the most games in the database. Choosing by amount of data matters:
picking players the model happens to do well on would make the result look better than it is.

## Step 3: Build features (`features.py`)

A **feature** is one input number. Each game becomes a row. The first 22 describe the player's
form and the setting:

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

## Step 4: Add who is out (`availability.py`)

If a co-star is out, someone has to take those shots. The first version of this project couldn't see
that, so this step adds it.

NBA box scores mostly leave out players who were ruled out. So absences are worked out: a player is
**out** if they played for the team in its last 15 games but not in this one. How much they matter is
their own average over up to 20 earlier games. For each game that gives 9 more features:

- usual points and minutes of everyone out on the player's team, and the biggest scorer out
- how different that is from the player's last 20 games, since those averages already include past absences
- the same three totals for the opponent
- how many games in a row the player just missed

Three decisions to know:

- **Assumption:** who sat out was known before tip-off. Teams publish injury reports and inactive lists
  beforehand, but we use who really sat, so a "questionable" player counts as already decided. That is
  slightly generous to the model.
- **Healthy but unused players count as available.** A coach's decision not to use someone can't be known
  before the game.
- **After 15 games a player stops counting as out.** By then teammates' averages already reflect it.

The effect is real but small. In the training-period games of all 20 players, when a teammate who usually
scores over 20 was out, players beat their season average by about 1.9 points. Predictions miss by over 6,
and that situation was only 1 game in 6.

## Step 5: Prevent leakage

**Leakage** is when a feature contains information from the game being predicted or a later one. The
model then looks brilliant in testing and fails in real use. It is the most common way projects like
this report a false result.

The defense is the `shift(1)` in `past()`: every column moves down one game before any averaging, so a
row can only see earlier games. Opponent numbers move by date instead, because two of our players can
face the same team on the same night.

A test proves it. It scrambles every box score from 1 February 2024 onwards, rebuilds the features, and
checks that no feature up to and including that date changed. It keeps who played, because that is the
one thing assumed known in advance.

## Step 6: Split by time (`model.py`)

- **Development games**, before 15 January 2024: 1,000 rows. All choices are made here.
- **Test games**, from that date on: 386 rows. Used only for scoring.

A random split would be wrong. It would train on March games to predict February ones, which you can't
do in real life.

Within development, there are four rounds. Each trains on everything before a date and scores the
next stretch, so choosing a model also imitates predicting the future.

## Step 7: Train and choose

The models learn the **adjustment** to the player's season average instead of raw points. If they find
nothing useful, they fall back to the season average.

Three model types were tried:

- **ridge regression:** a weighted sum of the features, with large weights penalized
- **random forest:** the average of 400 decision trees
- **gradient boosting:** small trees, each correcting the previous ones

Each was tried with three lists of inputs. The best development result for each list:

| inputs | best model | development MAE |
|---|---|---|
| availability, home/away, back-to-back | random forest | **6.489** |
| form and availability | ridge | 6.523 |
| form only | ridge | 6.531 |
| *(season average, no model)* | | 6.491 |

The shortest list won. The form features mostly repeat what the season average already says, and with
about 1,000 rows extra columns give a model more chances to learn noise (**overfitting**). The winner only
just edges out the season average here, so a big win on the test games was never likely.

## Step 8: The final score

| predictor | training players, later games | players it never trained on, later games |
|---|---|---|
| season average so far | 6.195 | 6.504 |
| **chosen model** | **6.223** | **6.539** |
| last 20 games | 6.248 | 6.506 |
| last 10 games | 6.313 | 6.689 |
| last 5 games | 6.492 | 7.074 |

**Why two groups?** The 386 test games were already scored once, by the first version without
availability (it missed by 6.251). Looking at the same test games twice makes them a little less
trustworthy, because each look is another chance to get lucky. So the model was also scored on 355 later
games from the other 10 players in the database, whose later games had not been scored before. Both
groups agree: no gain over the season average.

**How sure is that?** Against the 20-game average, the 95% interval for the improvement runs from -2.4% to
+2.8% on the first group and from -3.6% to +1.8% on the second. Both include zero, so there is no evidence
of a real difference. The interval comes from a **bootstrap**: redraw the 10 players at random with
repeats, recompute, and do it 5,000 times. Whole players are redrawn because one player's games resemble
each other.

**A caveat about history.** Early development comparisons used all 20 players, on games before 15 January
2024 only. Predicting the adjustment to the season average was chosen at that stage.

## Step 9: Why the model didn't win

- **Most of the miss is luck.** Even each player's own average over the test games, known only in
  hindsight, misses by 6.06 (6.24 for the other group). The season average is already close to that.
- **Form features repeat each other.** Minutes, shots and recent points all say how much this player
  usually scores.
- **Availability is real but thin.** It matters by a couple of points in a minority of games, which is
  easily lost under swings of 6 or more.

## Step 10: What the tests cover (`tests/test_points.py`)

Leakage; averages against a hand calculation; who counts as out, on a small made-up team and on a known
real absence; training dates always before scored dates; no missing
values; the player list controlling the data; and bad input to the prediction command being rejected.

## Explaining it to someone

> I built a next-game points model on about 1,400 game logs. I split by date, wrote a test for leakage,
> and compared ridge, random forest and gradient boosting against rolling averages. It only tied a
> 20-game average, so I added who was out on both teams. That helped slightly and still didn't beat the
> season average, on the original players or on ten the model had never seen. Most of the error is
> game-to-game randomness, so in practice I'd use the average.

Questions you may get:

- **Why report a model that didn't win?** Knowing that a simple rule is enough saves building and
  maintaining something more complex. The method that shows it is the same one that would show a win.
- **Why not quote the 4.1% gain over the 5-game average?** It's true, but a 20-game average gets nearly
  the same gain with no model.
- **Is using who sat out cheating?** Only if it wasn't known beforehand. It usually is, and the assumption
  is written down. It also favors the model, and the model still didn't win.
- **How does this relate to inspection data?** The setup carries over: predict the next reading from
  past readings, use only what was known at the time, split by date, and compare with a simple rule such
  as "same as last time" before trusting a model.
