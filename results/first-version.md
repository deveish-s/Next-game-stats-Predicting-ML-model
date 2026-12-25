# First version: 10 players, 1,436 games

Kept for the record. This model and its data were replaced by the league-wide one in [metrics.md](metrics.md).
Its code is in the git history before that change.

Written by `nba-points-train --write`. MAE is the average miss in points; lower is better.

- 10 players: Anthony Edwards, Bam Adebayo, Giannis Antetokounmpo, Jalen Brunson, James Harden, Jayson Tatum, Klay Thompson, Luka Doncic, Nikola Jokic, Shai Gilgeous-Alexander
- 1436 game logs, 1386 usable after dropping each player's first few games
- trained on 1000 games before 2024-01-15; 386 later games held out for the test
- chosen on development folds: `availability` + `random_forest(min_leaf=60)`, best rolling window `pts_avg_20`

## Development folds (used to choose)

| inputs | predictor | MAE |
|---|---|---|
| availability | random_forest(min_leaf=60) | 6.489 |
| baseline | pts_avg_season | 6.491 |
| availability | ridge(alpha=1000) | 6.499 |
| availability | ridge(alpha=3000) | 6.499 |
| availability | ridge(alpha=10000) | 6.506 |
| availability | ridge(alpha=300) | 6.516 |
| availability | random_forest(min_leaf=30) | 6.520 |
| form+availability | ridge(alpha=10000) | 6.523 |
| form | ridge(alpha=10000) | 6.531 |
| availability | ridge(alpha=100) | 6.537 |
| form+availability | ridge(alpha=3000) | 6.544 |
| baseline | pts_avg_20 | 6.548 |
| form | ridge(alpha=3000) | 6.559 |
| availability | random_forest(min_leaf=10) | 6.567 |
| form+availability | random_forest(min_leaf=60) | 6.570 |
| form+availability | random_forest(min_leaf=30) | 6.573 |
| availability | gradient_boosting(loss=squared_error, depth=2) | 6.581 |
| form+availability | ridge(alpha=1000) | 6.581 |
| availability | gradient_boosting(loss=absolute_error, depth=2) | 6.585 |
| form | random_forest(min_leaf=30) | 6.589 |
| form | random_forest(min_leaf=60) | 6.589 |
| form | gradient_boosting(loss=absolute_error, depth=2) | 6.595 |
| form | ridge(alpha=1000) | 6.598 |
| form | random_forest(min_leaf=10) | 6.601 |
| form+availability | random_forest(min_leaf=10) | 6.602 |
| form+availability | gradient_boosting(loss=absolute_error, depth=3) | 6.603 |
| form+availability | gradient_boosting(loss=absolute_error, depth=2) | 6.604 |
| form+availability | gradient_boosting(loss=squared_error, depth=3) | 6.609 |
| availability | gradient_boosting(loss=squared_error, depth=3) | 6.612 |
| form | gradient_boosting(loss=absolute_error, depth=3) | 6.626 |
| form | gradient_boosting(loss=squared_error, depth=2) | 6.629 |
| form+availability | gradient_boosting(loss=squared_error, depth=2) | 6.633 |
| form+availability | ridge(alpha=300) | 6.643 |
| availability | gradient_boosting(loss=absolute_error, depth=3) | 6.643 |
| form | ridge(alpha=300) | 6.657 |
| form | gradient_boosting(loss=squared_error, depth=3) | 6.659 |
| baseline | pts_avg_10 | 6.688 |
| form+availability | ridge(alpha=100) | 6.719 |
| form | ridge(alpha=100) | 6.725 |
| baseline | pts_avg_5 | 7.158 |
| baseline | pts_avg_3 | 7.535 |

## Held-out later games, same players

| predictor | MAE | model's reduction |
|---|---|---|
| **chosen model** | **6.223** | |
| pts_avg_3 | 6.985 | 10.9% |
| pts_avg_5 | 6.492 | 4.1% |
| pts_avg_10 | 6.313 | 1.4% |
| pts_avg_20 | 6.248 | 0.4% |
| pts_avg_season | 6.195 | -0.5% |

- For scale: a player's own average over these 386 games, known only in hindsight, still misses by 6.057.
- Against `pts_avg_20`: 95% interval for the reduction -2.4% to 2.8% (bootstrap over players), better for 5 of 10 players.
- Against `pts_avg_season`: 95% interval for the reduction -2.1% to 0.8% (bootstrap over players), better for 5 of 10 players.

Best development model for each set of inputs, on the same games:

| inputs | model | MAE |
|---|---|---|
| form | ridge(alpha=10000) | 6.251 |
| form+availability | ridge(alpha=10000) | 6.238 |
| availability | random_forest(min_leaf=60) | 6.223 |

## Held-out later games, players the model never trained on

Cade Cunningham, Devin Booker, Donovan Mitchell, Draymond Green, Kevin Durant, LeBron James, Stephen Curry, Tyrese Haliburton, Tyrese Maxey, Victor Wembanyama

| predictor | MAE | model's reduction |
|---|---|---|
| **chosen model** | **6.539** | |
| pts_avg_3 | 7.406 | 11.7% |
| pts_avg_5 | 7.074 | 7.6% |
| pts_avg_10 | 6.689 | 2.2% |
| pts_avg_20 | 6.506 | -0.5% |
| pts_avg_season | 6.504 | -0.5% |

- For scale: a player's own average over these 355 games, known only in hindsight, still misses by 6.238.
- Against `pts_avg_20`: 95% interval for the reduction -3.6% to 1.8% (bootstrap over players), better for 4 of 10 players.
- Against `pts_avg_season`: 95% interval for the reduction -2.4% to 1.1% (bootstrap over players), better for 3 of 10 players.
