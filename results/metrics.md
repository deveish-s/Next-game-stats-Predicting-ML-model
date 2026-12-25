# Next-game points model

Written by `nba-points-train --write`. MAE is the average miss in points; lower is better.

- 10 players: Anthony Edwards, Bam Adebayo, Giannis Antetokounmpo, Jalen Brunson, James Harden, Jayson Tatum, Klay Thompson, Luka Doncic, Nikola Jokic, Shai Gilgeous-Alexander
- 1436 game logs, 1386 usable after dropping each player's first few games
- trained on 1000 games before 2024-01-15; 386 later games held out for the test
- chosen on development folds: model `ridge(alpha=10000)`, best rolling window `pts_avg_20`

## Development folds (used to choose)

| predictor | MAE |
|---|---|
| pts_avg_season | 6.491 |
| ridge(alpha=10000) | 6.531 |
| pts_avg_20 | 6.548 |
| ridge(alpha=3000) | 6.559 |
| random_forest(min_leaf=30) | 6.589 |
| random_forest(min_leaf=60) | 6.589 |
| gradient_boosting(loss=absolute_error, depth=2) | 6.595 |
| ridge(alpha=1000) | 6.598 |
| random_forest(min_leaf=10) | 6.601 |
| gradient_boosting(loss=absolute_error, depth=3) | 6.626 |
| gradient_boosting(loss=squared_error, depth=2) | 6.629 |
| ridge(alpha=300) | 6.657 |
| gradient_boosting(loss=squared_error, depth=3) | 6.659 |
| pts_avg_10 | 6.688 |
| ridge(alpha=100) | 6.725 |
| pts_avg_5 | 7.158 |
| pts_avg_3 | 7.535 |

## Held-out test games

| predictor | MAE | model's reduction |
|---|---|---|
| **ridge(alpha=10000)** | **6.251** | |
| pts_avg_3 | 6.985 | 10.5% |
| pts_avg_5 | 6.492 | 3.7% |
| pts_avg_10 | 6.313 | 1.0% |
| pts_avg_20 | 6.248 | -0.0% |
| pts_avg_season | 6.195 | -0.9% |

- For scale: a player's own average over these test games, known only in hindsight, still misses by 6.057.
- Against `pts_avg_20`: 95% interval for the reduction -3.2% to 2.5% (bootstrap over players), better for 6 of 10 players.
- Against `pts_avg_season`: 95% interval for the reduction -2.7% to 0.2% (bootstrap over players), better for 4 of 10 players.
