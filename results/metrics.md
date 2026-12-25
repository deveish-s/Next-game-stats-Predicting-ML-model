# Next-game points model

Written by `nba-points-train --write`. MAE is the average miss in points; lower is better. RMSE weighs big misses more.

- trained on 195,288 player-games, 1,140 players, 2016-17 to 2023-24
- tested on 2024-25, which played no part in any choice
- chosen on 2022-23 and 2023-24: ridge with form + availability + minutes forecast; strongest simple average `pts_ewm`

## Validation seasons (used to choose, 51,203 player-games)

| inputs | predictor | MAE |
|---|---|---|
| form + availability + minutes forecast | ridge | 4.466 |
| form + availability + minutes forecast | gradient boosting, 15 leaves | 4.480 |
| form + availability | ridge | 4.480 |
| form + availability + minutes forecast | gradient boosting, 31 leaves | 4.481 |
| form + availability + minutes forecast | gradient boosting, 7 leaves | 4.483 |
| form + availability | gradient boosting, 31 leaves | 4.485 |
| form + availability | gradient boosting, 15 leaves | 4.489 |
| form + availability | gradient boosting, 7 leaves | 4.501 |
| form | ridge | 4.556 |
| form | gradient boosting, 31 leaves | 4.560 |
| form | gradient boosting, 15 leaves | 4.564 |
| form | gradient boosting, 7 leaves | 4.572 |
| simple average | pts_ewm | 4.648 |
| simple average | pts_avg_season | 4.667 |
| simple average | pts_avg_20 | 4.713 |
| simple average | pts_avg_10 | 4.725 |
| simple average | pts_avg_5 | 4.834 |

Minutes forecast: misses by 4.669 minutes, against 5.190 for `minutes_avg_5`.

## Test season, 2024-25

### Every player: 25,697 player-games, 555 players

| predictor | MAE | RMSE | model's MAE reduction | 95% interval |
|---|---|---|---|---|
| **model** | **4.506** | **5.876** | | |
| pts_avg_5 | 4.870 | 6.408 | 7.5% | 7.0% to 8.0% |
| pts_avg_10 | 4.745 | 6.214 | 5.0% | 4.5% to 5.6% |
| pts_avg_20 | 4.723 | 6.180 | 4.6% | 4.0% to 5.2% |
| pts_ewm | 4.660 | 6.097 | 3.3% | 2.8% to 3.8% |
| pts_avg_season | 4.691 | 6.158 | 3.9% | 3.4% to 4.5% |

### Regulars (20+ minutes): 15,751 player-games, 348 players

| predictor | MAE | RMSE | model's MAE reduction | 95% interval |
|---|---|---|---|---|
| **model** | **5.132** | **6.545** | | |
| pts_avg_5 | 5.547 | 7.093 | 7.5% | 6.9% to 8.1% |
| pts_avg_10 | 5.381 | 6.843 | 4.6% | 4.1% to 5.2% |
| pts_avg_20 | 5.343 | 6.786 | 3.9% | 3.4% to 4.5% |
| pts_ewm | 5.271 | 6.708 | 2.6% | 2.2% to 3.1% |
| pts_avg_season | 5.310 | 6.766 | 3.3% | 2.8% to 3.9% |

### The players in players.txt: 708 player-games, 10 players

| predictor | MAE | RMSE | model's MAE reduction | 95% interval |
|---|---|---|---|---|
| **model** | **6.303** | **8.147** | | |
| pts_avg_5 | 6.805 | 8.761 | 7.4% | 5.4% to 9.4% |
| pts_avg_10 | 6.630 | 8.462 | 4.9% | 3.8% to 6.1% |
| pts_avg_20 | 6.529 | 8.338 | 3.5% | 1.8% to 5.4% |
| pts_ewm | 6.443 | 8.273 | 2.2% | 1.0% to 3.4% |
| pts_avg_season | 6.385 | 8.212 | 1.3% | -0.0% to 2.7% |

### What each set of inputs adds

| inputs | every player | regulars (20+ minutes) | the players in players.txt |
|---|---|---|---|
| form | 4.588 | 5.186 | 6.336 |
| form + availability | 4.519 | 5.145 | 6.320 |
| form + availability + minutes forecast | 4.506 | 5.132 | 6.303 |

### Minutes forecast

| predictor | MAE in minutes |
|---|---|
| model | 4.599 |
| minutes_avg_5 | 5.129 |
| minutes_avg_10 | 5.197 |
| minutes_avg_20 | 5.381 |
| minutes_ewm | 5.194 |
| minutes_avg_season | 5.325 |

### Each player in players.txt

| player | games | model MAE | pts_ewm MAE |
|---|---|---|---|
| Anthony Edwards | 79 | 7.35 | 7.33 |
| Bam Adebayo | 78 | 5.37 | 5.51 |
| Giannis Antetokounmpo | 67 | 5.62 | 5.70 |
| Jalen Brunson | 65 | 7.49 | 7.86 |
| James Harden | 79 | 5.53 | 5.84 |
| Jayson Tatum | 72 | 6.50 | 6.55 |
| Klay Thompson | 72 | 5.65 | 5.80 |
| Luka Doncic | 50 | 6.74 | 7.09 |
| Nikola Jokic | 70 | 7.24 | 7.30 |
| Shai Gilgeous-Alexander | 76 | 5.85 | 5.85 |
