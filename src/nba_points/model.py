"""Train a next-game points model on the whole league and compare it with simple averages.

Two models run in sequence: the first forecasts tonight's minutes, the second predicts points
with that forecast as one of its inputs.

Seasons are split in time. Inputs, model type, settings and the baseline are chosen on
``VALID_SEASONS``, each predicted from earlier seasons only. ``TEST_SEASON`` is only scored
with those choices fixed.

Usage:
    nba-points-train --dev-only   # compare models without scoring the test season
    nba-points-train --write      # full run; saves results/metrics.md and .json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nba_points import config
from nba_points.data import load, read_players
from nba_points.features import (
    AVAILABILITY, BASELINES, FEATURE_SETS, FORM, MINUTES_BASELINES, MINUTES_FORECAST, SEASON_BASELINE, build_features,
)

VALID_SEASONS = (2023, 2024)
TEST_SEASON = 2025
REGULAR_MINUTES = 20  # "regulars" averaged at least this many minutes over their last 20 games
SEED = 0


def _boosting(leaves: int, learning_rate: float = 0.04, iterations: int = 250) -> HistGradientBoostingRegressor:
    # Squared error targets the mean, like the averages it is compared with. Training on absolute
    # error would aim at the median and lower the MAE without knowing anything more.
    return HistGradientBoostingRegressor(
        max_leaf_nodes=leaves, learning_rate=learning_rate, max_iter=iterations, min_samples_leaf=200,
        l2_regularization=10, early_stopping=False, random_state=SEED)


def candidates() -> dict:
    """Unfitted points models to compare."""
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=100)),
        "gradient boosting, 7 leaves": _boosting(7),
        "gradient boosting, 15 leaves": _boosting(15),
        "gradient boosting, 31 leaves": _boosting(31),
    }


class MinutesModel:
    """Forecasts tonight's minutes as an adjustment to the recency-weighted average."""

    inputs = FORM + AVAILABILITY

    def fit(self, rows: pd.DataFrame) -> "MinutesModel":
        self.regressor = _boosting(15).fit(rows[self.inputs], rows["minutes"] - rows["minutes_ewm"])
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return (rows["minutes_ewm"] + self.regressor.predict(rows[self.inputs])).clip(0, 48).to_numpy()


def _with_forecast(rows: pd.DataFrame, minutes: np.ndarray) -> pd.DataFrame:
    return rows.assign(**dict(zip(MINUTES_FORECAST, (
        minutes, minutes - rows["minutes_avg_season"], minutes * rows["pts_per_minute_20"]))))


def add_minutes_forecast(train: pd.DataFrame, later: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast minutes for ``train`` and for the ``later`` games, using only ``train`` to learn.

    Each training season is forecast by a model that didn't see it. Otherwise the points model
    would learn to trust forecasts that are better than the ones it gets on new games.
    """
    held_out = np.empty(len(train))
    for season in train["season"].unique():
        mask = (train["season"] == season).to_numpy()
        held_out[mask] = MinutesModel().fit(train[~mask]).predict(train[mask])
    return _with_forecast(train, held_out), _with_forecast(later, MinutesModel().fit(train).predict(later))


class PointsModel:
    """A feature set plus a regressor, predicting the adjustment to the season average."""

    def __init__(self, feature_set: str, regressor_name: str):
        self.inputs = FEATURE_SETS[feature_set]
        self.regressor = candidates()[regressor_name]

    def fit(self, rows: pd.DataFrame) -> "PointsModel":
        self.regressor.fit(rows[self.inputs], rows["pts"] - rows[SEASON_BASELINE])
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return rows[SEASON_BASELINE].to_numpy() + self.regressor.predict(rows[self.inputs])


def load_choice() -> PointsModel:
    """The unfitted model that won on the validation seasons, as recorded by --write."""
    metrics = json.loads((config.RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    return PointsModel(*metrics["chosen"])


def mae(actual, predicted) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def rmse(actual, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def validation_folds(data: pd.DataFrame):
    for season in VALID_SEASONS:
        yield data[data["season"] < season], data[data["season"] == season]


def compare_on_validation(data: pd.DataFrame) -> dict:
    """MAE over both validation seasons pooled, for every baseline, input list and regressor."""
    folds = [add_minutes_forecast(train, valid) for train, valid in validation_folds(data)]
    scored = pd.concat([valid for _, valid in folds])
    return {
        "games": len(scored),
        "baselines": {b: mae(scored["pts"], scored[b]) for b in BASELINES},
        "models": {
            feature_set: {
                name: mae(scored["pts"], np.concatenate(
                    [PointsModel(feature_set, name).fit(train).predict(valid) for train, valid in folds]))
                for name in candidates()
            }
            for feature_set in FEATURE_SETS
        },
        "minutes_baselines": {b: mae(scored["minutes"], scored[b]) for b in MINUTES_BASELINES},
        "minutes_model": mae(scored["minutes"], scored["minutes_forecast"]),
    }


def improvement_interval(player_ids: pd.Series, model_error: np.ndarray, baseline_error: np.ndarray,
                         n_boot: int = 2000) -> list[float]:
    """95% interval for the % MAE reduction, resampling whole players.

    One player's games share a role and a scoring level, so treating every game as
    independent would make the interval look tighter than it is.
    """
    sums = pd.DataFrame({"player": player_ids.to_numpy(), "m": model_error, "b": baseline_error})
    sums = sums.groupby("player").sum().to_numpy()
    picks = np.random.default_rng(SEED).integers(0, len(sums), size=(n_boot, len(sums)))
    totals = sums[picks].sum(axis=1)
    return np.percentile(100 * (1 - totals[:, 0] / totals[:, 1]), [2.5, 97.5]).tolist()


def score(rows: pd.DataFrame, predicted: np.ndarray) -> dict:
    """The model against every baseline on the same games."""
    actual = rows["pts"].to_numpy()
    model_error = np.abs(actual - predicted)
    out = {"games": len(rows), "players": rows["player_id"].nunique(),
           "mae": mae(actual, predicted), "rmse": rmse(actual, predicted), "baselines": {}}
    for b in BASELINES:
        baseline_mae = mae(actual, rows[b])
        out["baselines"][b] = {
            "mae": baseline_mae, "rmse": rmse(actual, rows[b]),
            "reduction_pct": 100 * (1 - out["mae"] / baseline_mae),
            "reduction_ci95": improvement_interval(rows["player_id"], model_error, np.abs(actual - rows[b].to_numpy())),
        }
    return out


def run(dev_only: bool = False) -> dict:
    data = build_features(load())
    dev, test = data[data["season"] < TEST_SEASON], data[data["season"] == TEST_SEASON]
    validation = compare_on_validation(dev)
    models = validation["models"]
    best = {fs: min(scores, key=scores.get) for fs, scores in models.items()}
    chosen = min(best, key=lambda fs: models[fs][best[fs]])
    result = {
        "train_rows": len(dev), "train_players": dev["player_id"].nunique(),
        "train_seasons": [int(dev["season"].min()), int(dev["season"].max())], "test_season": TEST_SEASON,
        "validation": validation, "best_per_feature_set": best, "chosen": [chosen, best[chosen]],
        "baseline": min(validation["baselines"], key=validation["baselines"].get),
        "minutes_baseline": min(validation["minutes_baselines"], key=validation["minutes_baselines"].get),
    }
    if dev_only:
        return result

    train, test = add_minutes_forecast(dev, test)
    predicted = {fs: PointsModel(fs, name).fit(train).predict(test) for fs, name in best.items()}
    named = read_players()
    if missing := set(named) - set(test["name"]):
        raise ValueError(f"in players.txt but not in the test season: {', '.join(sorted(missing))}")
    groups = {
        "every player": np.ones(len(test), dtype=bool),
        f"regulars ({REGULAR_MINUTES}+ minutes)": (test["minutes_avg_20"] >= REGULAR_MINUTES).to_numpy(),
        "the players in players.txt": test["name"].isin(named).to_numpy(),
    }
    result["test"] = {group: score(test[mask], predicted[chosen][mask]) for group, mask in groups.items()}
    result["test_mae_per_feature_set"] = {
        group: {fs: mae(test["pts"][mask], p[mask]) for fs, p in predicted.items()} for group, mask in groups.items()}
    result["test_minutes"] = {"model": mae(test["minutes"], test["minutes_forecast"]),
                              **{b: mae(test["minutes"], test[b]) for b in MINUTES_BASELINES}}
    errors = pd.DataFrame({"name": test["name"], "model": np.abs(test["pts"] - predicted[chosen]),
                           "baseline": np.abs(test["pts"] - test[result["baseline"]])})
    per_player = errors[errors["name"].isin(named)].groupby("name").agg(
        games=("model", "size"), model=("model", "mean"), baseline=("baseline", "mean"))
    result["per_player"] = per_player.reset_index().to_dict("records")
    return result


def season_name(season: int) -> str:
    return f"{season - 1}-{season % 100:02d}"


def to_markdown(r: dict) -> str:
    v = r["validation"]
    first, last = map(season_name, r["train_seasons"])
    lines = [
        "# Next-game points model", "",
        "Written by `nba-points-train --write`. MAE is the average miss in points; lower is better. RMSE weighs "
        "big misses more.", "",
        f"- trained on {r['train_rows']:,} player-games, {r['train_players']:,} players, {first} to {last}",
        f"- tested on {season_name(r['test_season'])}, which played no part in any choice",
        f"- chosen on {' and '.join(map(season_name, VALID_SEASONS))}: {r['chosen'][1]} with {r['chosen'][0]}; "
        f"strongest simple average `{r['baseline']}`", "",
        f"## Validation seasons (used to choose, {v['games']:,} player-games)", "",
        "| inputs | predictor | MAE |", "|---|---|---|",
    ]
    table = [("simple average", b, m) for b, m in v["baselines"].items()]
    table += [(fs, name, m) for fs, scores in v["models"].items() for name, m in scores.items()]
    lines += [f"| {fs} | {name} | {m:.3f} |" for fs, name, m in sorted(table, key=lambda row: row[2])]
    lines += ["", f"Minutes forecast: misses by {v['minutes_model']:.3f} minutes, against "
              f"{v['minutes_baselines'][r['minutes_baseline']]:.3f} for `{r['minutes_baseline']}`."]
    if "test" not in r:
        return "\n".join(lines) + "\n"

    lines += ["", f"## Test season, {season_name(r['test_season'])}"]
    for group, t in r["test"].items():
        lines += ["", f"### {group[0].upper() + group[1:]}: {t['games']:,} player-games, {t['players']} players", "",
                  "| predictor | MAE | RMSE | model's MAE reduction | 95% interval |", "|---|---|---|---|---|",
                  f"| **model** | **{t['mae']:.3f}** | **{t['rmse']:.3f}** | | |"]
        for b, s in t["baselines"].items():
            low, high = s["reduction_ci95"]
            lines.append(f"| {b} | {s['mae']:.3f} | {s['rmse']:.3f} | {s['reduction_pct']:.1f}% | "
                         f"{low:.1f}% to {high:.1f}% |")
    lines += ["", "### What each set of inputs adds", "",
              "| inputs | " + " | ".join(r["test"]) + " |", "|---|" + "---|" * len(r["test"])]
    for fs in FEATURE_SETS:
        lines.append(f"| {fs} | " + " | ".join(f"{m[fs]:.3f}" for m in r["test_mae_per_feature_set"].values()) + " |")
    lines += ["", "### Minutes forecast", "", "| predictor | MAE in minutes |", "|---|---|"]
    lines += [f"| {name} | {m:.3f} |" for name, m in r["test_minutes"].items()]
    lines += ["", "### Each player in players.txt", "", f"| player | games | model MAE | {r['baseline']} MAE |",
              "|---|---|---|---|"]
    lines += [f"| {p['name']} | {p['games']} | {p['model']:.2f} | {p['baseline']:.2f} |" for p in r["per_player"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev-only", action="store_true", help="skip the test season")
    ap.add_argument("--write", action="store_true", help="save the report under results/")
    args = ap.parse_args(argv)
    if args.dev_only and args.write:
        ap.error("--write saves the full report, so it can't be combined with --dev-only")

    result = run(args.dev_only)
    report = to_markdown(result)
    print(report)
    if args.write:
        (config.RESULTS_DIR / "metrics.md").write_text(report, encoding="utf-8")
        (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
