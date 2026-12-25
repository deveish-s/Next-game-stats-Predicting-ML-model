"""Train and evaluate a next-game points model against rolling-average baselines.

The games are split by date. Everything before ``TEST_START`` is development data: the
model type, its settings, its inputs and the baseline window are all chosen there with
expanding-window folds (train on the past, score the next block). The held-out games
from ``TEST_START`` on are only scored with the choices already fixed.

Models learn the *adjustment* to a player's season average rather than raw points, so
with nothing useful to say they fall back to that average instead of to a league mean.

Usage:
    nba-points-train --dev-only   # compare models without touching the test games
    nba-points-train              # also score the held-out test games
    nba-points-train --write      # and save results/metrics.md and .json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nba_points import config
from nba_points.features import (
    BASELINES, FEATURE_SETS, ROLLING_BASELINES, SEASON_BASELINE, all_players,
    build_features, load_game_logs, read_players,
)

TEST_START = "2024-01-15"  # roughly the second half of 2023-24
# Each fold trains on every game before its start and scores games up to the next start.
FOLD_STARTS = ("2023-01-15", "2023-03-01", "2023-10-24", "2023-12-01")
SEED = 0


def candidates() -> dict:
    """Unfitted models to compare. Small grids: there are only about 1,000 rows to learn from."""
    models = {f"ridge(alpha={a})": make_pipeline(StandardScaler(), Ridge(alpha=a))
              for a in (100, 300, 1000, 3000, 10000)}
    for leaf in (10, 30, 60):
        models[f"random_forest(min_leaf={leaf})"] = RandomForestRegressor(
            n_estimators=400, min_samples_leaf=leaf, max_features=0.33, random_state=SEED, n_jobs=-1)
    for loss in ("squared_error", "absolute_error"):
        for depth in (2, 3):
            models[f"gradient_boosting(loss={loss}, depth={depth})"] = HistGradientBoostingRegressor(
                loss=loss, max_depth=depth, learning_rate=0.03, max_iter=150, min_samples_leaf=40,
                l2_regularization=10, early_stopping=False, random_state=SEED)
    return models


class PointsModel:
    """One candidate: a feature set plus a regressor, predicting season average + adjustment."""

    def __init__(self, feature_set: str, regressor_name: str):
        self.features = FEATURE_SETS[feature_set]
        self.regressor = candidates()[regressor_name]

    def fit(self, rows: pd.DataFrame) -> "PointsModel":
        self.regressor.fit(rows[self.features], rows["pts"] - rows[SEASON_BASELINE])
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return rows[SEASON_BASELINE].to_numpy() + self.regressor.predict(rows[self.features])


def load_choice() -> PointsModel:
    """The unfitted model that won on the development folds, as recorded by --write."""
    metrics = json.loads((config.RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    return PointsModel(*metrics["chosen"])


def mae(actual, predicted) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    is_test = data["game_date"] >= TEST_START
    return data[~is_test], data[is_test]


def dev_folds(dev: pd.DataFrame):
    for start, end in zip(FOLD_STARTS, (*FOLD_STARTS[1:], TEST_START)):
        yield dev[dev["game_date"] < start], dev[(dev["game_date"] >= start) & (dev["game_date"] < end)]


def compare_on_dev(dev: pd.DataFrame) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """MAE over all fold predictions pooled: per baseline, and per feature set and regressor."""
    folds = list(dev_folds(dev))
    scored = pd.concat([valid for _, valid in folds])
    baseline_mae = {b: mae(scored["pts"], scored[b]) for b in BASELINES}
    model_mae = {
        feature_set: {
            name: mae(scored["pts"], np.concatenate(
                [PointsModel(feature_set, name).fit(train).predict(valid) for train, valid in folds]))
            for name in candidates()
        }
        for feature_set in FEATURE_SETS
    }
    return baseline_mae, model_mae


def improvement_interval(test: pd.DataFrame, model_error: np.ndarray, baseline_error: np.ndarray,
                         n_boot: int = 5000) -> tuple[float, float]:
    """95% interval for the % MAE reduction, resampling whole players.

    One player's games share a role and a scoring level, so treating every game as
    independent would make the interval look tighter than it is.
    """
    sums = pd.DataFrame({"player": test["player_id"].to_numpy(), "m": model_error, "b": baseline_error})
    sums = sums.groupby("player").sum().to_numpy()
    picks = np.random.default_rng(SEED).integers(0, len(sums), size=(n_boot, len(sums)))
    totals = sums[picks].sum(axis=1)
    low, high = np.percentile(100 * (1 - totals[:, 0] / totals[:, 1]), [2.5, 97.5])
    return float(low), float(high)


def score(model: PointsModel, test: pd.DataFrame, rolling_baseline: str) -> dict:
    """A fitted model against every baseline on games it was not trained on."""
    model_error = np.abs(test["pts"].to_numpy() - model.predict(test))
    out = {"games": len(test), "model_mae": float(model_error.mean()), "baselines": {}, "versus": {}}
    # Not a fair predictor: it knows each player's average over the test games themselves.
    # It shows how much of the miss is game-to-game swing that no average can remove.
    out["hindsight_mae"] = mae(test["pts"], test.groupby("player_id")["pts"].transform("mean"))
    for b in BASELINES:
        baseline_mae = mae(test["pts"], test[b])
        out["baselines"][b] = {"mae": baseline_mae, "reduction_pct": 100 * (1 - out["model_mae"] / baseline_mae)}
    for b in (rolling_baseline, SEASON_BASELINE):
        errors = pd.DataFrame({"name": test["name"].to_numpy(), "model": model_error,
                               "baseline": np.abs((test["pts"] - test[b]).to_numpy())})
        per_player = errors.groupby("name").mean()
        out["versus"][b] = {
            "reduction_ci95": improvement_interval(test, model_error, errors["baseline"].to_numpy()),
            "players_improved": int((per_player["model"] < per_player["baseline"]).sum()),
            "players": len(per_player),
        }
    return out


def run(db_path: Path | str = config.DB_PATH, dev_only: bool = False) -> dict:
    players = read_players()
    logs = load_game_logs(players, db_path)
    data = build_features(logs)
    dev, test = split(data)
    baseline_mae, model_mae = compare_on_dev(dev)
    best = {fs: min(scores, key=scores.get) for fs, scores in model_mae.items()}
    chosen = min(best, key=lambda fs: model_mae[fs][best[fs]])
    rolling = min(ROLLING_BASELINES, key=baseline_mae.get)
    result = {
        "players": sorted(players), "game_logs": len(logs), "usable_rows": len(data),
        "train_rows": len(dev), "test_rows": len(test), "test_start": TEST_START,
        "dev_baseline_mae": baseline_mae, "dev_model_mae": model_mae,
        "best_per_feature_set": best, "chosen": [chosen, best[chosen]], "rolling_baseline": rolling,
    }
    if dev_only:
        return result

    fitted = {fs: PointsModel(fs, name).fit(dev) for fs, name in best.items()}
    result["test"] = score(fitted[chosen], test, rolling)
    result["test_mae_per_feature_set"] = {fs: mae(test["pts"], m.predict(test)) for fs, m in fitted.items()}
    # A second opinion: the same fitted model on the later games of players it never trained on.
    others = sorted(set(all_players(db_path)) - set(players))
    if others:
        _, other_test = split(build_features(load_game_logs(others, db_path)))
        result["other_players"] = others
        result["other_players_test"] = score(fitted[chosen], other_test, rolling)
    return result


def _score_table(name: str, t: dict) -> list[str]:
    lines = ["| predictor | MAE | model's reduction |", "|---|---|---|", f"| **{name}** | **{t['model_mae']:.3f}** | |"]
    lines += [f"| {b} | {v['mae']:.3f} | {v['reduction_pct']:.1f}% |" for b, v in t["baselines"].items()]
    lines += ["", f"- For scale: a player's own average over these {t['games']} games, known only in hindsight, "
              f"still misses by {t['hindsight_mae']:.3f}."]
    for b, v in t["versus"].items():
        low, high = v["reduction_ci95"]
        lines.append(f"- Against `{b}`: 95% interval for the reduction {low:.1f}% to {high:.1f}% (bootstrap over "
                     f"players), better for {v['players_improved']} of {v['players']} players.")
    return lines


def to_markdown(r: dict) -> str:
    chosen = " + ".join(f"`{part}`" for part in r["chosen"])
    lines = [
        "# Next-game points model", "",
        "Written by `nba-points-train --write`. MAE is the average miss in points; lower is better.", "",
        f"- {len(r['players'])} players: {', '.join(r['players'])}",
        f"- {r['game_logs']} game logs, {r['usable_rows']} usable after dropping each player's first few games",
        f"- trained on {r['train_rows']} games before {r['test_start']}; "
        f"{r['test_rows']} later games held out for the test",
        f"- chosen on development folds: {chosen}, best rolling window `{r['rolling_baseline']}`", "",
        "## Development folds (used to choose)", "", "| inputs | predictor | MAE |", "|---|---|---|",
    ]
    dev = [("baseline", b, m) for b, m in r["dev_baseline_mae"].items()]
    dev += [(fs, name, m) for fs, scores in r["dev_model_mae"].items() for name, m in scores.items()]
    lines += [f"| {fs} | {name} | {m:.3f} |" for fs, name, m in sorted(dev, key=lambda row: row[2])]
    if "test" in r:
        lines += ["", "## Held-out later games, same players", "", *_score_table("chosen model", r["test"]), "",
                  "Best development model for each set of inputs, on the same games:", "",
                  "| inputs | model | MAE |", "|---|---|---|"]
        lines += [f"| {fs} | {r['best_per_feature_set'][fs]} | {m:.3f} |"
                  for fs, m in r["test_mae_per_feature_set"].items()]
    if "other_players_test" in r:
        lines += ["", "## Held-out later games, players the model never trained on", "",
                  f"{', '.join(r['other_players'])}", "", *_score_table("chosen model", r["other_players_test"])]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=config.DB_PATH)
    ap.add_argument("--dev-only", action="store_true", help="skip the held-out test games")
    ap.add_argument("--write", action="store_true", help="save the report under results/")
    args = ap.parse_args(argv)
    if args.dev_only and args.write:
        ap.error("--write saves the full report, so it can't be combined with --dev-only")

    result = run(args.db, args.dev_only)
    report = to_markdown(result)
    print(report)
    if args.write:
        (config.RESULTS_DIR / "metrics.md").write_text(report, encoding="utf-8")
        (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
