"""Turn raw game logs into one training row per game, using only earlier games.

The rule that keeps the evaluation honest: every feature for a game must be knowable
before tip-off. Per-player history is shifted by one game before any averaging, and
opponent history only uses strictly earlier dates. The box score of the game being
predicted appears once, as the target ``pts``.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from nba_points import config

ROLLING_WINDOWS = (3, 5, 10, 20)
ROLLING_BASELINES = [f"pts_avg_{w}" for w in ROLLING_WINDOWS]
SEASON_BASELINE = "pts_avg_season"
BASELINES = [*ROLLING_BASELINES, SEASON_BASELINE]
MIN_HISTORY = 5        # a player's first games have too little history to predict from
OPPONENT_PRIOR = 20    # pseudo-games pulling a thin opponent sample towards zero
SEASON_PRIOR = 5       # pseudo-games pulling early-season averages towards past form
MAX_REST_DAYS = 10     # a summer off and a two-week injury both just mean "rested"

FEATURES = [
    *BASELINES, "pts_avg_career", "pts_ewm", "pts_std_10",
    "minutes_last", "minutes_avg_5", "minutes_avg_20",
    "fga_avg_5", "fga_avg_20", "fta_avg_5", "fta_avg_20", "fg3a_avg_10", "ts_20",
    "opp_pts_vs_expected", "is_home", "rest_days", "back_to_back", "season_game_no",
]


def read_players(path: Path | str = config.PLAYERS_PATH) -> list[str]:
    lines = (line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def load_game_logs(players: list[str] | None = None, db_path: Path | str = config.DB_PATH) -> pd.DataFrame:
    """Every logged game for ``players`` (default: the names in players.txt)."""
    players = read_players() if players is None else players
    query = "SELECT p.name, g.* FROM player_game_logs g JOIN players p USING (player_id)"
    with closing(sqlite3.connect(db_path)) as conn:
        logs = pd.read_sql_query(query, conn, parse_dates=["game_date"])
    if missing := set(players) - set(logs["name"]):
        raise ValueError(f"not in {db_path}: {', '.join(sorted(missing))}")
    return logs[logs["name"].isin(players)].reset_index(drop=True)


def _opponent_effect(df: pd.DataFrame, surprise: pd.Series) -> pd.Series:
    """How far players have landed above or below their own form against this opponent so far."""
    daily = (
        df.assign(surprise=surprise)
        .groupby(["season", "opponent", "game_date"])["surprise"].agg(["sum", "count"])
    )
    # Shift by date, not by row: two roster players facing the same team on the same
    # night must not see each other's result.
    earlier = daily.groupby(level=["season", "opponent"]).transform(lambda s: s.cumsum().shift(1, fill_value=0))
    effect = (earlier["sum"] / (earlier["count"] + OPPONENT_PRIOR)).rename("effect")
    return df.join(effect, on=["season", "opponent", "game_date"])["effect"]


def build_features(logs: pd.DataFrame) -> pd.DataFrame:
    """One row per game: identifiers, FEATURES, and the target ``pts``."""
    df = logs.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    player = df["player_id"]

    def past(column: str) -> pd.Series:
        """The column as it stood before each game (previous game's value on each row)."""
        return df.groupby("player_id")[column].shift(1)

    def rolling(column: str, window: int, how: str = "mean") -> pd.Series:
        grouped = past(column).groupby(player).rolling(window, min_periods=min(window, MIN_HISTORY))
        return grouped.agg(how).reset_index(level=0, drop=True)

    out = df[["player_id", "name", "game_id", "season", "game_date", "opponent", "pts"]].copy()
    for w in ROLLING_WINDOWS:
        out[f"pts_avg_{w}"] = rolling("pts", w)
    out["pts_avg_career"] = past("pts").groupby(player).expanding().mean().reset_index(level=0, drop=True)
    out["pts_ewm"] = past("pts").groupby(player).transform(lambda s: s.ewm(halflife=8).mean())
    out["pts_std_10"] = rolling("pts", 10, "std")

    # Season-to-date average, leaning on recent form until the season has some games in it.
    by_season = df.groupby(["player_id", "season"])
    out["season_game_no"] = by_season.cumcount()
    season_pts = by_season["pts"].cumsum() - df["pts"]
    out["pts_avg_season"] = (season_pts + SEASON_PRIOR * out["pts_avg_20"]) / (out["season_game_no"] + SEASON_PRIOR)

    out["minutes_last"] = past("minutes")
    for column, windows in {"minutes": (5, 20), "fga": (5, 20), "fta": (5, 20), "fg3a": (10,)}.items():
        for w in windows:
            out[f"{column}_avg_{w}"] = rolling(column, w)
    attempts = 2 * (rolling("fga", 20, "sum") + 0.44 * rolling("fta", 20, "sum"))
    out["ts_20"] = rolling("pts", 20, "sum") / attempts.replace(0, np.nan)

    out["opp_pts_vs_expected"] = _opponent_effect(df, df["pts"] - out["pts_avg_20"])
    out["is_home"] = df["is_home"]
    rest = df.groupby("player_id")["game_date"].diff().dt.days
    out["rest_days"] = rest.clip(upper=MAX_REST_DAYS)
    out["back_to_back"] = (rest == 1).astype(int)

    enough_history = df.groupby("player_id").cumcount() >= MIN_HISTORY
    return out[enough_history].sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
