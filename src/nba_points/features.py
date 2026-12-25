"""Turn box scores into one row per player and game, using only what was known before tip-off.

The rule that keeps the evaluation honest: per-player history is shifted by one game before any
averaging, and opponent history only uses strictly earlier dates. The box score of the game
being predicted appears only as the targets ``pts`` and ``minutes``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nba_points.availability import missing_by_team_game

MIN_HISTORY = 5        # a player's first games have too little history to predict from
SEASON_PRIOR = 5       # pseudo-games pulling early-season averages towards the last 20 games
OPPONENT_PRIOR = 100   # pseudo-games pulling a thin opponent sample towards zero
MAX_REST_DAYS = 10     # a summer off and a two-week injury both just mean "rested"

SEASON_BASELINE = "pts_avg_season"
BASELINES = ["pts_avg_5", "pts_avg_10", "pts_avg_20", "pts_ewm", SEASON_BASELINE]
MINUTES_BASELINES = ["minutes_avg_5", "minutes_avg_10", "minutes_avg_20", "minutes_ewm", "minutes_avg_season"]

FORM = [
    *BASELINES, "pts_avg_3", "pts_avg_career", "pts_std_10",
    *MINUTES_BASELINES, "minutes_last", "minutes_avg_3", "minutes_std_10",
    "started_last", "started_avg_5", "started_avg_20",
    "fga_avg_5", "fga_avg_20", "fta_avg_5", "fta_avg_20", "fg3a_avg_20", "ts_20", "pts_per_minute_20",
    "opp_pts_vs_expected", "is_home", "rest_days", "back_to_back", "season_game_no", "games_with_team",
]
# Who is out tonight. "change" compares tonight with the player's own last 20 games, because
# those averages already include the effect of anyone who was missing in them.
AVAILABILITY = [
    "team_out_pts", "team_out_minutes", "team_out_top_scorer", "team_out_same_position",
    "team_out_pts_change", "team_out_minutes_change", "team_out_same_position_change",
    "opp_out_pts", "opp_out_minutes", "opp_out_top_scorer", "own_games_missed",
]
# Filled in by the minutes model (model.py), not here.
MINUTES_FORECAST = ["minutes_forecast", "minutes_forecast_change", "pts_from_minutes"]

FEATURE_SETS = {
    "form": FORM,
    "form + availability": FORM + AVAILABILITY,
    "form + availability + minutes forecast": FORM + AVAILABILITY + MINUTES_FORECAST,
}


def _opponent_effect(df: pd.DataFrame, surprise: pd.Series) -> pd.Series:
    """How far players have landed above or below their own form against this opponent this season."""
    daily = (
        df.assign(surprise=surprise)
        .groupby(["season", "opponent", "game_date"])["surprise"].agg(["sum", "count"])
    )
    # Shift by date, not by row: players facing the same team on the same night must not
    # see each other's result.
    totals = daily.groupby(level=["season", "opponent"]).cumsum()
    earlier = totals.groupby(level=["season", "opponent"]).shift(1, fill_value=0)
    effect = (earlier["sum"] / (earlier["count"] + OPPONENT_PRIOR)).rename("effect")
    return df.join(effect, on=["season", "opponent", "game_date"])["effect"]


def _availability(df: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    missing = missing_by_team_game(league)
    out = pd.DataFrame(index=df.index)
    for side, prefix in {"team": "team", "opponent": "opp"}.items():
        rows = df[["game_id", side]].merge(
            missing.rename(columns={"team": side}), how="left", on=["game_id", side], validate="m:1")
        for c in ("out_pts", "out_minutes", "out_top_scorer"):
            out[f"{prefix}_{c}"] = rows[c]
        if side == "team":
            by_position = rows[["out_minutes_G", "out_minutes_F", "out_minutes_C"]].to_numpy()
            out["team_out_same_position"] = by_position[np.arange(len(df)), df["position"].map("GFC".index)]
    player = df["player_id"]
    for c in ("team_out_pts", "team_out_minutes", "team_out_same_position"):
        before = out.groupby(player)[c].shift(1)
        recent = before.groupby(player).rolling(20, min_periods=1).mean().reset_index(level=0, drop=True)
        out[f"{c}_change"] = out[c] - recent

    # Team games the player sat out since last appearing, within the same season and team.
    schedule = league.drop_duplicates(["game_id", "team"]).sort_values(["game_date", "game_id"])
    schedule = schedule.assign(number=schedule.groupby(["season", "team"]).cumcount())
    number = df[["game_id", "team"]].merge(
        schedule[["game_id", "team", "number"]], how="left", on=["game_id", "team"])["number"]
    gap = number.groupby([player, df["season"], df["team"]]).diff() - 1
    out["own_games_missed"] = gap.fillna(0).clip(upper=MAX_REST_DAYS)
    return out


def build_features(league: pd.DataFrame) -> pd.DataFrame:
    """One row per game played: identifiers, FORM, AVAILABILITY, and the targets ``pts`` and ``minutes``."""
    df = league[league["unused"] == 0].sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    player = df["player_id"]
    past = df.groupby("player_id")[["pts", "minutes", "started", "fga", "fta", "fg3a"]].shift(1)

    def rolling(column: str, window: int, how: str = "mean") -> pd.Series:
        grouped = past[column].groupby(player).rolling(window, min_periods=min(window, MIN_HISTORY))
        return grouped.agg(how).reset_index(level=0, drop=True)

    out = df[["player_id", "name", "game_id", "season", "game_date", "team", "opponent", "pts", "minutes"]].copy()
    for column, windows in {"pts": (3, 5, 10, 20), "minutes": (3, 5, 10, 20), "started": (5, 20),
                            "fga": (5, 20), "fta": (5, 20), "fg3a": (20,)}.items():
        for w in windows:
            out[f"{column}_avg_{w}"] = rolling(column, w)

    games_played = df.groupby("player_id").cumcount()
    out["pts_avg_career"] = past["pts"].fillna(0).groupby(player).cumsum() / games_played.replace(0, np.nan)
    by_season = df.groupby(["player_id", "season"])
    out["season_game_no"] = by_season.cumcount()
    for column in ("pts", "minutes"):
        ewm = past[column].groupby(player).ewm(halflife=8).mean()
        out[f"{column}_ewm"] = ewm.reset_index(level=0, drop=True)
        out[f"{column}_std_10"] = rolling(column, 10, "std")
        # Season to date, leaning on recent form until the season has some games in it.
        season_total = by_season[column].cumsum() - df[column]
        out[f"{column}_avg_season"] = (
            (season_total + SEASON_PRIOR * out[f"{column}_avg_20"]) / (out["season_game_no"] + SEASON_PRIOR))
    out["minutes_last"], out["started_last"] = past["minutes"], past["started"]
    out["games_with_team"] = df.groupby(["player_id", "season", "team"]).cumcount().clip(upper=20)

    attempts = 2 * (out["fga_avg_20"] + 0.44 * out["fta_avg_20"])
    out["ts_20"] = (out["pts_avg_20"] / attempts.replace(0, np.nan)).fillna(0)
    out["pts_per_minute_20"] = out["pts_avg_20"] / out["minutes_avg_20"]

    out["opp_pts_vs_expected"] = _opponent_effect(df, df["pts"] - out["pts_avg_20"])
    out["is_home"] = df["is_home"]
    rest = df.groupby("player_id")["game_date"].diff().dt.days
    out["rest_days"] = rest.clip(upper=MAX_REST_DAYS)
    out["back_to_back"] = (rest == 1).astype(int)
    out = pd.concat([out, _availability(df, league)], axis=1)

    out = out[games_played >= MIN_HISTORY]
    return out.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
