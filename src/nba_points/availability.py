"""Who was missing from each team in each game, and how much they usually contribute.

NBA box scores mostly leave out players who were ruled out, so absences are inferred: a
player is "out" if they played for the team in its last ``ROTATION_GAMES`` games and did not
play in this one. Their size is their own average in earlier games for that team.

Assumption: who is out is known before tip-off. Teams publish injury reports and inactive
lists before the game, but this uses who actually sat, so a player listed as questionable
counts as already decided. A healthy player the coach never used ("DNP - Coach's
Decision") counts as available, because nobody could know that beforehand.

Usage:
    python -m nba_points.availability    # rebuild data/appearances.csv.gz from the mirror
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from nba_points import config

MIRROR = "https://raw.githubusercontent.com/NocturneBear/NBA-Data-2010-2024/main"
MIRROR_FILES = [f"regular_season_box_scores_2010_2024_part_{i}.csv" for i in (1, 2, 3)]
SEASONS = ("2022-23", "2023-24")

ROTATION_GAMES = 15  # someone out longer than this is already reflected in teammates' averages
FORM_GAMES = 20      # a player's usual contribution: their average over this many appearances


def _minutes(value: str) -> float:
    minutes, _, seconds = str(value).partition(":")
    return round(int(minutes) + int(seconds or 0) / 60, 2)


def build_appearances(out_path: Path = config.APPEARANCES_PATH) -> pd.DataFrame:
    """Download the league-wide box scores and keep who played, plus coach's-decision DNPs."""
    parts = []
    for name in MIRROR_FILES:
        with urllib.request.urlopen(f"{MIRROR}/{name}") as response:
            part = pd.read_csv(response, dtype={"gameId": str, "minutes": str})
        parts.append(part[part["season_year"].isin(SEASONS)])
    raw = pd.concat(parts)
    raw["coach_decision"] = raw["comment"].fillna("").str.contains("Coach's Decision").astype(int)
    raw["minutes"] = raw["minutes"].map(_minutes, na_action="ignore").fillna(0)
    raw = raw[(raw["minutes"] > 0) | (raw["coach_decision"] == 1)]
    table = pd.DataFrame({
        "season": raw["season_year"], "game_date": raw["game_date"].str[:10],
        "game_id": raw["gameId"].str.zfill(10), "team": raw["teamTricode"], "player": raw["personName"],
        "player_id": raw["personId"], "minutes": raw["minutes"], "pts": raw["points"],
        "coach_decision": raw["coach_decision"],
    }).sort_values(["game_date", "game_id", "team", "player_id"])
    table.to_csv(out_path, index=False, compression={"method": "gzip", "mtime": 0})
    return table


def load_appearances(path: Path | str = config.APPEARANCES_PATH) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"game_id": str}, parse_dates=["game_date"])


def _by_game(games: pd.DataFrame, column: str) -> pd.DataFrame:
    """Rows are the team's games in order, columns are players, blank where they didn't play."""
    return games.pivot(index=["game_date", "game_id"], columns="player_id", values=column).sort_index()


def _usual(table: pd.DataFrame) -> pd.DataFrame:
    """Each player's average over recent appearances, as it stood before each game."""
    return table.apply(
        lambda s: s.dropna().rolling(FORM_GAMES, min_periods=1).mean().reindex(s.index).ffill().shift(1))


def missing_by_team_game(appearances: pd.DataFrame) -> pd.DataFrame:
    """One row per team and game: usual points and minutes of everyone out, and the top scorer out."""
    rows = []
    for (_, team), games in appearances.groupby(["season", "team"]):
        listed = _by_game(games, "minutes")  # zero minutes marks a coach's decision
        played = listed.gt(0)
        in_rotation = played.astype(int).shift(1).rolling(ROTATION_GAMES, min_periods=1).sum().gt(0)
        out = in_rotation & listed.isna()
        points = _usual(_by_game(games, "pts").where(played)).where(out)
        minutes = _usual(listed.where(played)).where(out)
        rows.append(pd.DataFrame({
            "team": team, "out_pts": points.sum(axis=1), "out_minutes": minutes.sum(axis=1),
            "out_top_scorer": points.max(axis=1).fillna(0),
        }).reset_index())
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    table = build_appearances()
    print(f"wrote {len(table)} rows to {config.APPEARANCES_PATH}")


if __name__ == "__main__":
    main()
