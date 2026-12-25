"""League-wide box scores: one row per player listed in a regular-season game.

Source: ESPN box scores published by the SportsDataverse project as one CSV per season.
Seasons are named by the year they end in, so 2025 is 2024-25.

Usage:
    python -m nba_points.data    # download the seasons again and rebuild data/league.csv.gz
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from nba_points import config

URL = ("https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
       "espn_nba_player_boxscores/player_box_{season}.csv")
SEASONS = range(2017, 2026)
REGULAR_SEASON = 2
NBA_TEAMS = 30
# The NBA Cup final is played in the regular season but doesn't count towards its statistics.
CUP_FINALS = ("2023-12-09", "2024-12-17")

COLUMNS = {
    "season": "season", "game_date": "game_date", "game_id": "game_id", "team_abbreviation": "team",
    "opponent_team_abbreviation": "opponent", "athlete_id": "player_id", "athlete_display_name": "name",
    "athlete_position_abbreviation": "position", "minutes": "minutes", "points": "pts",
    "field_goals_attempted": "fga", "free_throws_attempted": "fta", "three_point_field_goals_attempted": "fg3a",
}
FLAGS = ["season_type", "home_away", "starter", "did_not_play", "reason"]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Regular-season games between NBA teams, with players who were ruled out removed.

    What remains is everyone who played, plus healthy players the coach left on the bench
    (``unused``), who have zero minutes.
    """
    raw = raw[raw["season_type"].eq(REGULAR_SEASON) & ~raw["game_date"].isin(CUP_FINALS)]
    # All-Star and exhibition sides play a handful of games; real teams play dozens.
    games_per_team = raw.groupby(["season", "team_abbreviation"])["game_id"].transform("nunique")
    raw = raw[games_per_team > 10]
    played = raw["minutes"].gt(0)
    coach = raw["reason"].fillna("").str.upper().str.contains("COACH'S DECISION") | ~raw["did_not_play"].astype(bool)
    keep = played | coach
    out = raw.loc[keep, list(COLUMNS)].rename(columns=COLUMNS)
    out["position"] = out["position"].str[-1]  # PG, SG and G all become G
    out["is_home"] = raw["home_away"].eq("home").astype(int)
    out["started"] = raw["starter"].astype(int)
    out["unused"] = (~played).astype(int)
    stats = ["minutes", "pts", "fga", "fta", "fg3a"]
    out[stats] = out[stats].fillna(0).astype(int)
    return out.sort_values(["game_date", "game_id", "team", "player_id"]).reset_index(drop=True)


def build(path: Path = config.LEAGUE_PATH) -> pd.DataFrame:
    def fetch(season: int) -> pd.DataFrame:
        return pd.read_csv(URL.format(season=season), usecols=[*COLUMNS, *FLAGS], low_memory=False)

    with ThreadPoolExecutor(4) as pool:
        league = clean(pd.concat(pool.map(fetch, SEASONS), ignore_index=True))
    league.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    return league


def load(path: Path | str = config.LEAGUE_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["game_date"])


def read_players(path: Path | str = config.PLAYERS_PATH) -> list[str]:
    lines = (line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def main() -> None:
    league = build()
    print(f"wrote {len(league)} rows, {league['game_id'].nunique()} games, to {config.LEAGUE_PATH}")


if __name__ == "__main__":
    main()
