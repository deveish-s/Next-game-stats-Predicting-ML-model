"""Predict a player's points in one upcoming game.

Usage:
    nba-points-predict "Jayson Tatum" --opponent LAL --home --date 2024-04-16

The answer is only as fresh as data/nba.sqlite, which ends with the 2023-24 regular season,
and it assumes the player plays.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nba_points import config
from nba_points.features import SEASON_BASELINE, build_features, load_game_logs
from nba_points.model import fit, load_choice, predict


def add_upcoming_game(logs: pd.DataFrame, name: str, opponent: str, is_home: bool, date: str) -> pd.DataFrame:
    """Append a blank row for the game, so its features come from the same code as training rows."""
    games = logs[logs["name"].str.lower() == name.lower()].sort_values("game_date")
    if games.empty:
        raise ValueError(f"no game logs for {name!r}; players: {', '.join(sorted(logs['name'].unique()))}")
    if opponent not in set(logs["opponent"]):
        raise ValueError(f"unknown opponent {opponent!r}; use a team code such as LAL")
    last = games.iloc[-1]
    game_date = pd.Timestamp(date)
    if game_date <= last["game_date"]:
        raise ValueError(f"date must be after the player's last logged game ({last['game_date'].date()})")
    # A new season starts in the autumn, so games from September on belong to the season named for that year.
    start_year = game_date.year if game_date.month >= 9 else game_date.year - 1
    box_score = ["minutes", "pts", "fga", "fta", "fg3a"]
    row = {**last.to_dict(), **dict.fromkeys(box_score, 0), "game_id": "upcoming", "opponent": opponent,
           "is_home": int(is_home), "game_date": game_date, "season": f"{start_year}-{(start_year + 1) % 100:02d}"}
    return pd.concat([logs, pd.DataFrame([row])], ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("player")
    ap.add_argument("--opponent", required=True, type=str.upper, help="team code, e.g. LAL")
    ap.add_argument("--home", action="store_true", help="the player's team is at home")
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--db", type=Path, default=config.DB_PATH)
    args = ap.parse_args(argv)
    try:
        logs = add_upcoming_game(load_game_logs(db_path=args.db), args.player, args.opponent, args.home, args.date)
    except ValueError as e:
        ap.error(str(e))

    data = build_features(logs)
    is_upcoming = data["game_id"] == "upcoming"
    game = data[is_upcoming]
    points = predict(fit(load_choice(), data[~is_upcoming]), game)[0]
    print(f"{game['name'].iloc[0]} vs {args.opponent}: {points:.1f} points "
          f"(season average going in: {game[SEASON_BASELINE].iloc[0]:.1f})")


if __name__ == "__main__":
    main()
