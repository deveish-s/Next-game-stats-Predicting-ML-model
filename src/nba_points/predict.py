"""Predict a player's points in one upcoming game.

Usage:
    nba-points-predict "Jayson Tatum" --opponent LAL --home --date 2024-04-16 --out "Jaylen Brown"

Everyone who played for either team in its last 15 logged games is assumed to play unless
named after --out. The data ends with the 2023-24 regular season, and the prediction
assumes the player himself plays.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from nba_points import config
from nba_points.availability import ROTATION_GAMES, load_appearances
from nba_points.features import SEASON_BASELINE, build_features, load_game_logs
from nba_points.model import load_choice

UPCOMING = "upcoming"  # game id of the game being predicted


def add_upcoming_game(logs: pd.DataFrame, appearances: pd.DataFrame, name: str, opponent: str, is_home: bool,
                      date: str, out: list[str] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append blank rows for the game, so its features come from the same code as training rows."""
    games = logs[logs["name"].str.lower() == name.lower()].sort_values("game_date")
    if games.empty:
        raise ValueError(f"no game logs for {name!r}; players: {', '.join(sorted(logs['name'].unique()))}")
    last = games.iloc[-1]
    if opponent not in set(appearances["team"]) or opponent == last["team"]:
        raise ValueError(f"unknown opponent {opponent!r}; use another team's code, such as LAL")
    game_date = pd.Timestamp(date)
    if game_date <= appearances["game_date"].max():
        raise ValueError(f"date must be after the last logged game ({appearances['game_date'].max().date()})")
    # A new season starts in the autumn, so games from September on belong to the season named for that year.
    start_year = game_date.year if game_date.month >= 9 else game_date.year - 1
    game = {"game_id": UPCOMING, "game_date": game_date, "season": f"{start_year}-{(start_year + 1) % 100:02d}"}

    lineups = []
    current = appearances[appearances["minutes"] > 0].sort_values("game_date")
    current = current.drop_duplicates("player_id", keep="last")  # a traded player counts for his new team only
    for team in (last["team"], opponent):
        team_games = appearances[appearances["team"] == team].sort_values("game_date")["game_id"].unique()
        lineups.append(current[(current["team"] == team) & current["game_id"].isin(team_games[-ROTATION_GAMES:])])
    expected = pd.concat(lineups)
    known = {p.lower() for p in appearances.loc[appearances["team"].isin([last["team"], opponent]), "player"]}
    out = {p.lower() for p in out}
    if unknown := out - known:
        raise ValueError(f"--out names not found on either team: {', '.join(sorted(unknown))}")
    if last["name"].lower() in out:
        raise ValueError(f"{last['name']} can't be both predicted and out")
    # Minutes only mark who plays; nothing from the game itself reaches its features.
    expected = expected[~expected["player"].str.lower().isin(out)].assign(**game, minutes=1.0, pts=0, coach_decision=0)

    box_score = dict.fromkeys(["minutes", "pts", "fga", "fta", "fg3a"], 0)
    row = {**last.to_dict(), **box_score, **game, "opponent": opponent, "is_home": int(is_home)}
    return (pd.concat([logs, pd.DataFrame([row])], ignore_index=True),
            pd.concat([appearances, expected], ignore_index=True))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("player")
    ap.add_argument("--opponent", required=True, type=str.upper, help="team code, e.g. LAL")
    ap.add_argument("--home", action="store_true", help="the player's team is at home")
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--out", nargs="+", default=[], metavar="NAME", help="players on either team who won't play")
    ap.add_argument("--db", type=Path, default=config.DB_PATH)
    args = ap.parse_args(argv)
    try:
        logs, appearances = add_upcoming_game(load_game_logs(db_path=args.db), load_appearances(), args.player,
                                              args.opponent, args.home, args.date, args.out)
    except ValueError as e:
        ap.error(str(e))

    data = build_features(logs, appearances)
    is_upcoming = data["game_id"] == UPCOMING
    game = data[is_upcoming]
    points = load_choice().fit(data[~is_upcoming]).predict(game)[0]
    print(f"{game['name'].iloc[0]} vs {args.opponent}: {points:.1f} points "
          f"(season average going in: {game[SEASON_BASELINE].iloc[0]:.1f}, "
          f"teammates out usually score {game['team_out_pts'].iloc[0]:.1f})")


if __name__ == "__main__":
    main()
