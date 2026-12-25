"""Predict a player's minutes and points in one upcoming game.

Usage:
    nba-points-predict "Jayson Tatum" --opponent LAL --home --date 2025-04-16 --out "Jaylen Brown"

Everyone who played for either team in its last 15 logged games is assumed to play unless
named after --out. The data ends with the 2024-25 regular season, and the prediction assumes
the player himself plays.
"""
from __future__ import annotations

import argparse

import pandas as pd

from nba_points.availability import ROTATION_GAMES
from nba_points.data import load
from nba_points.features import SEASON_BASELINE, build_features
from nba_points.model import add_minutes_forecast, load_choice

UPCOMING = -1  # game id of the game being predicted


def add_upcoming_game(league: pd.DataFrame, name: str, opponent: str, is_home: bool, date: str,
                      out: list[str] = ()) -> pd.DataFrame:
    """Append rows for the game, so its features come from the same code as training rows."""
    # Each player's latest appearance: a traded player counts for his new team only.
    latest = league[league["unused"] == 0].sort_values("game_date").drop_duplicates("player_id", keep="last")
    match = latest[latest["name"].str.lower() == name.lower()]
    if len(match) != 1:
        raise ValueError(f"no player called {name!r} in the data" if match.empty else f"{name!r} is ambiguous")
    player = match.iloc[0]
    if opponent not in set(latest["team"]) or opponent == player["team"]:
        raise ValueError(f"unknown opponent {opponent!r}; use another team's code: {', '.join(sorted(set(latest['team'])))}")
    game_date = pd.Timestamp(date)
    if game_date <= league["game_date"].max():
        raise ValueError(f"date must be after the last logged game ({league['game_date'].max().date()})")

    lineups = []
    for team, other, home in ((player["team"], opponent, is_home), (opponent, player["team"], not is_home)):
        team_games = league[league["team"] == team].sort_values("game_date")["game_id"].unique()
        lineup = latest[(latest["team"] == team) & latest["game_id"].isin(team_games[-ROTATION_GAMES:])]
        lineups.append(lineup.assign(opponent=other, is_home=int(home)))
    expected = pd.concat(lineups)
    if player["player_id"] not in set(expected["player_id"]):
        expected = pd.concat([expected, match.assign(opponent=opponent, is_home=int(is_home))])

    out = {p.lower() for p in out}
    if player["name"].lower() in out:
        raise ValueError(f"{player['name']} can't be both predicted and out")
    if unknown := out - set(expected["name"].str.lower()):
        raise ValueError(f"--out names not in either team's recent rotation: {', '.join(sorted(unknown))}")
    # A new season starts in the autumn, and seasons are named by the year they end in.
    season = game_date.year + (game_date.month >= 9)
    blank = dict.fromkeys(["minutes", "pts", "fga", "fta", "fg3a", "started"], 0)
    expected = expected[~expected["name"].str.lower().isin(out)].assign(
        **blank, game_id=UPCOMING, game_date=game_date, season=season)
    return pd.concat([league, expected], ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("player")
    ap.add_argument("--opponent", required=True, type=str.upper, help="team code, e.g. LAL")
    ap.add_argument("--home", action="store_true", help="the player's team is at home")
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--out", nargs="+", default=[], metavar="NAME", help="players on either team who won't play")
    args = ap.parse_args(argv)
    try:
        league = add_upcoming_game(load(), args.player, args.opponent, args.home, args.date, args.out)
    except ValueError as e:
        ap.error(str(e))

    data = build_features(league)
    upcoming = data["game_id"] == UPCOMING
    game = data[upcoming & (data["name"].str.lower() == args.player.lower())]
    if game.empty:
        ap.error(f"{args.player} has too few logged games to predict from")
    train, game = add_minutes_forecast(data[~upcoming], game)
    points = load_choice().fit(train).predict(game)[0]
    print(f"{game['name'].iloc[0]} vs {args.opponent}: {points:.1f} points in {game['minutes_forecast'].iloc[0]:.0f} "
          f"minutes (season average going in: {game[SEASON_BASELINE].iloc[0]:.1f})")


if __name__ == "__main__":
    main()
