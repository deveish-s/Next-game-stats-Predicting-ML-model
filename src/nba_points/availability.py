"""Who was missing from each team in each game, and how much they usually contribute.

A player is "out" if they played for the team in its last ``ROTATION_GAMES`` games and are
not listed in this one. Their size is their own average in earlier games for that team.

Assumption: who is out is known before tip-off. Teams publish injury reports and inactive
lists before the game, but this uses who actually sat, so a player listed as questionable
counts as already decided. A healthy player the coach never used counts as available,
because nobody could know that beforehand.
"""
from __future__ import annotations

import pandas as pd

ROTATION_GAMES = 15  # someone out longer than this is already reflected in teammates' averages
FORM_GAMES = 20      # a player's usual contribution: their average over this many appearances


def missing_by_team_game(league: pd.DataFrame) -> pd.DataFrame:
    """One row per team and game: usual points and minutes of everyone out, the top scorer out,
    and usual minutes out by position group (G, F, C)."""
    played = league[league["unused"] == 0].sort_values(["game_date", "game_id"])
    usual = (
        played.groupby(["season", "team", "player_id"])[["pts", "minutes"]]
        .rolling(FORM_GAMES, min_periods=1).mean().reset_index(level=[0, 1, 2], drop=True)
    )
    played = played.assign(usual_pts=usual["pts"], usual_minutes=usual["minutes"])
    played_by_team = dict(tuple(played.groupby(["season", "team"])))
    position = league.drop_duplicates("player_id", keep="last").set_index("player_id")["position"]

    def by_game(games: pd.DataFrame, column: str) -> pd.DataFrame:
        """Rows are the team's games in order, columns are players, blank where there is no row."""
        return games.pivot(index=["game_date", "game_id"], columns="player_id", values=column).sort_index()

    rows = []
    for key, listed in league.groupby(["season", "team"]):
        is_listed = by_game(listed, "unused").notna()

        def before_each_game(column: str) -> pd.DataFrame:
            """The latest value from earlier games; shift(1) keeps the game itself out."""
            table = by_game(played_by_team[key], column)
            return table.reindex(index=is_listed.index, columns=is_listed.columns).ffill().shift(1)

        appeared = by_game(played_by_team[key], "minutes").notna()
        appeared = appeared.reindex(index=is_listed.index, columns=is_listed.columns, fill_value=False).astype(int)
        in_rotation = appeared.shift(1).rolling(ROTATION_GAMES, min_periods=1).sum().gt(0)
        out = in_rotation & ~is_listed
        points, minutes = before_each_game("usual_pts").where(out), before_each_game("usual_minutes").where(out)
        columns = {
            "out_pts": points.sum(axis=1), "out_minutes": minutes.sum(axis=1),
            "out_top_scorer": points.max(axis=1).fillna(0),
        }
        for group in "GFC":
            in_group = position[minutes.columns].to_numpy() == group
            columns[f"out_minutes_{group}"] = minutes.loc[:, in_group].sum(axis=1)
        rows.append(pd.DataFrame(columns).reset_index().assign(team=key[1]))
    return pd.concat(rows, ignore_index=True)
