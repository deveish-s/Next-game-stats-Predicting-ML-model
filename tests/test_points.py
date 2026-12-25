import numpy as np
import pandas as pd
import pytest

from nba_points.availability import load_appearances, missing_by_team_game
from nba_points.features import AVAILABILITY, FEATURES, build_features, load_game_logs, read_players
from nba_points.model import TEST_START, dev_folds, split
from nba_points.predict import add_upcoming_game

ALL_FEATURES = FEATURES + AVAILABILITY
BOX_SCORE = ["minutes", "pts", "fga", "fta", "fg3a"]


@pytest.fixture(scope="module")
def logs():
    return load_game_logs()


@pytest.fixture(scope="module")
def appearances():
    return load_appearances()


@pytest.fixture(scope="module")
def data(logs, appearances):
    return build_features(logs, appearances)


def test_features_ignore_the_predicted_game_and_everything_later(logs, appearances, data):
    """Scramble every box score from a date onwards: features up to that date must not move."""
    cutoff = pd.Timestamp("2024-02-01")
    scrambled = logs.copy()
    future = scrambled["game_date"] >= cutoff
    scrambled.loc[future, BOX_SCORE] = scrambled.loc[future, BOX_SCORE] * 7 + 100
    # Who played is kept (assumed known before tip-off); how much and how well they played is not.
    lines = appearances.copy()
    later = (lines["game_date"] >= cutoff) & (lines["minutes"] > 0)
    lines.loc[later, ["minutes", "pts"]] = lines.loc[later, ["minutes", "pts"]] * 7 + 100
    after = build_features(scrambled, lines)

    known = data["game_date"] <= cutoff  # includes games played on the cutoff date itself
    assert (data["game_date"] == cutoff).any()
    pd.testing.assert_frame_equal(data.loc[known, ALL_FEATURES], after.loc[known, ALL_FEATURES])
    assert not data.loc[~known, ALL_FEATURES].equals(after.loc[~known, ALL_FEATURES])  # the scramble did something


def test_rolling_and_season_averages_match_a_hand_calculation(logs, data):
    row = data[(data["name"] == "Nikola Jokic") & (data["season"] == "2023-24")].iloc[40]
    earlier = logs[(logs["name"] == "Nikola Jokic") & (logs["game_date"] < row["game_date"])].sort_values("game_date")
    assert row["pts_avg_10"] == pytest.approx(earlier["pts"].tail(10).mean())
    season = earlier.loc[earlier["season"] == "2023-24", "pts"]
    assert row["season_game_no"] == len(season)
    expected = (season.sum() + 5 * earlier["pts"].tail(20).mean()) / (len(season) + 5)
    assert row["pts_avg_season"] == pytest.approx(expected)


def test_every_training_date_is_before_every_scored_date(data):
    dev, test = split(data)
    assert dev["game_date"].max() < pd.Timestamp(TEST_START) <= test["game_date"].min()
    for train, valid in dev_folds(dev):
        assert len(valid) > 0
        assert train["game_date"].max() < valid["game_date"].min()


def test_player_list_drives_the_data(logs):
    assert set(logs["name"]) == set(read_players()) and len(read_players()) == 10
    assert set(load_game_logs(["Stephen Curry"])["name"]) == {"Stephen Curry"}
    with pytest.raises(ValueError, match="Nobody"):
        load_game_logs(["Nobody"])


def test_features_have_no_gaps(data):
    assert np.isfinite(data[ALL_FEATURES].to_numpy(dtype=float)).all()


def _season(lines):
    """Appearance rows from (game number, player, minutes, points, coach_decision)."""
    return pd.DataFrame([
        {"season": "2023-24", "team": "AAA", "game_id": str(g),
         "game_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=g), "player": p, "player_id": p, "minutes": m, "pts": pts, "coach_decision": cd}
        for g, p, m, pts, cd in lines
    ])


def test_missing_players_are_sized_by_their_earlier_games():
    missing = missing_by_team_game(_season([
        (1, 1, 30, 20, 0), (1, 2, 10, 4, 0),
        (2, 1, 34, 30, 0), (2, 2, 12, 6, 0),
        (3, 2, 40, 50, 0),                        # player 1 is out
        (4, 1, 20, 10, 0), (4, 2, 0, 0, 1),       # player 2 is healthy but unused
    ])).set_index("game_id")
    assert missing["out_pts"].tolist() == [0, 0, 25, 0]
    assert missing["out_minutes"].tolist() == [0, 0, 32, 0]
    assert missing["out_top_scorer"].tolist() == [0, 0, 25, 0]


def test_a_known_absence_shows_up(appearances):
    """Joel Embiid was ruled out shortly before Philadelphia's game in Denver on 27 January 2024."""
    missing = missing_by_team_game(appearances)
    row = missing[(missing["team"] == "PHI") & (missing["game_date"] == "2024-01-27")].iloc[0]
    assert row["out_top_scorer"] > 35


def test_upcoming_game_uses_recent_history(logs, appearances):
    def features(out):
        rows = build_features(*add_upcoming_game(logs, appearances, "jayson tatum", "LAL", True, "2024-04-16", out))
        return rows[rows["game_id"] == "upcoming"].iloc[0]

    row = features([])
    assert row["team_out_pts"] == row["opp_out_pts"] == 0  # everyone in the rotation plays by default
    tatum = logs[logs["name"] == "Jayson Tatum"].sort_values("game_date")
    assert row["pts_avg_5"] == pytest.approx(tatum["pts"].tail(5).mean())
    assert row["season"] == "2023-24" and row["is_home"] == 1

    assert features(["LeBron James"])["opp_out_pts"] > row["opp_out_pts"] + 20


@pytest.mark.parametrize("name, opponent, date, out", [
    ("Nobody", "LAL", "2024-04-16", []), ("Jayson Tatum", "XXX", "2024-04-16", []),
    ("Jayson Tatum", "BOS", "2024-04-16", []), ("Jayson Tatum", "LAL", "2024-01-01", []),
    ("Jayson Tatum", "LAL", "2024-04-16", ["Nobody"]), ("Jayson Tatum", "LAL", "2024-04-16", ["Jayson Tatum"]),
])
def test_upcoming_game_rejects_bad_input(logs, appearances, name, opponent, date, out):
    with pytest.raises(ValueError):
        add_upcoming_game(logs, appearances, name, opponent, True, date, out)
