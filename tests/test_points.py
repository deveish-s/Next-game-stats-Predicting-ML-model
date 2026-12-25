import numpy as np
import pandas as pd
import pytest

from nba_points.features import FEATURES, build_features, load_game_logs, read_players
from nba_points.model import TEST_START, dev_folds, split
from nba_points.predict import add_upcoming_game

BOX_SCORE = ["minutes", "pts", "fga", "fta", "fg3a"]


@pytest.fixture(scope="module")
def logs():
    return load_game_logs()


@pytest.fixture(scope="module")
def data(logs):
    return build_features(logs)


def test_features_ignore_the_predicted_game_and_everything_later(logs, data):
    """Scramble every box score from a date onwards: features up to that date must not move."""
    cutoff = pd.Timestamp("2024-02-01")
    scrambled = logs.copy()
    future = scrambled["game_date"] >= cutoff
    scrambled.loc[future, BOX_SCORE] = scrambled.loc[future, BOX_SCORE] * 7 + 100
    after = build_features(scrambled)

    known = data["game_date"] <= cutoff  # includes games played on the cutoff date itself
    assert (data["game_date"] == cutoff).any()
    pd.testing.assert_frame_equal(data.loc[known, FEATURES], after.loc[known, FEATURES])
    assert not data.loc[~known, FEATURES].equals(after.loc[~known, FEATURES])  # the scramble did something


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
    assert np.isfinite(data[FEATURES].to_numpy(dtype=float)).all()


def test_upcoming_game_uses_recent_history(logs):
    data = build_features(add_upcoming_game(logs, "jayson tatum", "LAL", True, "2024-04-16"))
    row = data[data["game_id"] == "upcoming"].iloc[0]
    tatum = logs[logs["name"] == "Jayson Tatum"].sort_values("game_date")
    assert row["pts_avg_5"] == pytest.approx(tatum["pts"].tail(5).mean())
    assert row["season"] == "2023-24" and row["is_home"] == 1


@pytest.mark.parametrize("name, opponent, date", [
    ("Nobody", "LAL", "2024-04-16"), ("Jayson Tatum", "XXX", "2024-04-16"), ("Jayson Tatum", "LAL", "2024-01-01"),
])
def test_upcoming_game_rejects_bad_input(logs, name, opponent, date):
    with pytest.raises(ValueError):
        add_upcoming_game(logs, name, opponent, True, date)
