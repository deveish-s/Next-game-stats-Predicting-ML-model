import numpy as np
import pandas as pd
import pytest

from nba_points.availability import missing_by_team_game
from nba_points.data import clean, load, read_players
from nba_points.features import AVAILABILITY, FORM, build_features
from nba_points.model import (
    MINUTES_FORECAST, TEST_SEASON, VALID_SEASONS, add_minutes_forecast, improvement_interval, validation_folds,
)
from nba_points.predict import UPCOMING, add_upcoming_game

FEATURES = FORM + AVAILABILITY
BOX_SCORE = ["minutes", "pts", "fga", "fta", "fg3a", "started"]


@pytest.fixture(scope="module")
def full_league():
    return load()


@pytest.fixture(scope="module")
def league(full_league):
    """Two seasons are enough to check the feature code, and much faster than nine."""
    return full_league[full_league["season"] >= 2024].reset_index(drop=True)


@pytest.fixture(scope="module")
def data(league):
    return build_features(league)


# --- data ------------------------------------------------------------------------

def test_league_file_is_complete(full_league):
    assert full_league.groupby("season")["team"].nunique().eq(30).all()
    assert not full_league.duplicated(["game_id", "player_id"]).any()
    assert (full_league.loc[full_league["unused"] == 1, "minutes"] == 0).all()
    assert (full_league.loc[full_league["unused"] == 0, "minutes"] > 0).all()
    assert full_league["season"].max() == TEST_SEASON


def test_clean_drops_other_competitions_and_injured_players():
    base = {"season": 2025, "season_type": 2, "team_abbreviation": "AAA", "opponent_team_abbreviation": "BBB",
            "athlete_position_abbreviation": "PG", "minutes": 20.0, "points": 9.0, "field_goals_attempted": 8.0,
            "free_throws_attempted": 2.0, "three_point_field_goals_attempted": 3.0, "home_away": "home",
            "starter": True, "did_not_play": False, "reason": None}
    sat = {"minutes": np.nan, "points": np.nan, "starter": False, "did_not_play": True}
    rows = []
    for g in range(12):
        game = {**base, "game_id": g, "game_date": f"2025-01-{g + 1:02d}"}
        rows += [{**game, "athlete_id": 1, "athlete_display_name": "Played"},
                 {**game, **sat, "athlete_id": 2, "athlete_display_name": "Benched", "reason": "COACH'S DECISION"},
                 {**game, **sat, "athlete_id": 3, "athlete_display_name": "Hurt", "reason": "LEFT KNEE SPRAIN"}]
    rows.append({**base, "game_id": 98, "game_date": "2025-05-01", "season_type": 3, "athlete_id": 1,
                 "athlete_display_name": "Playoffs"})
    rows.append({**base, "game_id": 99, "game_date": "2025-02-16", "team_abbreviation": "STARS", "athlete_id": 4,
                 "athlete_display_name": "All-Star"})
    out = clean(pd.DataFrame(rows))
    assert out.groupby("name")["unused"].agg(["size", "sum"]).to_dict("index") == {
        "Played": {"size": 12, "sum": 0}, "Benched": {"size": 12, "sum": 12}}
    assert set(out["position"]) == {"G"}


# --- features --------------------------------------------------------------------

def test_features_ignore_the_predicted_game_and_everything_later(league, data):
    """Scramble every box score from a date onwards: features up to that date must not move.

    Who played is kept, because that is the one thing assumed known before tip-off.
    """
    cutoff = pd.Timestamp("2025-02-01")
    scrambled = league.copy()
    future = (scrambled["game_date"] >= cutoff) & (scrambled["unused"] == 0)
    scrambled.loc[future, BOX_SCORE] = scrambled.loc[future, BOX_SCORE] * 7 + 100
    after = build_features(scrambled)

    known = data["game_date"] <= cutoff  # includes games played on the cutoff date itself
    assert (data["game_date"] == cutoff).any()
    pd.testing.assert_frame_equal(data.loc[known, FEATURES], after.loc[known, FEATURES])
    assert not data.loc[~known, FEATURES].equals(after.loc[~known, FEATURES])  # the scramble did something


def test_averages_match_a_hand_calculation(league, data):
    row = data[(data["name"] == "Nikola Jokic") & (data["season"] == 2025)].iloc[40]
    games = league[(league["name"] == "Nikola Jokic") & (league["unused"] == 0)].sort_values("game_date")
    earlier = games[games["game_date"] < row["game_date"]]
    assert row["pts_avg_10"] == pytest.approx(earlier["pts"].tail(10).mean())
    assert row["minutes_avg_5"] == pytest.approx(earlier["minutes"].tail(5).mean())
    season = earlier.loc[earlier["season"] == 2025, "pts"]
    assert row["season_game_no"] == len(season)
    expected = (season.sum() + 5 * earlier["pts"].tail(20).mean()) / (len(season) + 5)
    assert row["pts_avg_season"] == pytest.approx(expected)


def test_features_have_no_gaps(data):
    assert np.isfinite(data[FEATURES].to_numpy(dtype=float)).all()


def test_missing_players_are_sized_by_their_earlier_games():
    lines = pd.DataFrame(
        [(1, 1, 30, 20, 0), (1, 2, 10, 4, 0),
         (2, 1, 34, 30, 0), (2, 2, 12, 6, 0),
         (3, 2, 40, 50, 0),                    # player 1 is out
         (4, 1, 20, 10, 0), (4, 2, 0, 0, 1)],  # player 2 is healthy but unused
        columns=["game_id", "player_id", "minutes", "pts", "unused"])
    lines = lines.assign(season=2025, team="AAA", position=lines["player_id"].map({1: "G", 2: "C"}),
                         game_date=pd.Timestamp("2025-01-01") + pd.to_timedelta(lines["game_id"], unit="D"))
    missing = missing_by_team_game(lines).set_index("game_id")
    assert missing["out_pts"].tolist() == [0, 0, 25, 0]
    assert missing["out_minutes"].tolist() == [0, 0, 32, 0]
    assert missing["out_top_scorer"].tolist() == [0, 0, 25, 0]
    assert missing["out_minutes_G"].tolist() == [0, 0, 32, 0]
    assert missing["out_minutes_C"].tolist() == [0, 0, 0, 0]


def test_a_known_absence_shows_up(league):
    """Joel Embiid was ruled out shortly before Philadelphia's game in Denver on 27 January 2024."""
    missing = missing_by_team_game(league)
    row = missing[(missing["team"] == "PHI") & (missing["game_date"] == "2024-01-27")].iloc[0]
    assert row["out_top_scorer"] > 35


# --- training and evaluation -----------------------------------------------------

def test_validation_trains_on_earlier_seasons_only(full_league):
    folds = list(validation_folds(full_league))
    assert len(folds) == len(VALID_SEASONS) and max(VALID_SEASONS) < TEST_SEASON
    for train, valid in folds:
        assert train["game_date"].max() < valid["game_date"].min()
        assert valid["season"].max() < TEST_SEASON


def test_minutes_forecast_never_sees_the_minutes_it_predicts(data):
    train, later = data[data["season"] == 2024], data[data["season"] == 2025]
    train = pd.concat([train.assign(season=2023).iloc[::2], train.iloc[1::2]])  # two "seasons" to learn from
    _, forecast = add_minutes_forecast(train, later)
    _, blind = add_minutes_forecast(train, later.assign(minutes=0, pts=0))
    pd.testing.assert_frame_equal(forecast[MINUTES_FORECAST], blind[MINUTES_FORECAST])

    # Changing one season's minutes must not change that season's own forecasts.
    changed = train.assign(minutes=train["minutes"].where(train["season"] != 2023, 48))
    before, after = (add_minutes_forecast(t, later.head(5))[0] for t in (train, changed))
    own = (train["season"] == 2023).to_numpy()
    pd.testing.assert_series_equal(before["minutes_forecast"][own], after["minutes_forecast"][own])
    assert not before["minutes_forecast"][~own].equals(after["minutes_forecast"][~own])


def test_improvement_interval_brackets_a_known_gain():
    players = pd.Series(np.repeat(np.arange(30), 50))
    baseline = np.random.default_rng(1).uniform(4, 8, len(players))
    low, high = improvement_interval(players, baseline * 0.9, baseline)
    assert low == pytest.approx(10) and high == pytest.approx(10)


# --- predicting an upcoming game ---------------------------------------------------

def test_upcoming_game_uses_recent_history_and_who_is_out(league):
    recent = league[league["season"] == 2025]

    def features(out):
        rows = build_features(add_upcoming_game(recent, "jayson tatum", "LAL", True, "2025-04-16", out))
        return rows[(rows["game_id"] == UPCOMING) & (rows["name"] == "Jayson Tatum")].iloc[0]

    healthy = features([])
    tatum = recent[(recent["name"] == "Jayson Tatum") & (recent["unused"] == 0)].sort_values("game_date")
    assert healthy["pts_avg_5"] == pytest.approx(tatum["pts"].tail(5).mean())
    assert healthy["season"] == 2025 and healthy["is_home"] == 1
    assert features(["Jaylen Brown"])["team_out_pts"] > healthy["team_out_pts"] + 15


@pytest.mark.parametrize("name, opponent, date, out", [
    ("Nobody", "LAL", "2025-04-16", []), ("Jayson Tatum", "XXX", "2025-04-16", []),
    ("Jayson Tatum", "BOS", "2025-04-16", []), ("Jayson Tatum", "LAL", "2025-01-01", []),
    ("Jayson Tatum", "LAL", "2025-04-16", ["Nobody"]), ("Jayson Tatum", "LAL", "2025-04-16", ["Jayson Tatum"]),
])
def test_upcoming_game_rejects_bad_input(league, name, opponent, date, out):
    with pytest.raises(ValueError):
        add_upcoming_game(league, name, opponent, True, date, out)


def test_players_file_names_exist_in_the_test_season(league):
    named = read_players()
    assert len(named) == 10
    assert set(named) <= set(league.loc[league["season"] == TEST_SEASON, "name"])
