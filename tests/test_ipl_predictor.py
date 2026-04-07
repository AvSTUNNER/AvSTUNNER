"""
Unit tests for the IPL 2026 Linear Regression Predictor.
Run with:  python -m pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure repo root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ipl_2026_predictor.model import (
    IPLPredictor,
    IPL_TEAMS,
    VENUES,
    _compute_team_stats,
    _compute_venue_stats,
    _build_features,
    _ensure_data,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small_df() -> pd.DataFrame:
    """A small synthetic match DataFrame for fast tests."""
    np.random.seed(0)
    n = 200
    teams = np.array(IPL_TEAMS)
    t1 = np.random.choice(teams, n)
    t2 = np.array([np.random.choice([t for t in IPL_TEAMS if t != x]) for x in t1])

    batting_first = np.where(np.random.rand(n) > 0.5, t1, t2)
    batting_second = np.where(batting_first == t1, t2, t1)

    score1 = np.random.randint(120, 210, n)
    score2 = np.random.randint(110, 200, n)
    winner = np.where(score1 > score2, batting_first, batting_second)

    return pd.DataFrame(
        {
            "season": np.random.randint(2008, 2026, n),
            "team1": t1,
            "team2": t2,
            "venue": np.random.choice(VENUES, n),
            "toss_winner": np.where(np.random.rand(n) > 0.5, t1, t2),
            "toss_decision": np.random.choice(["bat", "field"], n),
            "batting_first_team": batting_first,
            "batting_second_team": batting_second,
            "team1_score": score1,
            "team2_score": score2,
            "winner": winner,
            "win_margin_runs": np.abs(score1 - score2),
        }
    )


@pytest.fixture(scope="module")
def trained_predictor(small_df) -> IPLPredictor:
    predictor = IPLPredictor(data=small_df)
    predictor.train()
    return predictor


# ---------------------------------------------------------------------------
# Data utility tests
# ---------------------------------------------------------------------------

class TestEnsureData:
    def test_returns_dataframe_when_df_provided(self, small_df):
        result = _ensure_data(small_df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(small_df)

    def test_required_columns_present(self, small_df):
        result = _ensure_data(small_df)
        required = {"team1", "team2", "batting_first_team", "batting_second_team",
                    "team1_score", "winner"}
        assert required.issubset(result.columns)


class TestComputeTeamStats:
    def test_all_teams_present(self, small_df):
        stats = _compute_team_stats(small_df)
        for team in IPL_TEAMS:
            assert team in stats, f"Missing stats for {team}"

    def test_win_rate_in_range(self, small_df):
        stats = _compute_team_stats(small_df)
        for team, s in stats.items():
            assert 0.0 <= s["win_rate"] <= 1.0, f"Win rate out of range for {team}"

    def test_avg_score_positive(self, small_df):
        stats = _compute_team_stats(small_df)
        for team, s in stats.items():
            assert s["avg_score"] > 0, f"avg_score non-positive for {team}"

    def test_avg_concede_rate_positive(self, small_df):
        stats = _compute_team_stats(small_df)
        for team, s in stats.items():
            assert s["avg_concede_rate"] > 0


class TestComputeVenueStats:
    def test_all_venues_present(self, small_df):
        stats = _compute_venue_stats(small_df)
        for venue in VENUES:
            assert venue in stats

    def test_avg_score_positive(self, small_df):
        stats = _compute_venue_stats(small_df)
        for venue, avg in stats.items():
            assert avg > 0


class TestBuildFeatures:
    def test_output_shape(self, small_df):
        team_stats = _compute_team_stats(small_df)
        venue_stats = _compute_venue_stats(small_df)
        X = _build_features(small_df, team_stats, venue_stats)
        assert X.shape == (len(small_df), 10)

    def test_no_nan(self, small_df):
        team_stats = _compute_team_stats(small_df)
        venue_stats = _compute_venue_stats(small_df)
        X = _build_features(small_df, team_stats, venue_stats)
        assert not X.isnull().any().any()

    def test_binary_columns(self, small_df):
        team_stats = _compute_team_stats(small_df)
        venue_stats = _compute_venue_stats(small_df)
        X = _build_features(small_df, team_stats, venue_stats)
        assert set(X["toss_advantage"].unique()).issubset({0, 1})
        assert set(X["home_advantage"].unique()).issubset({0, 1})


# ---------------------------------------------------------------------------
# Model training tests
# ---------------------------------------------------------------------------

class TestIPLPredictorTraining:
    def test_train_sets_trained_flag(self, trained_predictor):
        assert trained_predictor._trained is True

    def test_pipelines_created(self, trained_predictor):
        assert trained_predictor.score_pipeline is not None
        assert trained_predictor.outcome_pipeline is not None

    def test_team_stats_populated(self, trained_predictor):
        assert len(trained_predictor._team_stats) == len(IPL_TEAMS)

    def test_venue_stats_populated(self, trained_predictor):
        assert len(trained_predictor._venue_stats) == len(VENUES)

    def test_predict_raises_before_train(self, small_df):
        p = IPLPredictor(data=small_df)
        with pytest.raises(RuntimeError, match="train()"):
            p.predict_match("Mumbai Indians", "Chennai Super Kings",
                            "Wankhede Stadium, Mumbai")


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------

class TestIPLPredictorEvaluation:
    def test_evaluate_returns_dict(self, trained_predictor):
        metrics = trained_predictor.evaluate()
        assert isinstance(metrics, dict)

    def test_score_model_metrics_present(self, trained_predictor):
        metrics = trained_predictor.evaluate()
        keys = {"MAE (runs)", "RMSE (runs)", "R² (test)", "R² (5-fold CV)"}
        assert keys.issubset(metrics["score_model"].keys())

    def test_outcome_model_metrics_present(self, trained_predictor):
        metrics = trained_predictor.evaluate()
        keys = {"Accuracy (test)", "Accuracy (5-fold CV)"}
        assert keys.issubset(metrics["outcome_model"].keys())

    def test_accuracy_in_range(self, trained_predictor):
        metrics = trained_predictor.evaluate()
        acc = metrics["outcome_model"]["Accuracy (test)"]
        assert 0.0 <= acc <= 1.0

    def test_mae_positive(self, trained_predictor):
        metrics = trained_predictor.evaluate()
        assert metrics["score_model"]["MAE (runs)"] >= 0


# ---------------------------------------------------------------------------
# Prediction tests
# ---------------------------------------------------------------------------

class TestIPLPredictorPredictMatch:
    def test_prediction_keys(self, trained_predictor):
        result = trained_predictor.predict_match(
            "Mumbai Indians", "Chennai Super Kings",
            "Wankhede Stadium, Mumbai"
        )
        expected_keys = {
            "team1", "team2", "venue", "batting_first",
            "predicted_team1_score", "predicted_team2_score",
            "win_probability_team1", "win_probability_team2",
            "predicted_winner",
        }
        assert expected_keys.issubset(result.keys())

    def test_win_probabilities_sum_to_one(self, trained_predictor):
        result = trained_predictor.predict_match(
            "Kolkata Knight Riders", "Delhi Capitals",
            "Eden Gardens, Kolkata"
        )
        total = result["win_probability_team1"] + result["win_probability_team2"]
        assert abs(total - 1.0) < 1e-6

    def test_predicted_winner_is_one_of_two_teams(self, trained_predictor):
        t1, t2 = "Rajasthan Royals", "Punjab Kings"
        result = trained_predictor.predict_match(
            t1, t2, "Sawai Mansingh Stadium, Jaipur"
        )
        assert result["predicted_winner"] in {t1, t2}

    def test_scores_are_positive_integers(self, trained_predictor):
        result = trained_predictor.predict_match(
            "Gujarat Titans", "Lucknow Super Giants",
            "Narendra Modi Stadium, Ahmedabad"
        )
        assert result["predicted_team1_score"] > 0
        assert result["predicted_team2_score"] > 0
        assert isinstance(result["predicted_team1_score"], int)
        assert isinstance(result["predicted_team2_score"], int)

    def test_batting_first_is_valid_team(self, trained_predictor):
        result = trained_predictor.predict_match(
            "Sunrisers Hyderabad", "Royal Challengers Bengaluru",
            "Rajiv Gandhi International Stadium, Hyderabad",
            toss_winner="Sunrisers Hyderabad",
            toss_decision="bat",
        )
        assert result["batting_first"] == "Sunrisers Hyderabad"

    def test_field_decision_gives_correct_batting_first(self, trained_predictor):
        result = trained_predictor.predict_match(
            "Mumbai Indians", "Chennai Super Kings",
            "Wankhede Stadium, Mumbai",
            toss_winner="Mumbai Indians",
            toss_decision="field",
        )
        # If Mumbai wins toss and fields, Chennai bats first
        assert result["batting_first"] == "Chennai Super Kings"

    @pytest.mark.parametrize("team1,team2,venue", [
        ("Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium, Mumbai"),
        ("Kolkata Knight Riders", "Royal Challengers Bengaluru", "Eden Gardens, Kolkata"),
        ("Rajasthan Royals", "Delhi Capitals", "Sawai Mansingh Stadium, Jaipur"),
    ])
    def test_multiple_matchups(self, trained_predictor, team1, team2, venue):
        result = trained_predictor.predict_match(team1, team2, venue)
        assert result["predicted_winner"] in {team1, team2}
        p1 = result["win_probability_team1"]
        p2 = result["win_probability_team2"]
        assert abs(p1 + p2 - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Points table tests
# ---------------------------------------------------------------------------

class TestPointsTable:
    def test_returns_dataframe(self, trained_predictor):
        table = trained_predictor.compute_points_table()
        assert isinstance(table, pd.DataFrame)

    def test_all_teams_in_table(self, trained_predictor):
        table = trained_predictor.compute_points_table()
        assert set(table["Team"]) == set(IPL_TEAMS)

    def test_points_non_negative(self, trained_predictor):
        table = trained_predictor.compute_points_table()
        assert (table["Points"] >= 0).all()

    def test_played_equals_won_plus_lost(self, trained_predictor):
        table = trained_predictor.compute_points_table()
        for _, row in table.iterrows():
            assert row["Played"] == row["Won"] + row["Lost"]

    def test_table_sorted_by_points_desc(self, trained_predictor):
        table = trained_predictor.compute_points_table()
        pts = table["Points"].tolist()
        assert pts == sorted(pts, reverse=True)
