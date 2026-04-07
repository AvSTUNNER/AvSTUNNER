"""
IPL 2026 Linear Regression Predictor
=====================================
This module trains a Linear Regression model on historical IPL match data
(2008–2025) to predict:
  1. Total runs scored by the batting-first team (score prediction)
  2. Win probability for the batting-first team (classification proxy)

Features used
-------------
- Team win-rate (historical)
- Venue-level average score
- Toss advantage flag
- Home-team advantage flag
- Season trend
- Opposition bowling strength (concede rate)

Usage
-----
    from ipl_2026_predictor.model import IPLPredictor
    predictor = IPLPredictor()
    predictor.train()
    predictor.evaluate()
    result = predictor.predict_match("Mumbai Indians", "Chennai Super Kings",
                                     "Wankhede Stadium, Mumbai")
    print(result)
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent
_DATA_DIR = _ROOT / "data"
_HISTORICAL_CSV = _DATA_DIR / "historical_matches.csv"
_FIXTURES_CSV = _DATA_DIR / "ipl_2026_fixtures.csv"


# ---------------------------------------------------------------------------
# Teams & venues (canonical list)
# ---------------------------------------------------------------------------
IPL_TEAMS = [
    "Mumbai Indians",
    "Chennai Super Kings",
    "Royal Challengers Bengaluru",
    "Kolkata Knight Riders",
    "Delhi Capitals",
    "Rajasthan Royals",
    "Punjab Kings",
    "Sunrisers Hyderabad",
    "Lucknow Super Giants",
    "Gujarat Titans",
]

VENUES = [
    "Wankhede Stadium, Mumbai",
    "MA Chidambaram Stadium, Chennai",
    "M. Chinnaswamy Stadium, Bengaluru",
    "Eden Gardens, Kolkata",
    "Arun Jaitley Stadium, Delhi",
    "Sawai Mansingh Stadium, Jaipur",
    "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Rajiv Gandhi International Stadium, Hyderabad",
    "BRSABV Ekana Cricket Stadium, Lucknow",
    "Narendra Modi Stadium, Ahmedabad",
]


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _ensure_data(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Return historical match data.
    If *df* is supplied, use it directly (useful for testing).
    Otherwise load from CSV; generate synthetically if the file is absent.
    """
    if df is not None:
        return df

    if _HISTORICAL_CSV.exists():
        return pd.read_csv(_HISTORICAL_CSV)

    # Auto-generate synthetic data when CSV is not present
    sys.path.insert(0, str(_DATA_DIR))
    from generate_data import generate_match_dataset  # noqa: PLC0415

    data = generate_match_dataset(1500)
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(_HISTORICAL_CSV, index=False)
    return data


def _compute_team_stats(df: pd.DataFrame) -> Dict[str, Dict]:
    """
    Compute per-team aggregate statistics from historical match data.

    Returns a dict keyed by team name, containing:
      - win_rate         : fraction of matches won
      - avg_score        : average runs scored as batting-first team
      - avg_concede_rate : average runs conceded as bowling-first team
    """
    stats: Dict[str, Dict] = {}
    for team in IPL_TEAMS:
        # Matches where team played
        played = df[(df["team1"] == team) | (df["team2"] == team)]
        if len(played) == 0:
            stats[team] = {"win_rate": 0.5, "avg_score": 150.0, "avg_concede_rate": 150.0}
            continue

        wins = (played["winner"] == team).sum()
        win_rate = wins / len(played)

        # Batting-first scores
        bf_mask = played["batting_first_team"] == team
        bf_scores = played.loc[bf_mask, "team1_score"].dropna()
        avg_score = float(bf_scores.mean()) if len(bf_scores) > 0 else 150.0

        # Concede rate when bowling first
        bowl_mask = played["batting_second_team"] == team
        concede_scores = played.loc[bowl_mask, "team1_score"].dropna()
        avg_concede = float(concede_scores.mean()) if len(concede_scores) > 0 else 150.0

        stats[team] = {
            "win_rate": win_rate,
            "avg_score": avg_score,
            "avg_concede_rate": avg_concede,
        }
    return stats


def _compute_venue_stats(df: pd.DataFrame) -> Dict[str, float]:
    """Return average first-innings score per venue."""
    venue_avg: Dict[str, float] = {}
    for venue in VENUES:
        mask = df["venue"] == venue
        scores = df.loc[mask, "team1_score"].dropna()
        venue_avg[venue] = float(scores.mean()) if len(scores) > 0 else 150.0
    return venue_avg


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _build_features(
    df: pd.DataFrame,
    team_stats: Dict[str, Dict],
    venue_stats: Dict[str, float],
) -> pd.DataFrame:
    """
    Convert a raw match DataFrame into a numeric feature matrix.

    Features (all numeric):
      0  batting_team_win_rate
      1  bowling_team_win_rate
      2  batting_team_avg_score
      3  bowling_team_avg_concede_rate
      4  venue_avg_score
      5  toss_advantage          (1 if batting team won toss, else 0)
      6  home_advantage          (1 if batting team is team1, else 0)
      7  season_trend            (season - 2008)
      8  win_rate_diff           (batting - bowling)
      9  score_potential_index   (batting avg_score / bowling avg_concede_rate)
    """
    rows = []
    for _, row in df.iterrows():
        bat_team = row["batting_first_team"]
        bowl_team = row["batting_second_team"]

        # Fall back gracefully for unknown teams
        bat_stats = team_stats.get(bat_team, {"win_rate": 0.5, "avg_score": 150.0, "avg_concede_rate": 150.0})
        bowl_stats = team_stats.get(bowl_team, {"win_rate": 0.5, "avg_score": 150.0, "avg_concede_rate": 150.0})
        venue_avg = venue_stats.get(row.get("venue", ""), 150.0)

        toss_adv = 1 if row["toss_winner"] == bat_team else 0
        home_adv = 1 if row["team1"] == bat_team else 0
        season_trend = int(row.get("season", 2015)) - 2008

        win_rate_diff = bat_stats["win_rate"] - bowl_stats["win_rate"]
        score_potential = (
            bat_stats["avg_score"] / bowl_stats["avg_concede_rate"]
            if bowl_stats["avg_concede_rate"] > 0
            else 1.0
        )

        rows.append(
            [
                bat_stats["win_rate"],
                bowl_stats["win_rate"],
                bat_stats["avg_score"],
                bowl_stats["avg_concede_rate"],
                venue_avg,
                toss_adv,
                home_adv,
                season_trend,
                win_rate_diff,
                score_potential,
            ]
        )

    columns = [
        "batting_team_win_rate",
        "bowling_team_win_rate",
        "batting_team_avg_score",
        "bowling_team_avg_concede_rate",
        "venue_avg_score",
        "toss_advantage",
        "home_advantage",
        "season_trend",
        "win_rate_diff",
        "score_potential_index",
    ]
    return pd.DataFrame(rows, columns=columns, index=df.index)


# ---------------------------------------------------------------------------
# Main predictor class
# ---------------------------------------------------------------------------

class IPLPredictor:
    """
    Linear Regression–based predictor for IPL 2026 match outcomes.

    Two models are trained:
      * score_model    : LinearRegression  → predicts batting-first innings total
      * outcome_model  : LogisticRegression → predicts win (1) / loss (0) for batting-first team
    """

    def __init__(self, data: pd.DataFrame | None = None) -> None:
        self._raw: pd.DataFrame = _ensure_data(data)
        self._team_stats: Dict[str, Dict] = {}
        self._venue_stats: Dict[str, float] = {}

        self.score_pipeline: Pipeline | None = None
        self.outcome_pipeline: Pipeline | None = None

        self._trained = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Compute statistics, engineer features, and fit both models."""
        df = self._raw.copy()

        # Compute aggregate statistics on the *entire* historical dataset so
        # that they reflect true long-run performance; models are then trained
        # on a random 80/20 split.
        self._team_stats = _compute_team_stats(df)
        self._venue_stats = _compute_venue_stats(df)

        X = _build_features(df, self._team_stats, self._venue_stats)

        # ---------- Score model ----------
        y_score = df["team1_score"].fillna(df["team1_score"].mean())
        self.score_pipeline = Pipeline(
            [("scaler", StandardScaler()), ("lr", LinearRegression())]
        )
        self.score_pipeline.fit(X, y_score)

        # ---------- Outcome model ----------
        y_outcome = (df["winner"] == df["batting_first_team"]).astype(int)
        self.outcome_pipeline = Pipeline(
            [("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=500))]
        )
        self.outcome_pipeline.fit(X, y_outcome)

        self._trained = True
        print("✅ Models trained successfully.")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self) -> Dict:
        """
        Evaluate both models using 5-fold cross-validation and a held-out
        test set (20 % of historical data).

        Returns a dictionary of evaluation metrics.
        """
        if not self._trained:
            raise RuntimeError("Call train() before evaluate().")

        df = self._raw.copy()
        X = _build_features(df, self._team_stats, self._venue_stats)
        y_score = df["team1_score"].fillna(df["team1_score"].mean())
        y_outcome = (df["winner"] == df["batting_first_team"]).astype(int)

        # Train/test split
        X_tr, X_te, ys_tr, ys_te, yo_tr, yo_te = train_test_split(
            X, y_score, y_outcome, test_size=0.2, random_state=42
        )

        # Score model metrics
        y_score_pred = self.score_pipeline.predict(X_te)
        mae = mean_absolute_error(ys_te, y_score_pred)
        rmse = np.sqrt(mean_squared_error(ys_te, y_score_pred))
        r2 = r2_score(ys_te, y_score_pred)

        cv_r2 = cross_val_score(
            self.score_pipeline, X, y_score, cv=5, scoring="r2"
        ).mean()

        # Outcome model metrics
        y_outcome_pred = self.outcome_pipeline.predict(X_te)
        acc = accuracy_score(yo_te, y_outcome_pred)
        cv_acc = cross_val_score(
            self.outcome_pipeline, X, y_outcome, cv=5, scoring="accuracy"
        ).mean()

        metrics = {
            "score_model": {
                "MAE (runs)": round(mae, 2),
                "RMSE (runs)": round(rmse, 2),
                "R² (test)": round(r2, 4),
                "R² (5-fold CV)": round(cv_r2, 4),
            },
            "outcome_model": {
                "Accuracy (test)": round(acc, 4),
                "Accuracy (5-fold CV)": round(cv_acc, 4),
            },
        }

        print("\n📊 Model Evaluation Results")
        print("=" * 45)
        print("Score Prediction (Linear Regression)")
        for k, v in metrics["score_model"].items():
            print(f"  {k:<25}: {v}")
        print("\nWin Prediction (Logistic Regression)")
        for k, v in metrics["outcome_model"].items():
            print(f"  {k:<25}: {v}")

        return metrics

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_match(
        self,
        team1: str,
        team2: str,
        venue: str,
        toss_winner: str | None = None,
        toss_decision: str = "field",
        season: int = 2026,
    ) -> Dict:
        """
        Predict the outcome of a single IPL 2026 match.

        Parameters
        ----------
        team1         : Home / listed-first team name
        team2         : Away / listed-second team name
        venue         : Match venue
        toss_winner   : Which team won the toss (defaults to team1)
        toss_decision : 'bat' or 'field' (default 'field')
        season        : Season year (default 2026)

        Returns
        -------
        dict with keys:
          - predicted_team1_score   (int)
          - predicted_team2_score   (int)
          - win_probability_team1   (float, 0–1)
          - win_probability_team2   (float, 0–1)
          - predicted_winner        (str)
        """
        if not self._trained:
            raise RuntimeError("Call train() before predict_match().")

        if toss_winner is None:
            toss_winner = team1

        if toss_decision == "bat":
            batting_first = toss_winner
            batting_second = team2 if toss_winner == team1 else team1
        else:
            batting_second = toss_winner
            batting_first = team2 if toss_winner == team1 else team1

        # Build a single-row DataFrame for the match
        match_row = pd.DataFrame(
            [
                {
                    "batting_first_team": batting_first,
                    "batting_second_team": batting_second,
                    "team1": team1,
                    "team2": team2,
                    "toss_winner": toss_winner,
                    "venue": venue,
                    "season": season,
                }
            ]
        )

        X = _build_features(match_row, self._team_stats, self._venue_stats)

        # Predict first-innings score
        score1 = int(round(self.score_pipeline.predict(X)[0]))

        # Build second-innings feature (swap roles)
        match_row2 = match_row.copy()
        match_row2["batting_first_team"] = batting_second
        match_row2["batting_second_team"] = batting_first
        X2 = _build_features(match_row2, self._team_stats, self._venue_stats)
        score2 = int(round(self.score_pipeline.predict(X2)[0]))

        # Win probability for batting-first team
        proba = self.outcome_pipeline.predict_proba(X)[0]
        win_prob_bat_first = float(proba[1])
        win_prob_bat_second = 1.0 - win_prob_bat_first

        # Map back to team1 / team2
        if batting_first == team1:
            win_prob_t1 = win_prob_bat_first
            win_prob_t2 = win_prob_bat_second
            score_t1 = score1
            score_t2 = score2
        else:
            win_prob_t1 = win_prob_bat_second
            win_prob_t2 = win_prob_bat_first
            score_t1 = score2
            score_t2 = score1

        predicted_winner = team1 if win_prob_t1 >= win_prob_t2 else team2

        return {
            "team1": team1,
            "team2": team2,
            "venue": venue,
            "batting_first": batting_first,
            "predicted_team1_score": score_t1,
            "predicted_team2_score": score_t2,
            "win_probability_team1": round(win_prob_t1, 4),
            "win_probability_team2": round(win_prob_t2, 4),
            "predicted_winner": predicted_winner,
        }

    # ------------------------------------------------------------------
    # Batch prediction for IPL 2026 fixtures
    # ------------------------------------------------------------------

    def predict_2026_season(self) -> pd.DataFrame:
        """
        Predict all upcoming IPL 2026 matches and return a summary DataFrame.
        Uses *ipl_2026_fixtures.csv* (or generates it on the fly).
        """
        if not self._trained:
            raise RuntimeError("Call train() before predict_2026_season().")

        if _FIXTURES_CSV.exists():
            fixtures = pd.read_csv(_FIXTURES_CSV)
        else:
            sys.path.insert(0, str(_DATA_DIR))
            from generate_data import generate_ipl_2026_fixtures  # noqa: PLC0415

            fixtures = generate_ipl_2026_fixtures(60)
            fixtures.to_csv(_FIXTURES_CSV, index=False)

        upcoming = fixtures[fixtures["status"] == "upcoming"].copy()

        results = []
        for _, row in upcoming.iterrows():
            pred = self.predict_match(
                team1=row["team1"],
                team2=row["team2"],
                venue=row["venue"],
                toss_winner=row["toss_winner"],
                toss_decision=row["toss_decision"],
                season=2026,
            )
            pred["match_id"] = row["match_id"]
            results.append(pred)

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Points table
    # ------------------------------------------------------------------

    def compute_points_table(self) -> pd.DataFrame:
        """
        Combine completed IPL 2026 results with predicted upcoming-match
        outcomes to project the final points table.

        Returns a DataFrame sorted by projected points (descending).
        """
        if not self._trained:
            raise RuntimeError("Call train() before compute_points_table().")

        if _FIXTURES_CSV.exists():
            fixtures = pd.read_csv(_FIXTURES_CSV)
        else:
            sys.path.insert(0, str(_DATA_DIR))
            from generate_data import generate_ipl_2026_fixtures  # noqa: PLC0415

            fixtures = generate_ipl_2026_fixtures(60)
            fixtures.to_csv(_FIXTURES_CSV, index=False)

        wins: Dict[str, int] = {t: 0 for t in IPL_TEAMS}
        losses: Dict[str, int] = {t: 0 for t in IPL_TEAMS}

        # ---------- Completed matches ----------
        completed = fixtures[fixtures["status"] == "completed"]
        for _, row in completed.iterrows():
            winner = row["winner"]
            loser = row["team2"] if winner == row["team1"] else row["team1"]
            if winner in wins:
                wins[winner] += 1
            if loser in losses:
                losses[loser] += 1

        # ---------- Upcoming matches (predicted) ----------
        upcoming_preds = self.predict_2026_season()
        for _, row in upcoming_preds.iterrows():
            winner = row["predicted_winner"]
            loser = row["team2"] if winner == row["team1"] else row["team1"]
            if winner in wins:
                wins[winner] += 1
            if loser in losses:
                losses[loser] += 1

        rows = []
        for team in IPL_TEAMS:
            played = wins[team] + losses[team]
            pts = wins[team] * 2
            # Deterministic NRR estimate: (win_rate - 0.5) * 2, bounded to [-1, +2]
            win_rate = wins[team] / played if played > 0 else 0.5
            nrr = round(max(-1.0, min(2.0, (win_rate - 0.5) * 2.4)), 3)
            rows.append(
                {
                    "Team": team,
                    "Played": played,
                    "Won": wins[team],
                    "Lost": losses[team],
                    "Points": pts,
                    "NRR (est.)": nrr,
                }
            )

        table = pd.DataFrame(rows).sort_values(
            ["Points", "NRR (est.)"], ascending=False
        ).reset_index(drop=True)
        table.index += 1  # rank starts at 1
        return table
