"""
IPL 2026 Prediction Script
===========================
Trains the linear regression model on historical IPL data and produces:
  1. Match-level predictions for ongoing / upcoming IPL 2026 fixtures
  2. A projected IPL 2026 points table
  3. Visualisation plots saved to plots/

Run (from repository root):
    python ipl_2026_predictor/predict.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure the package root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ipl_2026_predictor.model import IPLPredictor

_PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def plot_win_probabilities(predictions: pd.DataFrame, out_dir: Path) -> None:
    """Bar chart of win probabilities for upcoming matches."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(len(predictions), 15)
    preds = predictions.head(n).copy()
    preds["matchup"] = preds["team1"] + " vs\n" + preds["team2"]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(n)
    width = 0.35

    bars1 = ax.bar(x - width / 2, preds["win_probability_team1"], width,
                   label="Team 1", color="steelblue")
    bars2 = ax.bar(x + width / 2, preds["win_probability_team2"], width,
                   label="Team 2", color="darkorange")

    ax.set_xlabel("Match", fontsize=11)
    ax.set_ylabel("Win Probability", fontsize=11)
    ax.set_title("IPL 2026 — Predicted Win Probabilities (Upcoming Matches)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(preds["matchup"], rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
    ax.legend()

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    out_path = out_dir / "win_probabilities.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path}")


def plot_predicted_scores(predictions: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar chart of predicted first-innings scores."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(len(predictions), 15)
    preds = predictions.head(n).copy()
    preds["matchup"] = preds["team1"] + " vs\n" + preds["team2"]

    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(n)
    width = 0.35

    ax.bar(x - width / 2, preds["predicted_team1_score"], width,
           label="Team 1 Score", color="steelblue")
    ax.bar(x + width / 2, preds["predicted_team2_score"], width,
           label="Team 2 Score", color="darkorange")

    ax.set_xlabel("Match", fontsize=11)
    ax.set_ylabel("Predicted Runs", fontsize=11)
    ax.set_title("IPL 2026 — Predicted Match Scores (Upcoming Matches)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(preds["matchup"], rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 220)
    ax.legend()

    fig.tight_layout()
    out_path = out_dir / "predicted_scores.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path}")


def plot_points_table(table: pd.DataFrame, out_dir: Path) -> None:
    """Horizontal bar chart of projected points table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    colours = sns.color_palette("RdYlGn", len(table))[::-1]
    ax.barh(table["Team"][::-1], table["Points"][::-1], color=colours)
    ax.set_xlabel("Projected Points", fontsize=11)
    ax.set_title("IPL 2026 — Projected Points Table", fontsize=13)
    for i, (pts, team) in enumerate(zip(table["Points"][::-1], table["Team"][::-1])):
        ax.text(pts + 0.2, i, str(pts), va="center", fontsize=9)
    fig.tight_layout()
    out_path = out_dir / "points_table.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path}")


def main() -> None:
    print("=" * 55)
    print("  IPL 2026 Linear Regression Predictor")
    print("=" * 55)

    # ------------------------------------------------------------------
    # 1. Train
    # ------------------------------------------------------------------
    print("\n[1/4] Training model on historical IPL data …")
    predictor = IPLPredictor()
    predictor.train()

    # ------------------------------------------------------------------
    # 2. Evaluate
    # ------------------------------------------------------------------
    print("\n[2/4] Evaluating model performance …")
    predictor.evaluate()

    # ------------------------------------------------------------------
    # 3. Predict upcoming IPL 2026 matches
    # ------------------------------------------------------------------
    print("\n[3/4] Predicting upcoming IPL 2026 matches …")
    predictions = predictor.predict_2026_season()
    print(f"\n  Total upcoming matches predicted: {len(predictions)}")
    print("\n  Sample predictions (first 5):")
    display_cols = [
        "match_id", "team1", "team2",
        "predicted_team1_score", "predicted_team2_score",
        "win_probability_team1", "win_probability_team2",
        "predicted_winner",
    ]
    print(predictions[display_cols].head().to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Points table
    # ------------------------------------------------------------------
    print("\n[4/4] Generating projected IPL 2026 points table …")
    table = predictor.compute_points_table()
    print("\n  Projected IPL 2026 Points Table:")
    print(table.to_string())

    # ------------------------------------------------------------------
    # 5. Plots
    # ------------------------------------------------------------------
    print("\n📈 Generating visualisation plots …")
    plot_win_probabilities(predictions, _PLOTS_DIR)
    plot_predicted_scores(predictions, _PLOTS_DIR)
    plot_points_table(table, _PLOTS_DIR)

    # ------------------------------------------------------------------
    # 6. Quick single-match demo
    # ------------------------------------------------------------------
    print("\n🏏 Demo — Predict a single match:")
    result = predictor.predict_match(
        team1="Mumbai Indians",
        team2="Chennai Super Kings",
        venue="Wankhede Stadium, Mumbai",
        toss_winner="Mumbai Indians",
        toss_decision="field",
    )
    print(f"  Match        : {result['team1']} vs {result['team2']}")
    print(f"  Venue        : {result['venue']}")
    print(f"  Batting first: {result['batting_first']}")
    print(f"  Predicted scores : {result['team1']} {result['predicted_team1_score']} "
          f"vs {result['team2']} {result['predicted_team2_score']}")
    print(f"  Win probability  : {result['team1']} {result['win_probability_team1']:.1%} "
          f"| {result['team2']} {result['win_probability_team2']:.1%}")
    print(f"  🏆 Predicted winner : {result['predicted_winner']}")

    print("\n✅ Done. All results and plots are ready.")


if __name__ == "__main__":
    main()
