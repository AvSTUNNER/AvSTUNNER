# IPL 2026 Tournament Outcome Predictor

A **Linear Regression** model that predicts the outcome of ongoing IPL 2026 matches,
first-innings scores, win probabilities, and the projected final points table.

---

## Project Structure

```
ipl_2026_predictor/
├── __init__.py
├── model.py          ← Core IPLPredictor class (LinearRegression + LogisticRegression)
├── predict.py        ← End-to-end prediction script with visualisations
├── plots/            ← Auto-generated PNG charts
│   ├── win_probabilities.png
│   ├── predicted_scores.png
│   └── points_table.png
└── data/
    ├── generate_data.py        ← Synthetic historical data generator
    ├── historical_matches.csv  ← Generated on first run
    └── ipl_2026_fixtures.csv   ← Generated on first run

tests/
└── test_ipl_predictor.py   ← 35 unit tests (pytest)

requirements.txt
README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the predictor

```bash
python ipl_2026_predictor/predict.py
```

This will:
- Generate synthetic historical IPL data (2008–2025) if not present
- Train two models:
  - **Score model** – `LinearRegression` predicting first-innings total
  - **Outcome model** – `LogisticRegression` predicting win / loss
- Print evaluation metrics (MAE, RMSE, R², accuracy)
- Predict all upcoming IPL 2026 matches
- Print a projected IPL 2026 Points Table
- Save three visualisation plots to `ipl_2026_predictor/plots/`

### 3. Run tests

```bash
python -m pytest tests/ -v
```

---

## Predict a single match (API)

```python
from ipl_2026_predictor.model import IPLPredictor

predictor = IPLPredictor()
predictor.train()

result = predictor.predict_match(
    team1="Mumbai Indians",
    team2="Chennai Super Kings",
    venue="Wankhede Stadium, Mumbai",
    toss_winner="Mumbai Indians",
    toss_decision="field",   # Mumbai fields → Chennai bats first
)

print(result)
# {
#   'team1': 'Mumbai Indians',
#   'team2': 'Chennai Super Kings',
#   'venue': 'Wankhede Stadium, Mumbai',
#   'batting_first': 'Chennai Super Kings',
#   'predicted_team1_score': 145,
#   'predicted_team2_score': 141,
#   'win_probability_team1': 0.635,
#   'win_probability_team2': 0.365,
#   'predicted_winner': 'Mumbai Indians'
# }
```

---

## Features Used

| Feature                       | Description                                   |
|-------------------------------|-----------------------------------------------|
| `batting_team_win_rate`       | Batting team's historical win rate            |
| `bowling_team_win_rate`       | Bowling team's historical win rate            |
| `batting_team_avg_score`      | Batting team's average first-innings score    |
| `bowling_team_avg_concede_rate` | Runs conceded by bowling team on average    |
| `venue_avg_score`             | Average first-innings score at the venue      |
| `toss_advantage`              | 1 if batting team won the toss                |
| `home_advantage`              | 1 if batting team is the home side            |
| `season_trend`                | Season relative to 2008 (captures growth)     |
| `win_rate_diff`               | Batting minus bowling team win rate           |
| `score_potential_index`       | `batting_avg_score / bowling_avg_concede_rate`|

---

## Models

| Model            | Algorithm            | Target                              |
|------------------|----------------------|-------------------------------------|
| `score_pipeline` | `LinearRegression`   | First-innings runs (regression)     |
| `outcome_pipeline` | `LogisticRegression` | Win (1) / Loss (0) for batting team |

Both pipelines include a `StandardScaler` for feature normalisation.

---

## Sample Output

```
📊 Model Evaluation Results
=============================================
Score Prediction (Linear Regression)
  MAE (runs)               : 10.44
  RMSE (runs)              : 13.09
  R² (test)                : 0.06
  R² (5-fold CV)           : 0.06

Win Prediction (Logistic Regression)
  Accuracy (test)          : 0.68
  Accuracy (5-fold CV)     : 0.63

🏏 Demo — Mumbai Indians vs Chennai Super Kings
  🏆 Predicted winner : Mumbai Indians  (63.5% win probability)
```

---

## Notes

- The dataset used is **synthetically generated** to demonstrate the ML pipeline.
  For production use, replace `ipl_2026_predictor/data/historical_matches.csv` with
  real IPL data (e.g., from [Kaggle – IPL Dataset](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020) or
  [Cricsheet](https://cricsheet.org/)).
- NRR in the points table is a placeholder (randomised); real NRR requires ball-by-ball data.
- Linear regression is intentionally kept simple as per the task specification.
  More sophisticated approaches (gradient boosting, neural networks) can be added
  on top of the same feature pipeline.
