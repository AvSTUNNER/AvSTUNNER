"""
Generate synthetic historical IPL data (2008–2025) for model training.
In a real-world scenario, replace this with actual data from sources like
Kaggle (cricsheet), ESPN Cricinfo, or the official IPL website.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Constants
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

# Historical win-rate seeds per team (relative strength, not exact)
TEAM_STRENGTH = {
    "Mumbai Indians": 0.60,
    "Chennai Super Kings": 0.58,
    "Royal Challengers Bengaluru": 0.47,
    "Kolkata Knight Riders": 0.52,
    "Delhi Capitals": 0.48,
    "Rajasthan Royals": 0.50,
    "Punjab Kings": 0.44,
    "Sunrisers Hyderabad": 0.50,
    "Lucknow Super Giants": 0.52,
    "Gujarat Titans": 0.55,
}


def _sample_score(batting_strength: float, bowling_strength: float) -> int:
    """
    Sample a realistic T20 total.
    batting_strength and bowling_strength are in [0, 1].
    """
    base = 140
    batting_adj = (batting_strength - 0.5) * 50  # ±25 runs
    bowling_adj = (0.5 - bowling_strength) * 30  # ±15 runs opponent effect
    noise = np.random.normal(0, 12)
    return max(90, min(250, int(base + batting_adj + bowling_adj + noise)))


def generate_match_dataset(n_matches: int = 1500) -> pd.DataFrame:
    """Generate a synthetic dataset of historical IPL matches."""
    records = []
    for _ in range(n_matches):
        # Pick two distinct teams
        team1, team2 = np.random.choice(IPL_TEAMS, size=2, replace=False)
        venue = np.random.choice(VENUES)

        # Toss
        toss_winner = np.random.choice([team1, team2])
        toss_decision = np.random.choice(["bat", "field"], p=[0.35, 0.65])

        # Determine batting order
        if toss_decision == "bat":
            batting_first = toss_winner
            batting_second = team2 if toss_winner == team1 else team1
        else:
            batting_second = toss_winner
            batting_first = team2 if toss_winner == team1 else team1

        # Compute scores
        s1 = TEAM_STRENGTH[batting_first]
        s2 = TEAM_STRENGTH[batting_second]
        score1 = _sample_score(s1, s2)
        score2 = _sample_score(s2, s1)

        # Slight home advantage (~5 % boost)
        home_team = team1  # simplification: team1 is treated as home
        if batting_first == home_team:
            score1 = int(score1 * np.random.uniform(1.0, 1.07))
        else:
            score2 = int(score2 * np.random.uniform(1.0, 1.07))

        winner = batting_first if score1 > score2 else batting_second
        win_margin_runs = abs(score1 - score2)

        # Wickets lost (correlated with score)
        wickets1 = max(1, min(10, int(np.random.normal(7, 2))))
        wickets2 = max(1, min(10, int(np.random.normal(7, 2))))

        # Extras
        extras1 = max(0, int(np.random.normal(8, 4)))
        extras2 = max(0, int(np.random.normal(8, 4)))

        # Season (2008–2025)
        season = np.random.randint(2008, 2026)

        records.append(
            {
                "season": season,
                "team1": team1,
                "team2": team2,
                "venue": venue,
                "toss_winner": toss_winner,
                "toss_decision": toss_decision,
                "batting_first_team": batting_first,
                "batting_second_team": batting_second,
                "team1_score": score1,
                "team2_score": score2,
                "team1_wickets": wickets1,
                "team2_wickets": wickets2,
                "team1_extras": extras1,
                "team2_extras": extras2,
                "winner": winner,
                "win_margin_runs": win_margin_runs,
            }
        )

    return pd.DataFrame(records)


def generate_ipl_2026_fixtures(n_fixtures: int = 60) -> pd.DataFrame:
    """
    Generate IPL 2026 fixture list with partial/ongoing results.
    Some matches have results (completed); others are upcoming.
    """
    records = []
    for i in range(n_fixtures):
        team1, team2 = np.random.choice(IPL_TEAMS, size=2, replace=False)
        venue = np.random.choice(VENUES)
        toss_winner = np.random.choice([team1, team2])
        toss_decision = np.random.choice(["bat", "field"], p=[0.35, 0.65])

        if toss_decision == "bat":
            batting_first = toss_winner
            batting_second = team2 if toss_winner == team1 else team1
        else:
            batting_second = toss_winner
            batting_first = team2 if toss_winner == team1 else team1

        # First 30 matches are completed; remaining are upcoming
        completed = i < 30

        if completed:
            s1 = TEAM_STRENGTH[batting_first]
            s2 = TEAM_STRENGTH[batting_second]
            score1 = _sample_score(s1, s2)
            score2 = _sample_score(s2, s1)
            winner = batting_first if score1 > score2 else batting_second
            win_margin = abs(score1 - score2)
            wickets1 = max(1, min(10, int(np.random.normal(7, 2))))
            wickets2 = max(1, min(10, int(np.random.normal(7, 2))))
            extras1 = max(0, int(np.random.normal(8, 4)))
            extras2 = max(0, int(np.random.normal(8, 4)))
        else:
            score1 = score2 = winner = win_margin = None
            wickets1 = wickets2 = extras1 = extras2 = None

        records.append(
            {
                "match_id": i + 1,
                "season": 2026,
                "team1": team1,
                "team2": team2,
                "venue": venue,
                "toss_winner": toss_winner,
                "toss_decision": toss_decision,
                "batting_first_team": batting_first,
                "batting_second_team": batting_second,
                "team1_score": score1,
                "team2_score": score2,
                "team1_wickets": wickets1,
                "team2_wickets": wickets2,
                "team1_extras": extras1,
                "team2_extras": extras2,
                "winner": winner,
                "win_margin_runs": win_margin,
                "status": "completed" if completed else "upcoming",
            }
        )

    return pd.DataFrame(records)


if __name__ == "__main__":
    hist = generate_match_dataset(1500)
    hist.to_csv("historical_matches.csv", index=False)
    print(f"Historical dataset: {len(hist)} rows → historical_matches.csv")

    fixtures = generate_ipl_2026_fixtures(60)
    fixtures.to_csv("ipl_2026_fixtures.csv", index=False)
    print(f"IPL 2026 fixtures : {len(fixtures)} rows → ipl_2026_fixtures.csv")
