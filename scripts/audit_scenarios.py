"""Script to audit the 4 first-innings scenarios and examine batting vs bowling pressure."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from src.superr_selector.pressure_engine import PressureEngine

scenarios = [
    {
        "name": "Scenario 1: Above par, few wickets lost (100/1 in 10 ov)",
        "overid": 10,
        "legal_balls_bowled_before": 60,
        "legal_balls_remaining_before": 60,
        "total_innings_score_before": 100,
        "wickets_before": 1,
        "current_run_rate_before": 10.0,
        "recent_runs_18b": 30,
        "recent_wkts_18b": 0,
        "actual_innings_legal_ball_limit": 120.0,
        "venue_par_rpo": 8.25,
        "venue_par_runs": 165.0,
        "innings": 1,
        "match_id": 1,
        "over_ball_num": 1,
        "innings_ball_num": 61,
        "canonical_striker_id": 101,
        "canonical_striker_name": "Test Bat",
        "canonical_bowler_id": 201,
        "canonical_bowler_name": "Test Bowl",
        "is_dls_unresolved": False,
        "required_runs_before": np.nan,
        "required_run_rate_before": np.nan,
    },
    {
        "name": "Scenario 2: Significantly below par, many wickets lost (50/5 in 10 ov)",
        "overid": 10,
        "legal_balls_bowled_before": 60,
        "legal_balls_remaining_before": 60,
        "total_innings_score_before": 50,
        "wickets_before": 5,
        "current_run_rate_before": 5.0,
        "recent_runs_18b": 12,
        "recent_wkts_18b": 2,
        "actual_innings_legal_ball_limit": 120.0,
        "venue_par_rpo": 8.25,
        "venue_par_runs": 165.0,
        "innings": 1,
        "match_id": 2,
        "over_ball_num": 1,
        "innings_ball_num": 61,
        "canonical_striker_id": 101,
        "canonical_striker_name": "Test Bat",
        "canonical_bowler_id": 201,
        "canonical_bowler_name": "Test Bowl",
        "is_dls_unresolved": False,
        "required_runs_before": np.nan,
        "required_run_rate_before": np.nan,
    },
    {
        "name": "Scenario 3: Below par, wickets preserved (60/1 in 10 ov)",
        "overid": 10,
        "legal_balls_bowled_before": 60,
        "legal_balls_remaining_before": 60,
        "total_innings_score_before": 60,
        "wickets_before": 1,
        "current_run_rate_before": 6.0,
        "recent_runs_18b": 18,
        "recent_wkts_18b": 0,
        "actual_innings_legal_ball_limit": 120.0,
        "venue_par_rpo": 8.25,
        "venue_par_runs": 165.0,
        "innings": 1,
        "match_id": 3,
        "over_ball_num": 1,
        "innings_ball_num": 61,
        "canonical_striker_id": 101,
        "canonical_striker_name": "Test Bat",
        "canonical_bowler_id": 201,
        "canonical_bowler_name": "Test Bowl",
        "is_dls_unresolved": False,
        "required_runs_before": np.nan,
        "required_run_rate_before": np.nan,
    },
    {
        "name": "Scenario 4: Above par, wickets lost (100/5 in 10 ov)",
        "overid": 10,
        "legal_balls_bowled_before": 60,
        "legal_balls_remaining_before": 60,
        "total_innings_score_before": 100,
        "wickets_before": 5,
        "current_run_rate_before": 10.0,
        "recent_runs_18b": 28,
        "recent_wkts_18b": 2,
        "actual_innings_legal_ball_limit": 120.0,
        "venue_par_rpo": 8.25,
        "venue_par_runs": 165.0,
        "innings": 1,
        "match_id": 4,
        "over_ball_num": 1,
        "innings_ball_num": 61,
        "canonical_striker_id": 101,
        "canonical_striker_name": "Test Bat",
        "canonical_bowler_id": 201,
        "canonical_bowler_name": "Test Bowl",
        "is_dls_unresolved": False,
        "required_runs_before": np.nan,
        "required_run_rate_before": np.nan,
    },
]

df = pd.DataFrame(scenarios)
engine = PressureEngine()
bat_res = engine.compute_batting_pressure(df)
bowl_res = engine.compute_bowling_pressure(df)

results = []
for i, s in enumerate(scenarios):
    bp = bat_res.loc[i, "batting_pressure"]
    p_def = bat_res.loc[i, "inn1_par_deficit_stress"]
    p_wkt = bat_res.loc[i, "wkt_depletion_stress"]
    p_stg = bat_res.loc[i, "stage_escalation"]

    bw = bowl_res.loc[i, "bowling_pressure"]
    b_conc = bowl_res.loc[i, "inn1_concession_rate_stress"]
    b_opp = bowl_res.loc[i, "opposition_wickets_in_hand_stress"]
    b_stg = bowl_res.loc[i, "stage_escalation"]

    results.append({
        "scenario": s["name"],
        "batting_pressure": bp,
        "bat_par_deficit_stress": p_def,
        "bat_wkt_stress": p_wkt,
        "bowling_pressure": bw,
        "bowl_concession_stress": b_conc,
        "bowl_opp_wkt_stress": b_opp,
        "stage_escalation": p_stg,
    })

res_df = pd.DataFrame(results)
print(res_df.to_string(index=False))
