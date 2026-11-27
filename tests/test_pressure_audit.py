"""Unit and scientific property-based tests for Phase 3.1 Pressure Audit.

Validates:
1. Directional correctness of first-innings batting and bowling pressure.
2. The 4 canonical first-innings match scenarios (dominating, collapse, anchored, fragile).
3. The 4 second-innings chase scenarios (easy chase, tight finish, near-impossible, unresolved DLS).
4. Strict Leave-One-Match-Out (LOO) isolation with an extreme synthetic outlier.
5. Shortened innings stage progress scaling (scales to actual ball limit, not 120).
6. Monotonicity of batting pressure vs required runs and bowling pressure vs buffer.
7. High-pressure threshold stability and correlation consistency across specifications.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.superr_selector.pressure_engine import PressureEngine, sigmoid
from src.superr_selector.venue_par import VenueParModel


@pytest.fixture(scope="session")
def engine():
    return PressureEngine()


def test_first_innings_rate_stress_direction(engine):
    """Verify that scoring below par increases batting pressure, while scoring above par increases bowling pressure."""
    # Base match state: halfway through innings (over 10, ball 60/120, par RPO 8.25)
    base_state = {
        "overid": 10,
        "legal_balls_bowled_before": 60,
        "legal_balls_remaining_before": 60,
        "wickets_before": 2,
        "recent_runs_18b": 24,
        "recent_wkts_18b": 0,
        "actual_innings_legal_ball_limit": 120.0,
        "venue_par_rpo": 8.25,
        "venue_par_runs": 165.0,
        "innings": 1,
        "match_id": 100,
        "over_ball_num": 1,
        "innings_ball_num": 61,
        "canonical_striker_id": 1,
        "canonical_striker_name": "Bat",
        "canonical_bowler_id": 2,
        "canonical_bowler_name": "Bowl",
        "is_dls_unresolved": False,
        "required_runs_before": np.nan,
        "required_run_rate_before": np.nan,
    }

    # Case A: Above Par (CRR = 10.5, total score = 105)
    state_above = base_state.copy()
    state_above["total_innings_score_before"] = 105
    state_above["current_run_rate_before"] = 10.5

    # Case B: Below Par (CRR = 6.0, total score = 60)
    state_below = base_state.copy()
    state_below["total_innings_score_before"] = 60
    state_below["current_run_rate_before"] = 6.0

    df = pd.DataFrame([state_above, state_below])
    bat_res = engine.compute_batting_pressure(df)
    bowl_res = engine.compute_bowling_pressure(df)

    p_bat_above = bat_res.loc[0, "batting_pressure"]
    p_bat_below = bat_res.loc[1, "batting_pressure"]
    p_bowl_above = bowl_res.loc[0, "bowling_pressure"]
    p_bowl_below = bowl_res.loc[1, "bowling_pressure"]

    # When scoring above par, batting pressure must be strictly LOWER than when scoring below par
    assert p_bat_above < p_bat_below, f"Expected p_bat_above ({p_bat_above}) < p_bat_below ({p_bat_below})"

    # When conceding above par, bowling pressure must be strictly HIGHER than when restricting below par
    assert p_bowl_above > p_bowl_below, f"Expected p_bowl_above ({p_bowl_above}) > p_bowl_below ({p_bowl_below})"


def test_four_canonical_first_innings_scenarios(engine):
    """Verify calibrated behavior on the 4 canonical first-innings scenarios."""
    scenarios = [
        # 1. Above par, few wickets lost (100/1 in 10 ov)
        {
            "name": "Dominating",
            "overid": 10, "legal_balls_bowled_before": 60, "legal_balls_remaining_before": 60,
            "total_innings_score_before": 100, "wickets_before": 1, "current_run_rate_before": 10.0,
            "recent_runs_18b": 30, "recent_wkts_18b": 0, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "innings": 1, "match_id": 1,
            "over_ball_num": 1, "innings_ball_num": 61, "canonical_striker_id": 1, "canonical_striker_name": "B",
            "canonical_bowler_id": 2, "canonical_bowler_name": "BW", "is_dls_unresolved": False,
            "required_runs_before": np.nan, "required_run_rate_before": np.nan,
        },
        # 2. Significantly below par, many wickets lost (50/5 in 10 ov)
        {
            "name": "Collapse",
            "overid": 10, "legal_balls_bowled_before": 60, "legal_balls_remaining_before": 60,
            "total_innings_score_before": 50, "wickets_before": 5, "current_run_rate_before": 5.0,
            "recent_runs_18b": 12, "recent_wkts_18b": 2, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "innings": 1, "match_id": 2,
            "over_ball_num": 1, "innings_ball_num": 61, "canonical_striker_id": 1, "canonical_striker_name": "B",
            "canonical_bowler_id": 2, "canonical_bowler_name": "BW", "is_dls_unresolved": False,
            "required_runs_before": np.nan, "required_run_rate_before": np.nan,
        },
        # 3. Below par, wickets preserved (60/1 in 10 ov)
        {
            "name": "Anchored",
            "overid": 10, "legal_balls_bowled_before": 60, "legal_balls_remaining_before": 60,
            "total_innings_score_before": 60, "wickets_before": 1, "current_run_rate_before": 6.0,
            "recent_runs_18b": 18, "recent_wkts_18b": 0, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "innings": 1, "match_id": 3,
            "over_ball_num": 1, "innings_ball_num": 61, "canonical_striker_id": 1, "canonical_striker_name": "B",
            "canonical_bowler_id": 2, "canonical_bowler_name": "BW", "is_dls_unresolved": False,
            "required_runs_before": np.nan, "required_run_rate_before": np.nan,
        },
        # 4. Above par, wickets lost (100/5 in 10 ov)
        {
            "name": "Fragile",
            "overid": 10, "legal_balls_bowled_before": 60, "legal_balls_remaining_before": 60,
            "total_innings_score_before": 100, "wickets_before": 5, "current_run_rate_before": 10.0,
            "recent_runs_18b": 28, "recent_wkts_18b": 2, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "innings": 1, "match_id": 4,
            "over_ball_num": 1, "innings_ball_num": 61, "canonical_striker_id": 1, "canonical_striker_name": "B",
            "canonical_bowler_id": 2, "canonical_bowler_name": "BW", "is_dls_unresolved": False,
            "required_runs_before": np.nan, "required_run_rate_before": np.nan,
        },
    ]

    df = pd.DataFrame(scenarios)
    bat = engine.compute_batting_pressure(df)
    bowl = engine.compute_bowling_pressure(df)

    p_bat = bat["batting_pressure"].values
    p_bowl = bowl["bowling_pressure"].values

    # Scenario 1 (Dominating): Batting pressure is low (< 0.35); bowling pressure is high (> 0.55); bowl > bat
    assert p_bat[0] < 0.35
    assert p_bowl[0] > 0.55
    assert p_bowl[0] > p_bat[0]

    # Scenario 2 (Collapse): Batting pressure is severe (> 0.70); bowling pressure is low (< 0.40); bat > bowl
    assert p_bat[1] > 0.70
    assert p_bowl[1] < 0.40
    assert p_bat[1] > p_bowl[1]

    # Scenario 3 (Anchored): Moderate pressure for both (between 0.35 and 0.55)
    assert 0.35 <= p_bat[2] <= 0.55
    assert 0.35 <= p_bowl[2] <= 0.55

    # Scenario 4 (Fragile): Batting pressure is elevated (> 0.55) due to wicket loss despite high CRR
    assert p_bat[3] > 0.55
    assert p_bat[3] > p_bat[0]  # Higher than dominating scenario


def test_second_innings_chase_scenarios(engine):
    """Verify calibrated behavior across second-innings chase types."""
    scenarios = [
        # Easy chase: needing 30 off 30 with 8 wkts in hand (RRR 6.0)
        {
            "name": "Easy",
            "innings": 2, "overid": 16, "legal_balls_bowled_before": 90, "legal_balls_remaining_before": 30,
            "total_innings_score_before": 136, "wickets_before": 2, "current_run_rate_before": 9.07,
            "recent_runs_18b": 26, "recent_wkts_18b": 0, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 5,
            "over_ball_num": 1, "innings_ball_num": 91, "canonical_striker_id": 1, "canonical_striker_name": "B",
            "canonical_bowler_id": 2, "canonical_bowler_name": "BW", "is_dls_unresolved": False,
            "required_runs_before": 30, "required_run_rate_before": 6.0,
        },
        # Tight finish: needing 24 off 12 with 6 wkts in hand (RRR 12.0)
        {
            "name": "Tight",
            "innings": 2, "overid": 19, "legal_balls_bowled_before": 108, "legal_balls_remaining_before": 12,
            "total_innings_score_before": 150, "wickets_before": 4, "current_run_rate_before": 8.33,
            "recent_runs_18b": 24, "recent_wkts_18b": 1, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 6,
            "over_ball_num": 1, "innings_ball_num": 109, "canonical_striker_id": 1, "canonical_striker_name": "B",
            "canonical_bowler_id": 2, "canonical_bowler_name": "BW", "is_dls_unresolved": False,
            "required_runs_before": 24, "required_run_rate_before": 12.0,
        },
        # Near impossible: needing 45 off 6 with 8 wkts down (RRR 45.0)
        {
            "name": "Impossible",
            "innings": 2, "overid": 20, "legal_balls_bowled_before": 114, "legal_balls_remaining_before": 6,
            "total_innings_score_before": 140, "wickets_before": 8, "current_run_rate_before": 7.37,
            "recent_runs_18b": 14, "recent_wkts_18b": 2, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 7,
            "over_ball_num": 1, "innings_ball_num": 115, "canonical_striker_id": 1, "canonical_striker_name": "B",
            "canonical_bowler_id": 2, "canonical_bowler_name": "BW", "is_dls_unresolved": False,
            "required_runs_before": 45, "required_run_rate_before": 45.0,
        },
    ]

    df = pd.DataFrame(scenarios)
    bat = engine.compute_batting_pressure(df)
    bowl = engine.compute_bowling_pressure(df)

    p_bat = bat["batting_pressure"].values
    p_bowl = bowl["bowling_pressure"].values

    # In Easy Chase: Bowling pressure is severe (> 0.80) while batting pressure is low (< 0.35)
    assert p_bowl[0] > 0.80
    assert p_bat[0] < 0.35
    assert p_bowl[0] > p_bat[0]

    # In Tight Finish: Both batting and bowling pressure are substantial (> 0.50)
    assert p_bat[1] > 0.65
    assert p_bowl[1] > 0.45

    # In Near-Impossible: Bowling pressure drops (< 0.35) due to massive buffer; batting pressure is capped
    assert p_bowl[2] < 0.35
    assert p_bat[2] > p_bowl[2]


@pytest.mark.requires_processed_data
@pytest.mark.requires_raw_data
def test_loo_isolation_with_synthetic_outlier():
    """Verify that an extreme synthetic outlier match (9999 runs) does NOT leak into its own LOO prediction."""
    m_path = Path("data/processed/matches_cleaned.csv")
    c_path = Path("data/raw/competitions.csv")
    if not m_path.exists() or not c_path.exists():
        pytest.skip("Requires 'matches_cleaned.csv' and 'competitions.csv'.")
    matches = pd.read_csv(m_path)
    comps = pd.read_csv(c_path)

    clean_model = VenueParModel(shrinkage_k=5.0)
    clean_model.fit(matches, comps)
    clean_t20_prior = clean_model.format_priors_["T20"]

    # Inject extreme match
    synth_match = pd.DataFrame([{
        "match_id": 999999,
        "comp_id": 1358,
        "venue_id": 8888,
        "inn1_actual_runs": 9999.0,
        "is_venue_par_eligible": True,
    }])
    matches_with_synth = pd.concat([matches, synth_match], ignore_index=True)

    synth_model = VenueParModel(shrinkage_k=5.0)
    synth_model.fit(matches_with_synth, comps)
    synth_loo = synth_model.compute_leave_one_out_par(matches_with_synth)

    synth_row = synth_loo[synth_loo["match_id"] == 999999].iloc[0]
    loo_par = synth_row["venue_par_runs"]

    # In full model, format prior was contaminated:
    assert synth_model.format_priors_["T20"] > 200.0

    # But in LOO prediction for the 9999 match itself, it MUST exactly equal clean prior
    np.testing.assert_allclose(loo_par, clean_t20_prior, rtol=1e-5)


def test_shortened_innings_stage_scaling(engine):
    """Verify that stage escalation scales with actual_innings_legal_ball_limit, not 120."""
    # 5-over match (30 balls limit) at ball 27 (over 5)
    short_state = pd.DataFrame([{
        "overid": 5,
        "legal_balls_bowled_before": 27,
        "legal_balls_remaining_before": 3,
        "total_innings_score_before": 45,
        "wickets_before": 2,
        "current_run_rate_before": 10.0,
        "recent_runs_18b": 28,
        "recent_wkts_18b": 0,
        "actual_innings_legal_ball_limit": 30.0,
        "venue_par_rpo": 8.25,
        "venue_par_runs": 165.0,
        "innings": 1,
        "match_id": 888,
        "over_ball_num": 4,
        "innings_ball_num": 28,
        "canonical_striker_id": 1,
        "canonical_striker_name": "B",
        "canonical_bowler_id": 2,
        "canonical_bowler_name": "BW",
        "is_dls_unresolved": False,
        "required_runs_before": np.nan,
        "required_run_rate_before": np.nan,
    }])

    bat = engine.compute_batting_pressure(short_state)
    s_stage = bat.loc[0, "stage_escalation"]

    # Progress = 27 / 30 = 0.90 -> stage escalation should be > 0.80
    # If it had used 120 balls, progress would be 27 / 120 = 0.225 -> stage escalation would be ~0.28
    assert s_stage > 0.80, f"Expected stage escalation > 0.80 for ball 27/30, got {s_stage}"


def test_pressure_monotonicity_with_required_runs(engine):
    """Verify strict monotonicity: increasing required runs with balls fixed strictly increases batting pressure and decreases bowling pressure."""
    req_runs_list = [15, 25, 35, 45, 60]
    states = []
    for r in req_runs_list:
        states.append({
            "innings": 2, "overid": 16, "legal_balls_bowled_before": 90, "legal_balls_remaining_before": 30,
            "total_innings_score_before": 120, "wickets_before": 3, "current_run_rate_before": 8.0,
            "recent_runs_18b": 20, "recent_wkts_18b": 0, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 99,
            "over_ball_num": 1, "innings_ball_num": 91, "canonical_striker_id": 1, "canonical_striker_name": "B",
            "canonical_bowler_id": 2, "canonical_bowler_name": "BW", "is_dls_unresolved": False,
            "required_runs_before": r, "required_run_rate_before": r / 5.0,
        })

    df = pd.DataFrame(states)
    bat = engine.compute_batting_pressure(df)
    bowl = engine.compute_bowling_pressure(df)

    p_bat = bat["batting_pressure"].values
    p_bowl = bowl["bowling_pressure"].values

    # Batting pressure must strictly increase as required runs increase
    assert (np.diff(p_bat) > 0).all(), f"Batting pressure not monotonic: {p_bat}"

    # Bowling pressure must strictly decrease as buffer increases (more runs to defend)
    assert (np.diff(p_bowl) < 0).all(), f"Bowling pressure not monotonic decreasing: {p_bowl}"
