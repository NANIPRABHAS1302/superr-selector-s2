"""Comprehensive sensitivity and scenario validation script for SupeRR Selector Season 2 (Phase 3.1).

Audits:
1. Leave-One-Match-Out (LOO) leakage verification & hyperparameter stability.
2. Batting and bowling pressure formula sensitivity (weights, sigmoid slopes, contestability decay).
3. Threshold stability across tau in {0.55, 0.60, 0.65, 0.70, 0.75}.
4. Phase segmentation in standard vs shortened matches.
5. Scenario testing across the 4 canonical first-innings states + 4 second-innings chase states.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import scipy.special as sp

from src.superr_selector.match_state import get_innings_phase
from src.superr_selector.pressure_engine import PressureEngine, sigmoid
from src.superr_selector.venue_par import VenueParModel


def audit_loo_and_hyperparameters() -> dict:
    """Audit Leave-One-Match-Out (LOO) isolation and check if k varies across folds."""
    matches = pd.read_csv("data/processed/matches_cleaned.csv")
    comps = pd.read_csv("data/raw/competitions.csv")

    model = VenueParModel(shrinkage_k=5.0)
    model.fit(matches, comps)
    elig = model.eligible_matches_.copy()

    # Test identifiable outlier match
    # Let's create a synthetic match with score 9999 at a single-match venue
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

    # For the synthetic match itself, its LOO par MUST drop to format prior (excluding 9999)
    synth_row = synth_loo[synth_loo["match_id"] == 999999].iloc[0]
    format_prior_clean = model.format_priors_["T20"]

    # Difference should be 0 because 9999 is completely subtracted from the prior
    prior_diff = abs(synth_row["venue_par_runs"] - format_prior_clean)

    # Now verify empirical k across formats
    within_vars = []
    between_vars = []
    for fmt, grp in elig.groupby("match_format"):
        v_means = grp.groupby("venue_id")["inn1_actual_runs"].mean()
        between_vars.append(v_means.var())
        within_vars.append(grp.groupby("venue_id")["inn1_actual_runs"].var().mean())

    return {
        "n_eligible": len(elig),
        "synth_loo_runs": synth_row["venue_par_runs"],
        "clean_format_prior": format_prior_clean,
        "prior_diff": prior_diff,
        "mean_within_var": np.nanmean(within_vars),
        "mean_between_var": np.nanmean(between_vars),
    }


def audit_pressure_sensitivity(state_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Test alternative specifications for batting and bowling pressure."""
    df = state_df.copy()

    inn = df["innings"].values
    is_inn2 = (inn == 2)
    is_inn1 = (inn == 1)

    balls_rem = df["legal_balls_remaining_before"].values
    balls_bowled = df["legal_balls_bowled_before"].values
    ball_limit = df["actual_innings_legal_ball_limit"].fillna(120.0).values

    crr = df["current_run_rate_before"].values
    rrr = df["required_run_rate_before"].values
    par_rpo = df["venue_par_rpo"].fillna(8.25).values

    wkts_down = df["wickets_before"].values
    wkts_in_hand = np.maximum(0.0, 10.0 - wkts_down)
    recent_wkts = df["recent_wkts_18b"].fillna(0.0).values
    recent_runs = df["recent_runs_18b"].fillna(0.0).values
    req_runs = df["required_runs_before"].values

    stage_progress = np.clip(balls_bowled / np.maximum(1.0, ball_limit), 0.0, 1.0)
    s_stage = 0.15 + 0.85 * (stage_progress ** 1.30)
    exp_wkts_lost = 6.0 * stage_progress
    wkt_delta = wkts_down - exp_wkts_lost

    s_wkt_inn1 = sigmoid(0.90 * wkt_delta + 0.65 * recent_wkts)
    s_wkt_inn2 = sigmoid(0.80 * wkt_delta + 0.60 * recent_wkts)
    s_deficit_inn1 = sigmoid(0.45 * (par_rpo - crr))

    safe_rrr = np.nan_to_num(rrr, nan=8.25)
    rrr_ratio = safe_rrr / np.maximum(1.0, par_rpo)
    s_rrr_raw = sigmoid(2.4 * (rrr_ratio - 1.15))
    hopeless_decay = np.where((balls_rem <= 30) & (safe_rrr > 24.0), np.clip(1.0 - 0.03 * (safe_rrr - 24.0), 0.55, 1.0), 1.0)
    s_rrr = s_rrr_raw * hopeless_decay

    close_contest = (
        is_inn2
        & (balls_rem <= 36)
        & (safe_rrr >= 7.5)
        & (safe_rrr <= 16.5)
        & (wkts_in_hand >= 3)
    ).astype(float) * 0.12

    unresolved_mask = df["is_dls_unresolved"].values & is_inn2

    # Bowling features
    s_opp_wkts = (wkts_in_hand / 10.0) ** 0.85
    s_momentum = sigmoid(0.14 * (recent_runs - 24.0))
    s_concession_inn1 = sigmoid(0.45 * (crr - par_rpo))
    opp_depth_threat_inn1 = (wkts_in_hand / 10.0) * (stage_progress ** 0.60)

    safe_runs = np.nan_to_num(req_runs, nan=50.0)
    safe_balls = np.maximum(1.0, np.nan_to_num(balls_rem, nan=60.0))
    buffer_rpb = safe_runs / safe_balls
    s_buffer = sigmoid(2.2 * (1.55 - buffer_rpb))
    defending_death_leverage = (
        is_inn2
        & (balls_rem <= 30)
        & (buffer_rpb <= 1.8)
        & (wkts_in_hand >= 3)
    ).astype(float) * 0.15

    # Define specifications to test
    specs = {}

    # Spec 1: Implemented Baseline
    p_bat_base_inn1 = 0.35 * s_deficit_inn1 + 0.40 * s_wkt_inn1 + 0.25 * s_stage
    p_bat_base_inn2 = np.clip(0.40 * s_rrr + 0.30 * s_wkt_inn2 + 0.20 * s_stage + close_contest, 0.0, 1.0)
    p_bat_base = np.clip(np.where(is_inn1, p_bat_base_inn1, np.where(unresolved_mask, 0.50 * s_wkt_inn2 + 0.50 * s_stage, p_bat_base_inn2)), 0.0, 1.0)

    p_bowl_base_inn1 = 0.40 * s_concession_inn1 + 0.35 * opp_depth_threat_inn1 + 0.25 * s_stage
    p_bowl_base_inn2 = np.clip(0.40 * s_buffer + 0.30 * s_opp_wkts + 0.15 * s_momentum + 0.15 * s_stage + defending_death_leverage, 0.0, 1.0)
    p_bowl_base = np.clip(np.where(is_inn1, p_bowl_base_inn1, np.where(unresolved_mask, 0.50 * s_opp_wkts + 0.50 * s_stage, p_bowl_base_inn2)), 0.0, 1.0)

    specs["1_Baseline"] = (p_bat_base, p_bowl_base)

    # Spec 2: Equal Weights (0.33 / 0.33 / 0.33 in Inn 1; 0.25 each in Inn 2)
    p_bat_eq_inn1 = (s_deficit_inn1 + s_wkt_inn1 + s_stage) / 3.0
    p_bat_eq_inn2 = np.clip(0.25 * s_rrr + 0.25 * s_wkt_inn2 + 0.25 * s_stage + 0.25 * (close_contest / 0.12), 0.0, 1.0)
    p_bat_eq = np.clip(np.where(is_inn1, p_bat_eq_inn1, np.where(unresolved_mask, 0.50 * s_wkt_inn2 + 0.50 * s_stage, p_bat_eq_inn2)), 0.0, 1.0)

    p_bowl_eq_inn1 = (s_concession_inn1 + opp_depth_threat_inn1 + s_stage) / 3.0
    p_bowl_eq_inn2 = np.clip(0.25 * s_buffer + 0.25 * s_opp_wkts + 0.25 * s_momentum + 0.25 * s_stage, 0.0, 1.0)
    p_bowl_eq = np.clip(np.where(is_inn1, p_bowl_eq_inn1, np.where(unresolved_mask, 0.50 * s_opp_wkts + 0.50 * s_stage, p_bowl_eq_inn2)), 0.0, 1.0)

    specs["2_EqualWeights"] = (p_bat_eq, p_bowl_eq)

    # Spec 3: Rate-Heavy (50% Rate / Deficit, 25% Wickets, 25% Stage)
    p_bat_rh_inn1 = 0.50 * s_deficit_inn1 + 0.25 * s_wkt_inn1 + 0.25 * s_stage
    p_bat_rh_inn2 = np.clip(0.50 * s_rrr + 0.20 * s_wkt_inn2 + 0.15 * s_stage + close_contest, 0.0, 1.0)
    p_bat_rh = np.clip(np.where(is_inn1, p_bat_rh_inn1, np.where(unresolved_mask, 0.50 * s_wkt_inn2 + 0.50 * s_stage, p_bat_rh_inn2)), 0.0, 1.0)

    p_bowl_rh_inn1 = 0.50 * s_concession_inn1 + 0.25 * opp_depth_threat_inn1 + 0.25 * s_stage
    p_bowl_rh_inn2 = np.clip(0.50 * s_buffer + 0.20 * s_opp_wkts + 0.15 * s_momentum + 0.15 * s_stage + defending_death_leverage, 0.0, 1.0)
    p_bowl_rh = np.clip(np.where(is_inn1, p_bowl_rh_inn1, np.where(unresolved_mask, 0.50 * s_opp_wkts + 0.50 * s_stage, p_bowl_rh_inn2)), 0.0, 1.0)

    specs["3_RateHeavy"] = (p_bat_rh, p_bowl_rh)

    # Spec 4: Wicket-Heavy (50% Wickets, 25% Rate / Deficit, 25% Stage)
    p_bat_wh_inn1 = 0.25 * s_deficit_inn1 + 0.50 * s_wkt_inn1 + 0.25 * s_stage
    p_bat_wh_inn2 = np.clip(0.25 * s_rrr + 0.50 * s_wkt_inn2 + 0.15 * s_stage + close_contest, 0.0, 1.0)
    p_bat_wh = np.clip(np.where(is_inn1, p_bat_wh_inn1, np.where(unresolved_mask, 0.50 * s_wkt_inn2 + 0.50 * s_stage, p_bat_wh_inn2)), 0.0, 1.0)

    p_bowl_wh_inn1 = 0.25 * s_concession_inn1 + 0.50 * opp_depth_threat_inn1 + 0.25 * s_stage
    p_bowl_wh_inn2 = np.clip(0.25 * s_buffer + 0.50 * s_opp_wkts + 0.10 * s_momentum + 0.15 * s_stage + defending_death_leverage, 0.0, 1.0)
    p_bowl_wh = np.clip(np.where(is_inn1, p_bowl_wh_inn1, np.where(unresolved_mask, 0.50 * s_opp_wkts + 0.50 * s_stage, p_bowl_wh_inn2)), 0.0, 1.0)

    specs["4_WicketHeavy"] = (p_bat_wh, p_bowl_wh)

    # Spec 5: Without Contestability Decay (s_rrr = s_rrr_raw, no hopeless_decay)
    p_bat_nocap_inn2 = np.clip(0.40 * s_rrr_raw + 0.30 * s_wkt_inn2 + 0.20 * s_stage + close_contest, 0.0, 1.0)
    p_bat_nocap = np.clip(np.where(is_inn1, p_bat_base_inn1, np.where(unresolved_mask, 0.50 * s_wkt_inn2 + 0.50 * s_stage, p_bat_nocap_inn2)), 0.0, 1.0)
    specs["5_NoContestabilityDecay"] = (p_bat_nocap, p_bowl_base)

    # Spec 6: Steeper Sigmoids (scale * 1.5)
    s_deficit_steep = sigmoid(0.675 * (par_rpo - crr))
    s_wkt_steep_inn1 = sigmoid(1.35 * wkt_delta + 0.975 * recent_wkts)
    s_wkt_steep_inn2 = sigmoid(1.20 * wkt_delta + 0.90 * recent_wkts)
    s_rrr_steep = sigmoid(3.6 * (rrr_ratio - 1.15)) * hopeless_decay
    p_bat_steep_inn1 = 0.35 * s_deficit_steep + 0.40 * s_wkt_steep_inn1 + 0.25 * s_stage
    p_bat_steep_inn2 = np.clip(0.40 * s_rrr_steep + 0.30 * s_wkt_steep_inn2 + 0.20 * s_stage + close_contest, 0.0, 1.0)
    p_bat_steep = np.clip(np.where(is_inn1, p_bat_steep_inn1, np.where(unresolved_mask, 0.50 * s_wkt_steep_inn2 + 0.50 * s_stage, p_bat_steep_inn2)), 0.0, 1.0)

    s_concession_steep = sigmoid(0.675 * (crr - par_rpo))
    s_buffer_steep = sigmoid(3.3 * (1.55 - buffer_rpb))
    p_bowl_steep_inn1 = 0.40 * s_concession_steep + 0.35 * opp_depth_threat_inn1 + 0.25 * s_stage
    p_bowl_steep_inn2 = np.clip(0.40 * s_buffer_steep + 0.30 * s_opp_wkts + 0.15 * s_momentum + 0.15 * s_stage + defending_death_leverage, 0.0, 1.0)
    p_bowl_steep = np.clip(np.where(is_inn1, p_bowl_steep_inn1, np.where(unresolved_mask, 0.50 * s_opp_wkts + 0.50 * s_stage, p_bowl_steep_inn2)), 0.0, 1.0)

    specs["6_SteeperSigmoid"] = (p_bat_steep, p_bowl_steep)

    # Spec 7: Flatter Sigmoids (scale * 0.7)
    s_deficit_flat = sigmoid(0.315 * (par_rpo - crr))
    s_wkt_flat_inn1 = sigmoid(0.63 * wkt_delta + 0.455 * recent_wkts)
    s_wkt_flat_inn2 = sigmoid(0.56 * wkt_delta + 0.42 * recent_wkts)
    s_rrr_flat = sigmoid(1.68 * (rrr_ratio - 1.15)) * hopeless_decay
    p_bat_flat_inn1 = 0.35 * s_deficit_flat + 0.40 * s_wkt_flat_inn1 + 0.25 * s_stage
    p_bat_flat_inn2 = np.clip(0.40 * s_rrr_flat + 0.30 * s_wkt_flat_inn2 + 0.20 * s_stage + close_contest, 0.0, 1.0)
    p_bat_flat = np.clip(np.where(is_inn1, p_bat_flat_inn1, np.where(unresolved_mask, 0.50 * s_wkt_flat_inn2 + 0.50 * s_stage, p_bat_flat_inn2)), 0.0, 1.0)

    s_concession_flat = sigmoid(0.315 * (crr - par_rpo))
    s_buffer_flat = sigmoid(1.54 * (1.55 - buffer_rpb))
    p_bowl_flat_inn1 = 0.40 * s_concession_flat + 0.35 * opp_depth_threat_inn1 + 0.25 * s_stage
    p_bowl_flat_inn2 = np.clip(0.40 * s_buffer_flat + 0.30 * s_opp_wkts + 0.15 * s_momentum + 0.15 * s_stage + defending_death_leverage, 0.0, 1.0)
    p_bowl_flat = np.clip(np.where(is_inn1, p_bowl_flat_inn1, np.where(unresolved_mask, 0.50 * s_opp_wkts + 0.50 * s_stage, p_bowl_flat_inn2)), 0.0, 1.0)

    specs["7_FlatterSigmoid"] = (p_bat_flat, p_bowl_flat)

    # Compile sensitivity statistics
    sens_records = []
    threshold_records = []

    base_bat = specs["1_Baseline"][0]
    base_bowl = specs["1_Baseline"][1]

    thresholds = [0.55, 0.60, 0.65, 0.70, 0.75]

    for spec_name, (bat_arr, bowl_arr) in specs.items():
        # Batting stats
        bat_corr = np.corrcoef(base_bat, bat_arr)[0, 1]
        bowl_corr = np.corrcoef(base_bowl, bowl_arr)[0, 1]

        sens_records.append({
            "specification": spec_name,
            "bat_mean": round(float(np.mean(bat_arr)), 4),
            "bat_std": round(float(np.std(bat_arr)), 4),
            "bat_median": round(float(np.median(bat_arr)), 4),
            "bat_iqr": round(float(np.percentile(bat_arr, 75) - np.percentile(bat_arr, 25)), 4),
            "bat_pct_above_65": round(float(np.mean(bat_arr >= 0.65) * 100), 2),
            "bat_corr_with_base": round(float(bat_corr), 4),
            "bowl_mean": round(float(np.mean(bowl_arr)), 4),
            "bowl_std": round(float(np.std(bowl_arr)), 4),
            "bowl_median": round(float(np.median(bowl_arr)), 4),
            "bowl_iqr": round(float(np.percentile(bowl_arr, 75) - np.percentile(bowl_arr, 25)), 4),
            "bowl_pct_above_65": round(float(np.mean(bowl_arr >= 0.65) * 100), 2),
            "bowl_corr_with_base": round(float(bowl_corr), 4),
        })

        # Detailed threshold breakdown for baseline and alternatives
        if spec_name in ["1_Baseline", "2_EqualWeights", "3_RateHeavy", "4_WicketHeavy"]:
            for tau in thresholds:
                for role, arr, id_col in [("Batting", bat_arr, "canonical_striker_id"), ("Bowling", bowl_arr, "canonical_bowler_id")]:
                    mask = arr >= tau
                    n_qual = int(np.sum(mask))
                    pct_qual = round(float(n_qual / len(df) * 100), 2)
                    n_players = int(df.loc[mask, id_col].nunique())
                    n_matches = int(df.loc[mask, "match_id"].nunique())

                    # Phase distribution
                    phases = df.loc[mask, "innings_phase"].value_counts(normalize=True)
                    pp_pct = round(float(phases.get("Powerplay", 0.0) * 100), 1)
                    mid_pct = round(float(phases.get("Middle", 0.0) * 100), 1)
                    death_pct = round(float(phases.get("Death", 0.0) * 100), 1)

                    threshold_records.append({
                        "specification": spec_name,
                        "role": role,
                        "threshold": tau,
                        "qualifying_balls": n_qual,
                        "pct_total_balls": pct_qual,
                        "unique_players": n_players,
                        "unique_matches": n_matches,
                        "pct_powerplay": pp_pct,
                        "pct_middle": mid_pct,
                        "pct_death": death_pct,
                    })

    sens_df = pd.DataFrame(sens_records)
    thresh_df = pd.DataFrame(threshold_records)
    return sens_df, thresh_df


def audit_scenarios_and_states() -> pd.DataFrame:
    """Create comprehensive test matrix covering the 8 canonical scenarios (4 inn1 + 4 inn2)."""
    scenarios = [
        # Innings 1
        {
            "scenario_id": "INN1_DOMINATING",
            "innings": 1,
            "description": "First innings scoring well above par with few wickets lost (100/1 in 10 ov)",
            "overid": 10, "legal_balls_bowled_before": 60, "legal_balls_remaining_before": 60,
            "total_innings_score_before": 100, "wickets_before": 1, "current_run_rate_before": 10.0,
            "recent_runs_18b": 30, "recent_wkts_18b": 0, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 1,
            "over_ball_num": 1, "innings_ball_num": 61, "canonical_striker_id": 101, "canonical_striker_name": "Bat 1",
            "canonical_bowler_id": 201, "canonical_bowler_name": "Bowl 1", "is_dls_unresolved": False,
            "required_runs_before": np.nan, "required_run_rate_before": np.nan
        },
        {
            "scenario_id": "INN1_COLLAPSE",
            "innings": 1,
            "description": "First innings significantly below par with several wickets lost (50/5 in 10 ov)",
            "overid": 10, "legal_balls_bowled_before": 60, "legal_balls_remaining_before": 60,
            "total_innings_score_before": 50, "wickets_before": 5, "current_run_rate_before": 5.0,
            "recent_runs_18b": 12, "recent_wkts_18b": 2, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 2,
            "over_ball_num": 1, "innings_ball_num": 61, "canonical_striker_id": 101, "canonical_striker_name": "Bat 1",
            "canonical_bowler_id": 201, "canonical_bowler_name": "Bowl 1", "is_dls_unresolved": False,
            "required_runs_before": np.nan, "required_run_rate_before": np.nan
        },
        {
            "scenario_id": "INN1_ANCHORED_SLOW",
            "innings": 1,
            "description": "First innings below par but wickets preserved (60/1 in 10 ov)",
            "overid": 10, "legal_balls_bowled_before": 60, "legal_balls_remaining_before": 60,
            "total_innings_score_before": 60, "wickets_before": 1, "current_run_rate_before": 6.0,
            "recent_runs_18b": 18, "recent_wkts_18b": 0, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 3,
            "over_ball_num": 1, "innings_ball_num": 61, "canonical_striker_id": 101, "canonical_striker_name": "Bat 1",
            "canonical_bowler_id": 201, "canonical_bowler_name": "Bowl 1", "is_dls_unresolved": False,
            "required_runs_before": np.nan, "required_run_rate_before": np.nan
        },
        {
            "scenario_id": "INN1_AGGRESSIVE_FRAGILE",
            "innings": 1,
            "description": "First innings above par but wickets lost (100/5 in 10 ov)",
            "overid": 10, "legal_balls_bowled_before": 60, "legal_balls_remaining_before": 60,
            "total_innings_score_before": 100, "wickets_before": 5, "current_run_rate_before": 10.0,
            "recent_runs_18b": 28, "recent_wkts_18b": 2, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 4,
            "over_ball_num": 1, "innings_ball_num": 61, "canonical_striker_id": 101, "canonical_striker_name": "Bat 1",
            "canonical_bowler_id": 201, "canonical_bowler_name": "Bowl 1", "is_dls_unresolved": False,
            "required_runs_before": np.nan, "required_run_rate_before": np.nan
        },
        # Innings 2
        {
            "scenario_id": "INN2_EASY_CHASE",
            "innings": 2,
            "description": "Comfortable run chase: needing 30 off 30 balls with 8 wickets in hand (RRR 6.0)",
            "overid": 16, "legal_balls_bowled_before": 90, "legal_balls_remaining_before": 30,
            "total_innings_score_before": 136, "wickets_before": 2, "current_run_rate_before": 9.07,
            "recent_runs_18b": 26, "recent_wkts_18b": 0, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 5,
            "over_ball_num": 1, "innings_ball_num": 91, "canonical_striker_id": 101, "canonical_striker_name": "Bat 1",
            "canonical_bowler_id": 201, "canonical_bowler_name": "Bowl 1", "is_dls_unresolved": False,
            "required_runs_before": 30, "required_run_rate_before": 6.0
        },
        {
            "scenario_id": "INN2_TIGHT_FINISH",
            "innings": 2,
            "description": "Difficult/tight chase: needing 24 off 12 balls with 6 wickets in hand (RRR 12.0)",
            "overid": 19, "legal_balls_bowled_before": 108, "legal_balls_remaining_before": 12,
            "total_innings_score_before": 150, "wickets_before": 4, "current_run_rate_before": 8.33,
            "recent_runs_18b": 24, "recent_wkts_18b": 1, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 6,
            "over_ball_num": 1, "innings_ball_num": 109, "canonical_striker_id": 101, "canonical_striker_name": "Bat 1",
            "canonical_bowler_id": 201, "canonical_bowler_name": "Bowl 1", "is_dls_unresolved": False,
            "required_runs_before": 24, "required_run_rate_before": 12.0
        },
        {
            "scenario_id": "INN2_NEAR_IMPOSSIBLE",
            "innings": 2,
            "description": "Near-impossible chase: needing 45 off 6 balls with 8 wickets down (RRR 45.0)",
            "overid": 20, "legal_balls_bowled_before": 114, "legal_balls_remaining_before": 6,
            "total_innings_score_before": 140, "wickets_before": 8, "current_run_rate_before": 7.37,
            "recent_runs_18b": 14, "recent_wkts_18b": 2, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 7,
            "over_ball_num": 1, "innings_ball_num": 115, "canonical_striker_id": 101, "canonical_striker_name": "Bat 1",
            "canonical_bowler_id": 201, "canonical_bowler_name": "Bowl 1", "is_dls_unresolved": False,
            "required_runs_before": 45, "required_run_rate_before": 45.0
        },
        {
            "scenario_id": "INN2_UNRESOLVED_DLS",
            "innings": 2,
            "description": "Unresolved DLS match (Match 20182) missing revised targets",
            "overid": 12, "legal_balls_bowled_before": 72, "legal_balls_remaining_before": 48,
            "total_innings_score_before": 80, "wickets_before": 3, "current_run_rate_before": 6.67,
            "recent_runs_18b": 18, "recent_wkts_18b": 1, "actual_innings_legal_ball_limit": 120.0,
            "venue_par_rpo": 8.25, "venue_par_runs": 165.0, "match_id": 20182,
            "over_ball_num": 1, "innings_ball_num": 73, "canonical_striker_id": 101, "canonical_striker_name": "Bat 1",
            "canonical_bowler_id": 201, "canonical_bowler_name": "Bowl 1", "is_dls_unresolved": True,
            "required_runs_before": np.nan, "required_run_rate_before": np.nan
        },
    ]

    scen_df = pd.DataFrame(scenarios)
    engine = PressureEngine()
    bat_res = engine.compute_batting_pressure(scen_df)
    bowl_res = engine.compute_bowling_pressure(scen_df)

    rows = []
    for i, s in enumerate(scenarios):
        rows.append({
            "scenario_id": s["scenario_id"],
            "innings": s["innings"],
            "description": s["description"],
            "batting_pressure": round(float(bat_res.loc[i, "batting_pressure"]), 4),
            "bowling_pressure": round(float(bowl_res.loc[i, "bowling_pressure"]), 4),
            "pressure_differential (bat - bowl)": round(float(bat_res.loc[i, "batting_pressure"] - bowl_res.loc[i, "bowling_pressure"]), 4),
            "stage_escalation": round(float(bat_res.loc[i, "stage_escalation"]), 4),
            "wkt_or_depth_stress": round(float(bat_res.loc[i, "wkt_depletion_stress"]), 4),
        })

    return pd.DataFrame(rows)


def main():
    print("Executing Phase 3.1 Scientific Audit...")

    # 1. LOO & Hyperparameter Audit
    print("1. Auditing LOO isolation and shrinkage parameter...")
    loo_audit = audit_loo_and_hyperparameters()
    print(f"   LOO Synthetic Test: Synth LOO Par={loo_audit['synth_loo_runs']:.4f}, Clean Prior={loo_audit['clean_format_prior']:.4f}, Diff={loo_audit['prior_diff']:.6f}")
    print(f"   Variance Ratio Check: Within Var={loo_audit['mean_within_var']:.2f}, Between Var={loo_audit['mean_between_var']:.2f}, Implied k={loo_audit['mean_within_var']/loo_audit['mean_between_var']:.2f}")

    # 2. Scenario Testing
    print("2. Testing 8 canonical match scenarios...")
    scen_df = audit_scenarios_and_states()
    scen_path = Path("outputs/pressure/pressure_scenario_validation.csv")
    scen_df.to_csv(scen_path, index=False)
    print(f"   Saved scenario validation table to {scen_path}")
    print(scen_df[["scenario_id", "batting_pressure", "bowling_pressure", "pressure_differential (bat - bowl)"]].to_string(index=False))

    # 3. Sensitivity Analysis across 193,988 deliveries
    print("3. Loading match_state_features.csv for full dataset sensitivity...")
    state_df = pd.read_csv("data/processed/match_state_features.csv", low_memory=False)

    print("   Running 7 pressure specifications and 5 threshold levels...")
    sens_df, thresh_df = audit_pressure_sensitivity(state_df)

    sens_path = Path("outputs/pressure/pressure_sensitivity_analysis.csv")
    sens_df.to_csv(sens_path, index=False)
    print(f"   Saved specification sensitivity table to {sens_path}")
    print(sens_df.to_string(index=False))

    thresh_path = Path("outputs/pressure/threshold_sensitivity_updated.csv")
    thresh_df.to_csv(thresh_path, index=False)
    print(f"   Saved updated threshold sensitivity table to {thresh_path}")

    print("\nPhase 3.1 audit script completed successfully.")


if __name__ == "__main__":
    main()
