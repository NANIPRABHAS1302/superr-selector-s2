"""SupeRR Selector Season 2 - Dual-Model Pressure Index Engine.

Implements independent, research-grade, non-performance-based pressure models:
- Model A: Batting Pressure (P_bat in [0, 1])
- Model B: Bowling Pressure (P_bowl in [0, 1])

Core Mathematical Principles:
1. Pressure describes the difficulty of the situation, never player performance.
2. Independent, asymmetric formulations for batting and bowling.
3. Zero arbitrary multipliers, player biases, or team bonuses.
4. Bounded, interpretable component features calibrated on empirical distributions.
5. Strict handling of edge cases (unresolved DLS, all-out innings, short overs).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.special as sp

logger = logging.getLogger(__name__)


def sigmoid(x: np.ndarray | pd.Series | float) -> np.ndarray | pd.Series | float:
    """Logistic sigmoid activation function."""
    return sp.expit(x)


class PressureEngine:
    """Calculates independent Batting and Bowling Pressure Indices from reconstructed match states."""

    def __init__(self) -> None:
        pass

    def compute_batting_pressure(self, state_df: pd.DataFrame) -> pd.DataFrame:
        """Compute delivery-level Batting Pressure (P_bat) and its sub-components."""
        df = state_df.copy()

        # 1. Base Variables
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

        # 2. Stage / Time Escalation (Applies to both innings)
        # Smoothly rises from 0.15 at ball 0 to 1.0 at final ball
        stage_progress = np.clip(balls_bowled / np.maximum(1.0, ball_limit), 0.0, 1.0)
        s_stage = 0.15 + 0.85 * (stage_progress ** 1.30)

        # 3. Expected Wickets Lost at this stage of the match
        # Historical baseline: ~6.0 wickets lost across a full 120-ball innings
        exp_wkts_lost = 6.0 * stage_progress

        # 4. Wicket Depletion Stress
        # Combines deviation from expected wickets lost with recent wicket fall momentum
        wkt_delta = wkts_down - exp_wkts_lost
        s_wkt_inn1 = sigmoid(0.90 * wkt_delta + 0.65 * recent_wkts)
        s_wkt_inn2 = sigmoid(0.80 * wkt_delta + 0.60 * recent_wkts)

        # 5. Innings 1: Par Deficit Stress
        # Compares current scoring rate to venue par benchmark
        # Deficit is positive when scoring below par
        rpo_deficit = par_rpo - crr
        s_deficit_inn1 = sigmoid(0.45 * rpo_deficit)

        # Combined Innings 1 Batting Pressure
        p_bat_inn1 = 0.35 * s_deficit_inn1 + 0.40 * s_wkt_inn1 + 0.25 * s_stage

        # 6. Innings 2: Required Run Rate (RRR) Stress & Leverage
        # Ratio of RRR to venue par RPO
        safe_rrr = np.nan_to_num(rrr, nan=8.25)
        rrr_ratio = safe_rrr / np.maximum(1.0, par_rpo)

        # Sigmoid activation around 1.15x par
        s_rrr_raw = sigmoid(2.4 * (rrr_ratio - 1.15))

        # Game Theory / Contestability Cap:
        # If RRR > 24.0 with fewer than 30 balls remaining, the match is transitioning to a lost cause.
        # Extreme pressure is reserved for contested, achievable matches, not hopeless blowouts.
        hopeless_decay = np.where((balls_rem <= 30) & (safe_rrr > 24.0), np.clip(1.0 - 0.03 * (safe_rrr - 24.0), 0.55, 1.0), 1.0)
        s_rrr = s_rrr_raw * hopeless_decay

        # Contestability / Closeness Leverage Bonus
        # Highest when match is tight in final 36 balls with wickets in hand
        close_contest = (
            is_inn2
            & (balls_rem <= 36)
            & (safe_rrr >= 7.5)
            & (safe_rrr <= 16.5)
            & (wkts_in_hand >= 3)
        ).astype(float) * 0.12

        # Combined Innings 2 Batting Pressure
        p_bat_inn2 = np.clip(
            0.40 * s_rrr + 0.30 * s_wkt_inn2 + 0.20 * s_stage + close_contest,
            0.0,
            1.0,
        )

        # For Unresolved DLS matches in Innings 2, fall back gracefully to stage and wicket stress
        unresolved_mask = df["is_dls_unresolved"].values & is_inn2
        p_bat_unresolved = np.clip(0.50 * s_wkt_inn2 + 0.50 * s_stage, 0.0, 1.0)

        # Assemble Final Batting Pressure
        batting_pressure = np.where(
            is_inn1,
            p_bat_inn1,
            np.where(unresolved_mask, p_bat_unresolved, p_bat_inn2),
        )
        batting_pressure = np.clip(batting_pressure, 0.0, 1.0)

        # Component features DataFrame
        features = pd.DataFrame({
            "match_id": df["match_id"],
            "innings": df["innings"],
            "overid": df["overid"],
            "over_ball_num": df["over_ball_num"],
            "innings_ball_num": df["innings_ball_num"],
            "canonical_striker_id": df["canonical_striker_id"],
            "canonical_striker_name": df["canonical_striker_name"],
            "stage_escalation": np.round(s_stage, 4),
            "wkt_depletion_stress": np.round(np.where(is_inn1, s_wkt_inn1, s_wkt_inn2), 4),
            "inn1_par_deficit_stress": np.round(np.where(is_inn1, s_deficit_inn1, np.nan), 4),
            "inn2_rrr_stress": np.round(np.where(is_inn2 & (~unresolved_mask), s_rrr, np.nan), 4),
            "batting_closeness_leverage": np.round(np.where(is_inn2, close_contest, 0.0), 4),
            "batting_pressure": np.round(batting_pressure, 4),
        })

        return features

    def compute_bowling_pressure(self, state_df: pd.DataFrame) -> pd.DataFrame:
        """Compute delivery-level Bowling Pressure (P_bowl) and its sub-components."""
        df = state_df.copy()

        # 1. Base Variables
        inn = df["innings"].values
        is_inn2 = (inn == 2)
        is_inn1 = (inn == 1)

        balls_rem = df["legal_balls_remaining_before"].values
        balls_bowled = df["legal_balls_bowled_before"].values
        ball_limit = df["actual_innings_legal_ball_limit"].fillna(120.0).values

        crr = df["current_run_rate_before"].values
        par_rpo = df["venue_par_rpo"].fillna(8.25).values

        wkts_down = df["wickets_before"].values
        wkts_in_hand = np.maximum(0.0, 10.0 - wkts_down)
        recent_runs = df["recent_runs_18b"].fillna(0.0).values

        req_runs = df["required_runs_before"].values

        # 2. Stage Progress
        stage_progress = np.clip(balls_bowled / np.maximum(1.0, ball_limit), 0.0, 1.0)
        s_stage = 0.15 + 0.85 * (stage_progress ** 1.30)

        # 3. Opposition Batting Depth / Wickets in Hand Stress
        # Bowler faces much greater difficulty when opposition has wickets in hand
        # Scale: (W_in_hand / 10)^0.85
        s_opp_wkts = (wkts_in_hand / 10.0) ** 0.85

        # 4. Momentum / Concession Stress
        # Spikes when batting team scored >= 24 runs in previous 18 balls (~8.0 RPO in recent spell)
        s_momentum = sigmoid(0.14 * (recent_runs - 24.0))

        # 5. Innings 1 Bowling Pressure: Concession vs Par & Wicket Inability
        # If batting team is scoring well above venue par, bowling unit is under high restriction pressure
        concession_rate = crr - par_rpo
        s_concession_inn1 = sigmoid(0.45 * concession_rate)

        # If opposition has 8+ wickets in hand deep into the innings (e.g. over 12+), bowling pressure spikes
        opp_depth_threat_inn1 = (wkts_in_hand / 10.0) * (stage_progress ** 0.60)

        p_bowl_inn1 = 0.40 * s_concession_inn1 + 0.35 * opp_depth_threat_inn1 + 0.25 * s_stage

        # 6. Innings 2 Bowling Pressure: Defensive Buffer & Closeness
        # Allowable runs per ball remaining
        safe_runs = np.nan_to_num(req_runs, nan=50.0)
        safe_balls = np.maximum(1.0, np.nan_to_num(balls_rem, nan=60.0))
        buffer_rpb = safe_runs / safe_balls

        # High pressure on bowler when buffer_rpb is small (<= 1.2 runs per ball / <= 7.2 RRR)
        # Low pressure on bowler when buffer_rpb is large (>= 2.5 runs per ball / >= 15 RRR)
        s_buffer = sigmoid(2.2 * (1.55 - buffer_rpb))

        # High-Stakes Defending Leverage:
        # Defending small margins in death overs (overs 16-20) when opponent has wickets in hand
        defending_death_leverage = (
            is_inn2
            & (balls_rem <= 30)
            & (buffer_rpb <= 1.8)
            & (wkts_in_hand >= 3)
        ).astype(float) * 0.15

        # Combined Innings 2 Bowling Pressure
        p_bowl_inn2 = np.clip(
            0.40 * s_buffer + 0.30 * s_opp_wkts + 0.15 * s_momentum + 0.15 * s_stage + defending_death_leverage,
            0.0,
            1.0,
        )

        # For Unresolved DLS matches in Innings 2, fall back gracefully
        unresolved_mask = df["is_dls_unresolved"].values & is_inn2
        p_bowl_unresolved = np.clip(0.50 * s_opp_wkts + 0.50 * s_stage, 0.0, 1.0)

        # Assemble Final Bowling Pressure
        bowling_pressure = np.where(
            is_inn1,
            p_bowl_inn1,
            np.where(unresolved_mask, p_bowl_unresolved, p_bowl_inn2),
        )
        bowling_pressure = np.clip(bowling_pressure, 0.0, 1.0)

        # Component features DataFrame
        features = pd.DataFrame({
            "match_id": df["match_id"],
            "innings": df["innings"],
            "overid": df["overid"],
            "over_ball_num": df["over_ball_num"],
            "innings_ball_num": df["innings_ball_num"],
            "canonical_bowler_id": df["canonical_bowler_id"],
            "canonical_bowler_name": df["canonical_bowler_name"],
            "stage_escalation": np.round(s_stage, 4),
            "opposition_wickets_in_hand_stress": np.round(s_opp_wkts, 4),
            "momentum_concession_stress": np.round(s_momentum, 4),
            "inn1_concession_rate_stress": np.round(np.where(is_inn1, s_concession_inn1, np.nan), 4),
            "inn2_defensive_buffer_stress": np.round(np.where(is_inn2 & (~unresolved_mask), s_buffer, np.nan), 4),
            "defending_death_leverage": np.round(np.where(is_inn2, defending_death_leverage, 0.0), 4),
            "bowling_pressure": np.round(bowling_pressure, 4),
        })

        return features


def run_pressure_pipeline(
    match_state_path: Path | str = "data/processed/match_state_features.csv",
    batting_output_path: Path | str = "data/processed/batting_pressure_features.csv",
    bowling_output_path: Path | str = "data/processed/bowling_pressure_features.csv",
    summary_output_dir: Path | str = "outputs/pressure",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the full pressure modeling pipeline for batting and bowling."""
    st_p = Path(match_state_path)
    bat_p = Path(batting_output_path)
    bowl_p = Path(bowling_output_path)
    sum_dir = Path(summary_output_dir)

    bat_p.parent.mkdir(parents=True, exist_ok=True)
    sum_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading match state features from %s...", st_p)
    state_df = pd.read_csv(st_p, low_memory=False)

    engine = PressureEngine()

    logger.info("Computing Batting Pressure features...")
    bat_df = engine.compute_batting_pressure(state_df)
    bat_df.to_csv(bat_p, index=False)
    logger.info("Saved Batting Pressure features to %s (%d rows)", bat_p, len(bat_df))

    logger.info("Computing Bowling Pressure features...")
    bowl_df = engine.compute_bowling_pressure(state_df)
    bowl_df.to_csv(bowl_p, index=False)
    logger.info("Saved Bowling Pressure features to %s (%d rows)", bowl_p, len(bowl_df))

    # Generate calibration and validation summaries
    _generate_calibration_summaries(state_df, bat_df, bowl_df, sum_dir)

    return bat_df, bowl_df


def _generate_calibration_summaries(
    state_df: pd.DataFrame,
    bat_df: pd.DataFrame,
    bowl_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Generate pressure distribution and threshold validation summaries."""
    p_bat = bat_df["batting_pressure"]
    p_bowl = bowl_df["bowling_pressure"]

    # 1. Distribution Summary
    dist_records: List[Dict[str, Any]] = []

    for name, s in [("Batting_Pressure", p_bat), ("Bowling_Pressure", p_bowl)]:
        dist_records.append({
            "model": name,
            "deliveries_count": len(s),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "p10": round(float(s.quantile(0.10)), 4),
            "p25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "p75": round(float(s.quantile(0.75)), 4),
            "p90": round(float(s.quantile(0.90)), 4),
            "p95": round(float(s.quantile(0.95)), 4),
            "p99": round(float(s.quantile(0.99)), 4),
            "max": round(float(s.max()), 4),
        })

    # By Phase
    phases = state_df["innings_phase"]
    for ph in ["Powerplay", "Middle", "Death"]:
        sub_mask = (phases == ph)
        dist_records.append({
            "model": f"Batting_{ph}",
            "deliveries_count": int(sub_mask.sum()),
            "mean": round(float(p_bat[sub_mask].mean()), 4),
            "std": round(float(p_bat[sub_mask].std()), 4),
            "min": round(float(p_bat[sub_mask].min()), 4),
            "p10": round(float(p_bat[sub_mask].quantile(0.10)), 4),
            "p25": round(float(p_bat[sub_mask].quantile(0.25)), 4),
            "median": round(float(p_bat[sub_mask].median()), 4),
            "p75": round(float(p_bat[sub_mask].quantile(0.75)), 4),
            "p90": round(float(p_bat[sub_mask].quantile(0.90)), 4),
            "p95": round(float(p_bat[sub_mask].quantile(0.95)), 4),
            "p99": round(float(p_bat[sub_mask].quantile(0.99)), 4),
            "max": round(float(p_bat[sub_mask].max()), 4),
        })
        dist_records.append({
            "model": f"Bowling_{ph}",
            "deliveries_count": int(sub_mask.sum()),
            "mean": round(float(p_bowl[sub_mask].mean()), 4),
            "std": round(float(p_bowl[sub_mask].std()), 4),
            "min": round(float(p_bowl[sub_mask].min()), 4),
            "p10": round(float(p_bowl[sub_mask].quantile(0.10)), 4),
            "p25": round(float(p_bowl[sub_mask].quantile(0.25)), 4),
            "median": round(float(p_bowl[sub_mask].median()), 4),
            "p75": round(float(p_bowl[sub_mask].quantile(0.75)), 4),
            "p90": round(float(p_bowl[sub_mask].quantile(0.90)), 4),
            "p95": round(float(p_bowl[sub_mask].quantile(0.95)), 4),
            "p99": round(float(p_bowl[sub_mask].quantile(0.99)), 4),
            "max": round(float(p_bowl[sub_mask].max()), 4),
        })

    dist_df = pd.DataFrame(dist_records)
    dist_path = out_dir / "pressure_distribution.csv"
    dist_df.to_csv(dist_path, index=False)
    logger.info("Saved pressure distribution table to %s", dist_path)

    # 2. Threshold Sensitivity & Validation
    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    val_records: List[Dict[str, Any]] = []

    m_ids = state_df["match_id"]
    strikers = state_df["canonical_striker_id"]
    bowlers = state_df["canonical_bowler_id"]

    for t in thresholds:
        # Batting threshold stats
        bat_high = p_bat >= t
        val_records.append({
            "model": "Batting",
            "threshold": t,
            "high_pressure_balls": int(bat_high.sum()),
            "pct_total_balls": round(float(bat_high.mean() * 100), 2),
            "covered_matches": int(m_ids[bat_high].nunique()),
            "covered_players": int(strikers[bat_high].nunique()),
            "powerplay_pct": round(float((phases[bat_high] == "Powerplay").mean() * 100), 2),
            "middle_pct": round(float((phases[bat_high] == "Middle").mean() * 100), 2),
            "death_pct": round(float((phases[bat_high] == "Death").mean() * 100), 2),
        })

        # Bowling threshold stats
        bowl_high = p_bowl >= t
        val_records.append({
            "model": "Bowling",
            "threshold": t,
            "high_pressure_balls": int(bowl_high.sum()),
            "pct_total_balls": round(float(bowl_high.mean() * 100), 2),
            "covered_matches": int(m_ids[bowl_high].nunique()),
            "covered_players": int(bowlers[bowl_high].nunique()),
            "powerplay_pct": round(float((phases[bowl_high] == "Powerplay").mean() * 100), 2),
            "middle_pct": round(float((phases[bowl_high] == "Middle").mean() * 100), 2),
            "death_pct": round(float((phases[bowl_high] == "Death").mean() * 100), 2),
        })

    val_df = pd.DataFrame(val_records)
    val_path = out_dir / "pressure_validation.csv"
    val_df.to_csv(val_path, index=False)
    logger.info("Saved pressure validation table to %s", val_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_pressure_pipeline()
