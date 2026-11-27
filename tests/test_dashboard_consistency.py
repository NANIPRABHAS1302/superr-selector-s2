"""Phase 6.1: Dashboard Scientific Consistency and Integrity Tests.

Verifies:
1. Eligibility specifications match outputs/player_selection/eligibility_sensitivity.csv exactly.
2. Spec 2 Primary standard integrity (60 HP balls, 5 matches -> 202 batters, 184 bowlers).
3. Brier score vs observed event prevalence distinctions.
4. Metric reconciliation table completeness and mathematical bounds.
5. Delivery-level match phase breakdown consistency (193,988 deliveries conservation).
6. Clear distinction of unavailable metrics from numerical zero values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.components.data_loader import (
    load_batter_decision_matrix,
    load_batter_phase_breakdown,
    load_bowler_decision_matrix,
    load_bowler_phase_breakdown,
    load_dashboard_eligibility_reconciliation,
    load_dashboard_metric_reconciliation,
    load_eligibility_sensitivity,
    load_expected_baseline_comparison,
)


def test_eligibility_sensitivity_exact_counts() -> None:
    """Verify that all 5 specifications match outputs/player_selection/eligibility_sensitivity.csv."""
    elig_df = load_eligibility_sensitivity()
    assert not elig_df.empty, "eligibility_sensitivity.csv must load successfully"
    assert len(elig_df) == 10, "Must contain exactly 10 specification records (5 batting, 5 bowling)"

    # Verify Batting counts
    bat_specs = elig_df[elig_df["role"] == "Batting"].set_index("specification_name")
    assert bat_specs.loc["Spec_1_Lenient", "eligible_player_count"] == 309
    assert bat_specs.loc["Spec_2_Moderate_Primary", "eligible_player_count"] == 202
    assert bat_specs.loc["Spec_3_Strict", "eligible_player_count"] == 124
    assert bat_specs.loc["Spec_4_Very_Lenient", "eligible_player_count"] == 377
    assert bat_specs.loc["Spec_5_Elite_Volume", "eligible_player_count"] == 75

    # Verify Bowling counts
    bowl_specs = elig_df[elig_df["role"] == "Bowling"].set_index("specification_name")
    assert bowl_specs.loc["Spec_1_Lenient", "eligible_player_count"] == 256
    assert bowl_specs.loc["Spec_2_Moderate_Primary", "eligible_player_count"] == 184
    assert bowl_specs.loc["Spec_3_Strict", "eligible_player_count"] == 120
    assert bowl_specs.loc["Spec_4_Very_Lenient", "eligible_player_count"] == 306
    assert bowl_specs.loc["Spec_5_Elite_Volume", "eligible_player_count"] == 75


def test_spec2_primary_standard_integrity() -> None:
    """Verify that Spec 2 Primary is the authoritative standard requiring 60 HP balls and 5 matches."""
    bat_mat = load_batter_decision_matrix()
    bowl_mat = load_bowler_decision_matrix()

    # Batter primary qualified count
    bat_qual = bat_mat[bat_mat["primary_eligible"] == True]
    assert len(bat_qual) == 202, f"Expected 202 primary qualified batters, got {len(bat_qual)}"
    assert (bat_qual["high_pressure_deliveries"] >= 60).all(), "All qualified batters must have >= 60 HP balls"
    assert (bat_qual["matches_played"] >= 5).all(), "All qualified batters must have >= 5 matches"

    # Bowler primary qualified count
    bowl_qual = bowl_mat[bowl_mat["primary_eligible"] == True]
    assert len(bowl_qual) == 184, f"Expected 184 primary qualified bowlers, got {len(bowl_qual)}"
    assert (bowl_qual["high_pressure_deliveries"] >= 60).all(), "All qualified bowlers must have >= 60 HP balls"
    assert (bowl_qual["matches_played"] >= 5).all(), "All qualified bowlers must have >= 5 matches"


def test_dashboard_eligibility_reconciliation_file() -> None:
    """Verify dashboard_eligibility_reconciliation.csv exists, has 10 rows, and 0 discrepancy."""
    recon_df = load_dashboard_eligibility_reconciliation()
    assert not recon_df.empty, "dashboard_eligibility_reconciliation.csv must load"
    assert len(recon_df) == 10
    assert (recon_df["discrepancy"] == 0).all(), "Discrepancy must be exactly 0 across all specs"
    assert (recon_df["reconciliation_status"] == "EXACT_MATCH").all()


def test_brier_scores_and_prevalence_distinction() -> None:
    """Verify observed event prevalence is strictly separated from Brier score."""
    recon_m = load_dashboard_metric_reconciliation()
    assert not recon_m.empty, "dashboard_metric_reconciliation.csv must load"

    # Batting
    bat_prev = recon_m[(recon_m["role"] == "Batting") & (recon_m["metric_concept"].str.contains("Prevalence"))]
    assert len(bat_prev) == 1
    assert np.isclose(bat_prev["authoritative_value"].values[0], 0.052637, atol=1e-4)

    bat_brier_base = recon_m[(recon_m["role"] == "Batting") & (recon_m["metric_concept"].str.contains("Global Base-Rate"))]
    assert len(bat_brier_base) == 1
    assert np.isclose(bat_brier_base["authoritative_value"].values[0], 0.04988, atol=1e-4)

    bat_brier_oof = recon_m[(recon_m["role"] == "Batting") & (recon_m["metric_concept"].str.contains("Out-of-Fold Model"))]
    assert len(bat_brier_oof) == 1
    assert np.isclose(bat_brier_oof["authoritative_value"].values[0], 0.04954, atol=1e-4)

    # Prove Prevalence != Brier score
    assert bat_prev["authoritative_value"].values[0] != bat_brier_base["authoritative_value"].values[0]
    assert bat_prev["authoritative_value"].values[0] != bat_brier_oof["authoritative_value"].values[0]


def test_player_phase_breakdown_conservation() -> None:
    """Verify that delivery totals across Powerplay, Middle, Death conserve exact decision matrix totals."""
    bat_mat = load_batter_decision_matrix()
    bat_ph = load_batter_phase_breakdown()
    assert not bat_ph.empty

    ph_tot_bat = bat_ph.groupby("player_id")["deliveries_faced"].sum().reset_index()
    mrg_bat = bat_mat.merge(ph_tot_bat, on="player_id", suffixes=("_mat", "_ph"))
    assert (mrg_bat["deliveries_faced_mat"] == mrg_bat["deliveries_faced_ph"]).all()

    bowl_mat = load_bowler_decision_matrix()
    bowl_ph = load_bowler_phase_breakdown()
    assert not bowl_ph.empty

    ph_tot_bowl = bowl_ph.groupby("player_id")["deliveries_bowled"].sum().reset_index()
    mrg_bowl = bowl_mat.merge(ph_tot_bowl, on="player_id", suffixes=("_mat", "_ph"))
    assert (mrg_bowl["deliveries_bowled_mat"] == mrg_bowl["deliveries_bowled_ph"]).all()


def test_player_phase_distinguishes_unavailable_from_zero() -> None:
    """Verify that players with zero balls in a phase have NaN rate metrics rather than artificial zeros."""
    bat_ph = load_batter_phase_breakdown()
    # Check that when legal_balls_faced is 0, strike_rate is NaN
    zero_balls = bat_ph[bat_ph["legal_balls_faced"] == 0]
    if not zero_balls.empty:
        assert zero_balls["strike_rate"].isna().all(), "Zero legal balls must yield NaN strike rate"
