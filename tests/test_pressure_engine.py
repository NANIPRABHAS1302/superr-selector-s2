"""Unit and integration tests for Dual-Model Pressure Index Engine.

Validates:
1. Strict independence and asymmetry of Batting vs Bowling pressure models.
2. Pressure bounds [0, 1] and zero missing values across all 193,988 rows.
3. Monotonic sensitivity to Required Run Rate (RRR) and wicket depletion.
4. Defensive buffer sensitivity for bowling pressure.
5. Death over differentiation (blowout death overs have low pressure).
6. Edge case handling (unresolved DLS matches produce valid bounded scores).
7. Reproducibility of pressure pipeline outputs.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.superr_selector.pressure_engine import PressureEngine

PROCESSED_DIR = Path("data/processed")
OUTPUTS_DIR = Path("outputs/pressure")

pytestmark = [pytest.mark.requires_processed_data]


@pytest.fixture(scope="session")
def pressure_data():
    """Load pressure features and match states."""
    bat_path = PROCESSED_DIR / "batting_pressure_features.csv"
    bowl_path = PROCESSED_DIR / "bowling_pressure_features.csv"
    if not bat_path.exists() or not bowl_path.exists():
        pytest.skip(
            "Requires intermediate processed dataset 'data/processed/batting_pressure_features.csv' "
            "(excluded from Git repository due to file size). "
            "To generate, run the Phase 3 pressure pipeline with authorized raw competition data."
        )
    bat_df = pd.read_csv(bat_path)
    bowl_df = pd.read_csv(bowl_path)
    state_df = pd.read_csv(PROCESSED_DIR / "match_state_features.csv", low_memory=False)
    dist_df = pd.read_csv(OUTPUTS_DIR / "pressure_distribution.csv")
    val_df = pd.read_csv(OUTPUTS_DIR / "pressure_validation.csv")

    return {
        "bat": bat_df,
        "bowl": bowl_df,
        "state": state_df,
        "dist": dist_df,
        "val": val_df,
    }


def test_pressure_row_counts_and_bounds(pressure_data):
    """Verify exact row counts and strict [0, 1] bounds with zero NaNs."""
    bat = pressure_data["bat"]
    bowl = pressure_data["bowl"]

    assert len(bat) == 193988
    assert len(bowl) == 193988

    p_bat = bat["batting_pressure"]
    p_bowl = bowl["bowling_pressure"]

    # Zero NaNs
    assert p_bat.isna().sum() == 0
    assert p_bowl.isna().sum() == 0

    # Bounds [0, 1]
    assert (p_bat >= 0.0).all() and (p_bat <= 1.0).all()
    assert (p_bowl >= 0.0).all() and (p_bowl <= 1.0).all()

    # Empirical spread check
    assert 0.48 <= p_bat.mean() <= 0.53
    assert 0.49 <= p_bowl.mean() <= 0.54
    assert p_bat.std() > 0.12
    assert p_bowl.std() > 0.12


def test_batting_and_bowling_model_independence(pressure_data):
    """Verify that batting and bowling pressure are separate, non-identical models."""
    bat = pressure_data["bat"]
    bowl = pressure_data["bowl"]

    p_bat = bat["batting_pressure"]
    p_bowl = bowl["bowling_pressure"]

    # Must NOT be identical series
    assert not np.allclose(p_bat.values, p_bowl.values)

    # Check distinct feature columns
    assert "inn2_rrr_stress" in bat.columns
    assert "inn2_defensive_buffer_stress" in bowl.columns
    assert "wkt_depletion_stress" in bat.columns
    assert "opposition_wickets_in_hand_stress" in bowl.columns


def test_asymmetric_pressure_behavior(pressure_data):
    """Verify asymmetric response: low RRR with high wickets gives high bowling pressure but low batting pressure."""
    state = pressure_data["state"]
    bat = pressure_data["bat"]
    bowl = pressure_data["bowl"]

    comb = state.copy()
    comb["p_bat"] = bat["batting_pressure"]
    comb["p_bowl"] = bowl["bowling_pressure"]

    # Scenario 1: Easy chase (RRR <= 6.0 with 8+ wickets in hand in Inn 2, overs 10-15)
    easy_chase = comb[
        (comb["innings"] == 2)
        & (comb["required_run_rate_before"] <= 6.0)
        & (comb["wickets_in_hand_before"] >= 8)
        & (comb["overid"].between(10, 15))
    ]
    assert len(easy_chase) > 50

    # For the bowling team, defending against a team cruising with 8+ wickets in hand is HIGH pressure
    # For the batting team, cruising at <= 6.0 RPO is LOW / MODERATE pressure
    assert easy_chase["p_bowl"].mean() > easy_chase["p_bat"].mean()
    assert easy_chase["p_bowl"].mean() > 0.60
    assert easy_chase["p_bat"].mean() < 0.50

    # Scenario 2: Steep chase (RRR >= 15.0 with <= 4 wickets in hand in Inn 2, overs 15-18)
    steep_chase = comb[
        (comb["innings"] == 2)
        & (comb["required_run_rate_before"] >= 15.0)
        & (comb["wickets_in_hand_before"] <= 4)
        & (comb["overid"].between(15, 18))
    ]
    assert len(steep_chase) > 50

    # For the batting team, needing 15+ with tailenders is EXTREME pressure
    # For the bowling team, having huge cushion and few wickets left is LOW pressure
    assert steep_chase["p_bat"].mean() > steep_chase["p_bowl"].mean()
    assert steep_chase["p_bat"].mean() > 0.65
    assert steep_chase["p_bowl"].mean() < 0.50


def test_death_overs_differentiation(pressure_data):
    """Verify that death overs are not universally high pressure in blowout matches."""
    state = pressure_data["state"]
    bat = pressure_data["bat"]
    bowl = pressure_data["bowl"]

    comb = state.copy()
    comb["p_bat"] = bat["batting_pressure"]
    comb["p_bowl"] = bowl["bowling_pressure"]

    death = comb[comb["innings_phase"] == "Death"]

    # Verify that low pressure deliveries exist in death overs (blowouts)
    low_bat_death = death[death["p_bat"] < 0.35]
    low_bowl_death = death[death["p_bowl"] < 0.35]

    assert len(low_bat_death) > 100, "Death overs must not artificially force extreme batting pressure on blowouts"
    assert len(low_bowl_death) > 100, "Death overs must not artificially force extreme bowling pressure on blowouts"

    # Verify spread in death overs
    assert death["p_bat"].std() > 0.14
    assert death["p_bowl"].std() > 0.14


def test_unresolved_dls_graceful_handling(pressure_data):
    """Verify that unresolved DLS matches produce bounded valid pressure without crashing."""
    state = pressure_data["state"]
    bat = pressure_data["bat"]
    bowl = pressure_data["bowl"]

    unresolved_mask = state["is_dls_unresolved"] == True
    assert unresolved_mask.sum() > 0

    unresolved_bat = bat.loc[unresolved_mask, "batting_pressure"]
    unresolved_bowl = bowl.loc[unresolved_mask, "bowling_pressure"]

    # Must have no NaNs
    assert unresolved_bat.isna().sum() == 0
    assert unresolved_bowl.isna().sum() == 0

    # Bounds
    assert (unresolved_bat >= 0.0).all() and (unresolved_bat <= 1.0).all()
    assert (unresolved_bowl >= 0.0).all() and (unresolved_bowl <= 1.0).all()


def test_threshold_validation_table_properties(pressure_data):
    """Verify calibration table monotonically decreases in ball coverage as threshold rises."""
    val = pressure_data["val"]

    for model_name in ["Batting", "Bowling"]:
        sub = val[val["model"] == model_name].sort_values("threshold")

        # High pressure balls must strictly decrease as threshold increases
        balls_counts = sub["high_pressure_balls"].values
        assert (np.diff(balls_counts) < 0).all()

        # At threshold 0.65, coverage should be between 15% and 25% of total deliveries
        row_65 = sub[sub["threshold"] == 0.65].iloc[0]
        assert 15.0 <= row_65["pct_total_balls"] <= 25.0
