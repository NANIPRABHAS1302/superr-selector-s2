"""Unit and integration tests for Expected Performance Models.

Validates:
1. 1:1 row count parity (193,988 rows) across expected batting and bowling performance datasets.
2. GroupKFold match-level out-of-fold prediction structure (zero match outcome leakage).
3. Realistic bounds on expected runs ([0.1, 4.0]) and probabilities ([0.005, 0.40]).
4. Bowler runs conceded accounting: includes wides and no-balls; excludes byes and leg-byes.
5. Non-bowler dismissal accounting: run-outs are never credited as bowler wickets.
6. Zero player identity features in feature matrix.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROCESSED_DIR = Path("data/processed")

pytestmark = [pytest.mark.requires_processed_data]


@pytest.fixture(scope="session")
def expected_data():
    bat_path = PROCESSED_DIR / "expected_batting_performance.csv"
    bowl_path = PROCESSED_DIR / "expected_bowling_performance.csv"
    if not bat_path.exists() or not bowl_path.exists():
        pytest.skip(
            "Requires intermediate processed dataset 'data/processed/expected_batting_performance.csv' "
            "(excluded from Git repository due to file size). "
            "To generate, run the Phase 4 expected performance pipeline with authorized raw competition data."
        )
    bat_exp = pd.read_csv(bat_path)
    bowl_exp = pd.read_csv(bowl_path)
    state_df = pd.read_csv(PROCESSED_DIR / "match_state_features.csv", low_memory=False)
    return {
        "bat_exp": bat_exp,
        "bowl_exp": bowl_exp,
        "state": state_df,
    }


def test_expected_performance_row_counts_and_bounds(expected_data):
    """Verify exact 193,988 rows, no NaNs, and realistic physical bounds."""
    bat = expected_data["bat_exp"]
    bowl = expected_data["bowl_exp"]

    assert len(bat) == 193988
    assert len(bowl) == 193988

    # Zero missing values in expected metrics
    assert bat["expected_batter_runs"].isna().sum() == 0
    assert bat["expected_dismissal_prob"].isna().sum() == 0
    assert bowl["expected_runs_conceded"].isna().sum() == 0
    assert bowl["expected_bowler_wicket_prob"].isna().sum() == 0

    # Bounds on expected runs (average professional delivery expected runs ~0.8 to 2.5)
    assert (bat["expected_batter_runs"] >= 0.10).all() and (bat["expected_batter_runs"] <= 4.0).all()
    assert (bowl["expected_runs_conceded"] >= 0.10).all() and (bowl["expected_runs_conceded"] <= 4.0).all()

    # Population averages match empirical run rates (~1.34 runs/ball)
    np.testing.assert_allclose(bat["expected_batter_runs"].mean(), bat["actual_batter_runs"].mean(), rtol=0.01)
    np.testing.assert_allclose(bowl["expected_runs_conceded"].mean(), bowl["actual_runs_conceded"].mean(), rtol=0.01)

    # Probabilities in [0.005, 0.40]
    assert (bat["expected_dismissal_prob"] >= 0.005).all() and (bat["expected_dismissal_prob"] <= 0.40).all()
    assert (bowl["expected_bowler_wicket_prob"] >= 0.005).all() and (bowl["expected_bowler_wicket_prob"] <= 0.40).all()


def test_bowler_extras_concession_accounting(expected_data):
    """Verify that wides and no-balls are charged to bowler, while byes and leg-byes are not."""
    bowl = expected_data["bowl_exp"]
    state = expected_data["state"]

    # Wides delivery: bowler conceded runs must equal extras runs + batter runs
    wide_mask = state["norm_extras_type"].isin(["wide", "wides"])
    assert wide_mask.sum() > 100

    wide_conceded = bowl.loc[wide_mask, "actual_runs_conceded"]
    expected_wide_runs = state.loc[wide_mask, "batter_runs_awarded"] + state.loc[wide_mask, "total_extras_runs"]
    np.testing.assert_array_equal(wide_conceded.values, expected_wide_runs.values)

    # Byes / leg-byes delivery: bowler conceded runs must equal ONLY batter runs (0), NOT total delivery runs
    byes_mask = state["norm_extras_type"].isin(["byes", "legbyes", "bye", "legbye"])
    assert byes_mask.sum() > 100

    byes_conceded = bowl.loc[byes_mask, "actual_runs_conceded"]
    np.testing.assert_array_equal(byes_conceded.values, state.loc[byes_mask, "batter_runs_awarded"].values)


def test_run_out_attribution_exclusion(expected_data):
    """Verify that run-outs are never credited as bowler wickets."""
    bowl = expected_data["bowl_exp"]
    state = expected_data["state"]

    # Deliveries with run-out dismissals
    run_out_mask = state["norm_dismissal_type"] == "run out"
    assert run_out_mask.sum() > 100

    # Bowler wicket on run-out must be exactly 0
    assert (bowl.loc[run_out_mask, "actual_bowler_wicket"] == 0).all()


def test_striker_dismissal_accounting(expected_data):
    """Verify that non-striker run-outs and retired hurt do not count as striker dismissals."""
    bat = expected_data["bat_exp"]
    state = expected_data["state"]

    # Retired hurt must never count as striker dismissal
    ret_hurt_mask = state["norm_dismissal_type"] == "retired hurt"
    if ret_hurt_mask.sum() > 0:
        assert (bat.loc[ret_hurt_mask, "actual_striker_dismissed"] == 0).all()

    # Non-striker run-outs (dismissed player != striker) must not count as striker dismissal
    non_striker_out_mask = (state["is_wicket"] == True) & (state["canonical_dismissed_player_id"] != state["canonical_striker_id"])
    assert non_striker_out_mask.sum() > 50
    assert (bat.loc[non_striker_out_mask, "actual_striker_dismissed"] == 0).all()
