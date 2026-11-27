"""Unit and integration tests for Match-State Reconstruction Engine.

Validates:
1. Exact delivery row count (193,988 rows).
2. Legal vs illegal delivery accounting (balls remaining invariant on illegal deliveries).
3. Score and wicket accumulation consistency.
4. Target calculation (Innings 1 vs Innings 2).
5. Required runs and Required Run Rate (RRR) physics.
6. All-out innings handling.
7. 119-ball short-over innings handling (Matches 14130, 14164).
8. Unresolved DLS matches explicitly flagged with null targets.
9. Match phase partitioning.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.superr_selector.match_state import UNRESOLVED_DLS_MATCH_IDS

PROCESSED_DIR = Path("data/processed")

pytestmark = [pytest.mark.requires_processed_data]


@pytest.fixture(scope="session")
def match_state_data():
    """Load reconstructed match state features."""
    state_path = PROCESSED_DIR / "match_state_features.csv"
    matches_path = PROCESSED_DIR / "matches_cleaned.csv"
    if not state_path.exists() or not matches_path.exists():
        pytest.skip(
            "Requires intermediate processed dataset 'data/processed/match_state_features.csv' "
            "(excluded from Git repository due to file size). "
            "To generate, run the Phase 2 ETL pipeline with authorized raw competition data."
        )
    state_df = pd.read_csv(state_path, low_memory=False)
    matches_df = pd.read_csv(matches_path)
    return {
        "state": state_df,
        "matches": matches_df,
    }


def test_match_state_row_count_and_columns(match_state_data):
    """Verify exact 1:1 row count parity with official deliveries."""
    df = match_state_data["state"]
    assert len(df) == 193988

    required_cols = [
        "match_id",
        "innings",
        "overid",
        "over_ball_num",
        "total_innings_score_before",
        "total_innings_score_after",
        "wickets_before",
        "wickets_after",
        "legal_balls_bowled_before",
        "legal_balls_bowled_after",
        "legal_balls_remaining_before",
        "legal_balls_remaining_after",
        "actual_innings_legal_ball_limit",
        "current_run_rate_before",
        "target",
        "required_runs_before",
        "required_run_rate_before",
        "wickets_in_hand_before",
        "innings_phase",
        "is_dls_unresolved",
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing required match state column: {col}"


def test_legal_and_illegal_balls_physics(match_state_data):
    """Verify that illegal balls do not advance legal_balls_bowled or consume balls remaining."""
    df = match_state_data["state"]

    # On legal deliveries: legal_balls_bowled_after == legal_balls_bowled_before + 1
    legal_mask = df["is_legal_delivery"] == True
    assert (df.loc[legal_mask, "legal_balls_bowled_after"] == df.loc[legal_mask, "legal_balls_bowled_before"] + 1).all()

    # On illegal deliveries (wides/noballs): legal_balls_bowled_after == legal_balls_bowled_before
    illegal_mask = df["is_legal_delivery"] == False
    assert (df.loc[illegal_mask, "legal_balls_bowled_after"] == df.loc[illegal_mask, "legal_balls_bowled_before"]).all()

    # On illegal deliveries, legal balls remaining before delivery is unaffected
    resolved_mask = illegal_mask & df["legal_balls_remaining_before"].notna()
    assert (df.loc[resolved_mask, "legal_balls_remaining_after"] == df.loc[resolved_mask, "legal_balls_remaining_before"]).all()


def test_score_and_wicket_accumulation(match_state_data):
    """Verify cumulative score and wicket progressions."""
    df = match_state_data["state"]

    # Score before starts at 0 for every match innings
    first_balls = df.groupby(["match_id", "innings"]).head(1)
    assert (first_balls["total_innings_score_before"] == 0).all()
    assert (first_balls["wickets_before"] == 0).all()
    assert (first_balls["legal_balls_bowled_before"] == 0).all()

    # Score after == score before + total delivery runs
    assert (df["total_innings_score_after"] == df["total_innings_score_before"] + df["total_delivery_runs"]).all()

    # Wickets after == wickets before + is_wicket
    assert (df["wickets_after"] == df["wickets_before"] + df["is_wicket"].astype(int)).all()

    # Wickets in hand == 10 - wickets before
    assert (df["wickets_in_hand_before"] == np.maximum(0, 10 - df["wickets_before"])).all()


def test_target_and_rrr_chase_mechanics(match_state_data):
    """Verify target and RRR behavior in Innings 1 vs Innings 2."""
    df = match_state_data["state"]

    inn1 = df[df["innings"] == 1]
    inn2 = df[df["innings"] == 2]

    # Innings 1: Target, Required Runs, and RRR must be NaN
    assert inn1["target"].isna().all()
    assert inn1["required_runs_before"].isna().all()
    assert inn1["required_run_rate_before"].isna().all()

    # Innings 2: Target must be non-null for all resolved matches
    resolved_inn2 = inn2[~inn2["is_dls_unresolved"]]
    assert resolved_inn2["target"].notna().all()
    assert (resolved_inn2["target"] > 0).all()

    # Required runs == max(0, target - score before)
    expected_req_runs = np.maximum(0, resolved_inn2["target"] - resolved_inn2["total_innings_score_before"])
    assert (resolved_inn2["required_runs_before"] == expected_req_runs).all()

    # RRR check on regular deliveries (balls remaining > 0)
    has_balls = resolved_inn2[resolved_inn2["legal_balls_remaining_before"] > 0]
    expected_rrr = has_balls["required_runs_before"] / (has_balls["legal_balls_remaining_before"] / 6.0)
    np.testing.assert_allclose(has_balls["required_run_rate_before"].values, expected_rrr.values, rtol=1e-5)


def test_unresolved_dls_handling(match_state_data):
    """Verify the 4 unresolved DLS matches are explicitly flagged with null targets."""
    df = match_state_data["state"]

    unresolved = df[df["match_id"].isin(UNRESOLVED_DLS_MATCH_IDS)]
    assert (unresolved["is_dls_unresolved"] == True).all()

    # Innings 2 targets for unresolved DLS must be null (no imputation)
    unresolved_inn2 = unresolved[unresolved["innings"] == 2]
    assert unresolved_inn2["target"].isna().all()
    assert unresolved_inn2["required_run_rate_before"].isna().all()
    assert unresolved_inn2["actual_innings_legal_ball_limit"].isna().all()


def test_short_over_119_ball_matches(match_state_data):
    """Verify IPL matches 14130 and 14164 with 5-ball Over 14."""
    df = match_state_data["state"]

    for mid in [14130, 14164]:
        sub = df[(df["match_id"] == mid) & (df["innings"] == 1)]
        leg = sub[sub["is_legal_delivery"] == True]
        assert len(leg) == 119
        assert sub["actual_innings_legal_ball_limit"].iloc[0] == 120
        # Final ball bowled has legal_balls_bowled_after == 119
        assert sub["legal_balls_bowled_after"].iloc[-1] == 119


def test_all_out_innings_handling(match_state_data):
    """Verify that all-out innings terminate at 10 wickets."""
    df = match_state_data["state"]

    # Filter all deliveries where is_wicket=True and wickets_after == 10
    final_wkts = df[df["wickets_after"] == 10]
    assert len(final_wkts) > 0

    # On the 10th wicket delivery:
    assert (final_wkts["wickets_before"] == 9).all()
    assert (final_wkts["wickets_in_hand_before"] == 1).all()
    assert (final_wkts["wickets_in_hand_after"] == 0).all()


def test_match_phase_partition(match_state_data):
    """Verify innings phase partitioning."""
    df = match_state_data["state"]

    pp = df[df["innings_phase"] == "Powerplay"]
    mid = df[df["innings_phase"] == "Middle"]
    death = df[df["innings_phase"] == "Death"]

    assert len(pp) + len(mid) + len(death) == len(df)
    assert (pp["overid"] <= 6).all()
    assert (mid["overid"] >= 7).all() and (mid["overid"] <= 15).all()
    assert (death["overid"] >= 16).all()
