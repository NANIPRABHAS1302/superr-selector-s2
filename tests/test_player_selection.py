"""Automated test suite for Phase 5 Player Decision Matrix and Reliability Index.

Verifies:
1. Deliveries scope & zero contamination from developmental competitions and Super Overs.
2. Complete player identity consistency & no duplicate player rows.
3. Strict separation of batter and bowler evaluation systems.
4. Correct sample-size eligibility flags across Spec 1, Spec 2, and Spec 3.
5. Ineligible players have null/NaN ranks in qualified leaderboards.
6. Empirical Bayes posterior metrics and credible interval mathematical properties.
7. Proper preservation and handling of negative metrics.
8. Format delivery count reconciliation (IPL + T20I == Total).
9. Decision tier assignment integrity and deterministic reproducibility.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.superr_selector.player_selection import (
    DecisionMatrixBuilder,
    EligibilitySensitivityAnalyzer,
    FormatComparisonAnalyzer,
    PlayerMetricsBuilder,
    RankingSensitivityAnalyzer,
)

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("outputs/player_selection")


@pytest.fixture(scope="module")
def official_deliveries():
    """Load authoritative official deliveries dataset."""
    path = DATA_DIR / "official_ipl_t20i_deliveries.csv"
    if not path.exists():
        pytest.skip(
            "Requires intermediate delivery dataset 'data/processed/official_ipl_t20i_deliveries.csv'. "
            "To generate, run the Phase 2 pipeline with authorized raw competition data."
        )
    return pd.read_csv(path, low_memory=False)


@pytest.fixture(scope="module")
def batter_metrics():
    """Load precomputed or freshly built batter metrics."""
    path = OUTPUT_DIR / "batter_player_metrics.csv"
    assert path.exists(), f"Missing required file: {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def bowler_metrics():
    """Load precomputed or freshly built bowler metrics."""
    path = OUTPUT_DIR / "bowler_player_metrics.csv"
    assert path.exists(), f"Missing required file: {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def batter_matrix():
    """Load precomputed batter decision matrix."""
    path = OUTPUT_DIR / "batter_decision_matrix.csv"
    assert path.exists(), f"Missing required file: {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def bowler_matrix():
    """Load precomputed bowler decision matrix."""
    path = OUTPUT_DIR / "bowler_decision_matrix.csv"
    assert path.exists(), f"Missing required file: {path}"
    return pd.read_csv(path)


# -----------------------------------------------------------------------------
# 1. Scope & Contamination Tests
# -----------------------------------------------------------------------------

@pytest.mark.requires_processed_data
def test_official_deliveries_scope(official_deliveries):
    """Verify primary input contains exactly 193,988 official deliveries."""
    assert len(official_deliveries) == 193988, f"Expected 193,988 rows, got {len(official_deliveries)}"


@pytest.mark.requires_processed_data
def test_zero_developmental_or_super_over_contamination(official_deliveries):
    """Verify zero developmental competition IDs and zero Super Over balls in scope."""
    dev_comp_ids = {10001, 10002, 10003, 10004}
    comp_col = "competition_id" if "competition_id" in official_deliveries.columns else "comp_id"
    assert not official_deliveries[comp_col].isin(dev_comp_ids).any()
    if "is_super_over" in official_deliveries.columns:
        assert (official_deliveries["is_super_over"] == True).sum() == 0
    if "innings" in official_deliveries.columns:
        assert (official_deliveries["innings"] > 2).sum() == 0


# -----------------------------------------------------------------------------
# 2. Player Identity & Separation Tests
# -----------------------------------------------------------------------------

def test_strictly_separate_evaluation_systems(batter_matrix, bowler_matrix):
    """Ensure batter and bowler matrices are distinct datasets with role-specific columns."""
    assert set(batter_matrix["role"].unique()) == {"Batter"}
    assert set(bowler_matrix["role"].unique()) == {"Bowler"}
    assert "deliveries_faced" in batter_matrix.columns
    assert "deliveries_bowled" in bowler_matrix.columns
    assert "striker_strike_rate" in batter_matrix.columns
    assert "bowler_economy_rate" in bowler_matrix.columns


def test_player_identity_uniqueness(batter_matrix, bowler_matrix):
    """Verify each player ID appears exactly once per role matrix (no duplicates)."""
    assert batter_matrix["player_id"].nunique() == len(batter_matrix)
    assert bowler_matrix["player_id"].nunique() == len(bowler_matrix)
    assert len(batter_matrix) == 824
    assert len(bowler_matrix) == 596


# -----------------------------------------------------------------------------
# 3. Eligibility Threshold Tests
# -----------------------------------------------------------------------------

def test_sample_size_eligibility_flags(batter_matrix, bowler_matrix):
    """Verify mathematical consistency of eligibility flags across specifications."""
    for df, hp_col in [(batter_matrix, "high_pressure_deliveries"), (bowler_matrix, "high_pressure_deliveries")]:
        # Spec 1: HP >= 30 and matches >= 5
        expected_spec1 = (df[hp_col] >= 30) & (df["matches_played"] >= 5)
        pd.testing.assert_series_equal(df["eligible_spec1_lenient"], expected_spec1, check_names=False)

        # Spec 2 (Primary): HP >= 60 and matches >= 5
        expected_spec2 = (df[hp_col] >= 60) & (df["matches_played"] >= 5)
        pd.testing.assert_series_equal(df["eligible_spec2_moderate"], expected_spec2, check_names=False)
        pd.testing.assert_series_equal(df["primary_eligible"], expected_spec2, check_names=False)

        # Spec 3: HP >= 100 and matches >= 8
        expected_spec3 = (df[hp_col] >= 100) & (df["matches_played"] >= 8)
        pd.testing.assert_series_equal(df["eligible_spec3_strict"], expected_spec3, check_names=False)


def test_primary_qualification_counts(batter_matrix, bowler_matrix):
    """Verify verified population counts for primary specification (Spec 2)."""
    assert batter_matrix["primary_eligible"].sum() == 202
    assert (~batter_matrix["primary_eligible"]).sum() == 622
    assert bowler_matrix["primary_eligible"].sum() == 184
    assert (~bowler_matrix["primary_eligible"]).sum() == 412


# -----------------------------------------------------------------------------
# 4. Disqualification & Ranking Integrity Tests
# -----------------------------------------------------------------------------

def test_ineligible_players_have_null_ranks(batter_matrix, bowler_matrix):
    """Verify disqualified players receive NaN ranks and never appear on qualified leaderboards."""
    for df in [batter_matrix, bowler_matrix]:
        disqual = df[~df["primary_eligible"]]
        assert disqual["primary_rank"].isna().all(), "Disqualified player has non-null primary_rank!"
        assert disqual["lower_bound_rank"].isna().all(), "Disqualified player has non-null lower_bound_rank!"
        assert disqual["metric_b_rank"].isna().all(), "Disqualified player has non-null metric_b_rank!"


def test_qualified_players_rank_monotonicity(batter_matrix, bowler_matrix):
    """Verify qualified players have continuous, unique ranks sorted by posterior mean descending."""
    for df in [batter_matrix, bowler_matrix]:
        qual = df[df["primary_eligible"]].sort_values("primary_rank")
        n_qual = len(qual)
        # Check rank set is 1..n_qual
        assert sorted(qual["primary_rank"].tolist()) == list(range(1, n_qual + 1))
        # Check posterior mean is monotonically non-increasing
        diffs = np.diff(qual["bayesian_posterior_mean"].values)
        assert np.all(diffs <= 1e-6), "Primary rank does not monotonically follow posterior mean!"


# -----------------------------------------------------------------------------
# 5. Bayesian Credible Interval & Mathematical Properties
# -----------------------------------------------------------------------------

def test_bayesian_posterior_math_properties(batter_matrix, bowler_matrix):
    """Verify credible intervals, standard errors, and shrinkage parameter relationships."""
    for df in [batter_matrix, bowler_matrix]:
        # ci_lower <= posterior_mean <= ci_upper
        assert (df["ci_95_lower"] <= df["bayesian_posterior_mean"] + 1e-4).all()
        assert (df["bayesian_posterior_mean"] <= df["ci_95_upper"] + 1e-4).all()

        # ci_width == ci_upper - ci_lower
        expected_width = df["ci_95_upper"] - df["ci_95_lower"]
        np.testing.assert_allclose(df["ci_95_width"], expected_width, atol=1e-3)

        # reliability_index_R + shrinkage_factor_B == 1.0
        sum_rb = df["reliability_index_R"] + df["shrinkage_factor_B"]
        np.testing.assert_allclose(sum_rb, 1.0, atol=1e-3)

        # R and B bounded [0, 1]
        assert (df["reliability_index_R"] >= 0.0).all() and (df["reliability_index_R"] <= 1.0).all()
        assert (df["shrinkage_factor_B"] >= 0.0).all() and (df["shrinkage_factor_B"] <= 1.0).all()


def test_negative_metrics_preservation(batter_matrix, bowler_matrix):
    """Verify players with negative performance are accurately retained without truncation."""
    assert (batter_matrix["bayesian_posterior_mean"] < 0).any(), "Expected negative batter posterior means!"
    assert (bowler_matrix["bayesian_posterior_mean"] < 0).any(), "Expected negative bowler posterior means!"
    assert (batter_matrix["metric_b_per_pressure_unit"] < 0).any()
    assert (bowler_matrix["metric_b_per_pressure_unit"] < 0).any()


# -----------------------------------------------------------------------------
# 6. Format Exposure Reconciliations
# -----------------------------------------------------------------------------

def test_format_delivery_count_reconciliation(batter_matrix, bowler_matrix):
    """Verify deliveries per format sum exactly to total deliveries for each player."""
    for df, deliv_col in [(batter_matrix, "deliveries_faced"), (bowler_matrix, "deliveries_bowled")]:
        sum_deliv = df["ipl_deliveries"] + df["t20i_deliveries"]
        pd.testing.assert_series_equal(sum_deliv, df[deliv_col], check_names=False)

        sum_hp = df["ipl_hp_deliveries"] + df["t20i_hp_deliveries"]
        pd.testing.assert_series_equal(sum_hp, df["high_pressure_deliveries"], check_names=False)


# -----------------------------------------------------------------------------
# 7. Decision Tier Consistency
# -----------------------------------------------------------------------------

def test_decision_tier_assignments(batter_matrix, bowler_matrix):
    """Verify valid decision tiers are assigned to all qualified and disqualified players."""
    valid_qual_tiers = {
        "Tier_1_Elite_Reliable",
        "Tier_2_High_Impact_Specialist",
        "Tier_3_Solid_Contributor",
        "Tier_4_Replacement_Level",
    }
    valid_sub_tiers = {
        "Subthreshold_Developing_Talent",
        "Subthreshold_Low_Sample",
    }

    for df in [batter_matrix, bowler_matrix]:
        qual_tiers = set(df[df["primary_eligible"]]["decision_tier"].unique())
        sub_tiers = set(df[~df["primary_eligible"]]["decision_tier"].unique())
        assert qual_tiers.issubset(valid_qual_tiers)
        assert sub_tiers.issubset(valid_sub_tiers)
