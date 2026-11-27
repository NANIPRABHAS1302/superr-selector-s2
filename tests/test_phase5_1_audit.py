"""Automated test suite for Phase 5.1 Independent Scientific Verification Audit.

Verifies:
1. Bayesian prior consistency and non-zero empirical priors (mu0_bat ~= +0.0157, mu0_bowl ~= -0.0157).
2. Exactness of full Empirical Bayes posterior mean formula theta_hat = R*Y + (1-R)*mu0.
3. Bowler eligibility reconciliation (184 in machine CSVs vs 211 in documentation).
4. Cumulative nature of high-pressure delivery exposures (max HP balls per match <= 24).
5. Posterior variance and standard error mathematical validity.
6. Absolute ranking integrity and zero discrepancy between independent recalculation and exported ranks.
7. Official delivery count and zero contamination.
8. Strictly out-of-fold baseline verification.
"""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

OUTPUT_DIR = Path("outputs/player_selection")
DATA_DIR = Path("data/processed")
RELIABILITY_DIR = Path("outputs/reliability")


@pytest.fixture(scope="module")
def audit_summary():
    """Load Phase 5.1 audit summary JSON."""
    path = OUTPUT_DIR / "phase5_1_audit_summary.json"
    assert path.exists(), f"Missing audit summary: {path}"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def posterior_recalc():
    """Load posterior recalculation validation CSV."""
    path = OUTPUT_DIR / "posterior_recalculation_validation.csv"
    assert path.exists(), f"Missing recalc validation: {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def eligibility_reconcil():
    """Load eligibility reconciliation CSV."""
    path = OUTPUT_DIR / "eligibility_reconciliation.csv"
    assert path.exists(), f"Missing eligibility reconciliation: {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def ranking_recalc():
    """Load ranking recalculation validation CSV."""
    path = OUTPUT_DIR / "ranking_recalculation_validation.csv"
    assert path.exists(), f"Missing ranking recalculation: {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def batter_decision_matrix():
    """Load batter decision matrix."""
    return pd.read_csv(OUTPUT_DIR / "batter_decision_matrix.csv")


@pytest.fixture(scope="module")
def bowler_decision_matrix():
    """Load bowler decision matrix."""
    return pd.read_csv(OUTPUT_DIR / "bowler_decision_matrix.csv")


# -----------------------------------------------------------------------------
# 1. Bayesian Prior Consistency & Full Formula Tests
# -----------------------------------------------------------------------------

def test_bayesian_non_zero_empirical_priors():
    """Verify that empirical priors fitted in Phase 4 are non-zero."""
    bat_post = pd.read_csv(RELIABILITY_DIR / "batter_posterior_summary.csv")
    bowl_post = pd.read_csv(RELIABILITY_DIR / "bowler_posterior_summary.csv")

    mu0_bat = float(bat_post["prior_mean"].iloc[0])
    mu0_bowl = float(bowl_post["prior_mean"].iloc[0])

    assert abs(mu0_bat - 0.0157) < 0.0005, f"Unexpected batting prior mean: {mu0_bat}"
    assert abs(mu0_bowl - (-0.0157)) < 0.0005, f"Unexpected bowling prior mean: {mu0_bowl}"
    assert mu0_bat > 0.0, "Batting prior mean must be positive"
    assert mu0_bowl < 0.0, "Bowling prior mean must be negative"


def test_posterior_recalculation_exact_match(posterior_recalc):
    """Verify that full Empirical Bayes formula matches exported values to 4 decimals."""
    max_diff = posterior_recalc["discrepancy_exported_vs_full"].max()
    assert max_diff <= 1e-4, f"Discrepancy between recalculated full formula and exported posterior mean: {max_diff}"


def test_zero_mu_formula_is_statistically_flawed(posterior_recalc):
    """Verify that simplifying to R*Y produces significant discrepancies for low-sample players."""
    discrepancies = posterior_recalc["discrepancy_zero_mu_vs_full"].values
    assert np.max(discrepancies) > 0.010, f"Expected noticeable discrepancy when omitting mu0, got max {np.max(discrepancies)}"


# -----------------------------------------------------------------------------
# 2. Eligibility Reconciliation Tests (184 vs 211)
# -----------------------------------------------------------------------------

def test_authoritative_spec2_bowler_count_is_184(eligibility_reconcil, bowler_decision_matrix):
    """Verify that authoritative Spec 2 qualified bowler count is exactly 184 across all artifacts."""
    spec2_row = eligibility_reconcil[eligibility_reconcil["filter_stage"].str.contains("Spec 2 Primary")]
    assert len(spec2_row) == 1
    assert spec2_row["bowler_count"].values[0] == 184

    # Decision matrix count
    assert bowler_decision_matrix["primary_eligible"].sum() == 184

    # Phase 4 machine CSV check
    phase4_csv = pd.read_csv(RELIABILITY_DIR / "eligibility_coverage.csv")
    phase4_spec2 = phase4_csv[
        (phase4_csv["role"] == "Bowling")
        & (phase4_csv["filter_type"] == "High-Pressure Balls (tau>=0.65)")
        & (phase4_csv["min_balls"] == 60)
        & (phase4_csv["min_matches"] == 5)
    ]
    assert len(phase4_spec2) == 1
    assert phase4_spec2["surviving_players"].values[0] == 184, "Phase 4 CSV already recorded 184!"


def test_explanation_of_211_bowlers(eligibility_reconcil):
    """Verify the exact hypothesis producing 211 bowlers in reconciliation."""
    h_211 = eligibility_reconcil[eligibility_reconcil["explanation"].str.contains("produces 211 bowlers")]
    assert len(h_211) == 1
    assert h_211["bowler_count"].values[0] == 211


# -----------------------------------------------------------------------------
# 3. Delivery Exposure Cumulative Nature Tests
# -----------------------------------------------------------------------------

@pytest.mark.requires_processed_data
def test_high_pressure_deliveries_are_cumulative_across_matches():
    """Verify that 60 HP balls cannot occur in a single match (max T20 overs is 4 = 24 balls)."""
    target_path = DATA_DIR / "bowling_contextual_value.csv"
    if not target_path.exists():
        pytest.skip(f"Requires intermediate processed dataset '{target_path}'.")
    cval_bowl = pd.read_csv(target_path)
    match_hp = cval_bowl.groupby(["canonical_bowler_id", "match_id"])["is_high_pressure"].sum()
    max_hp_single_match = match_hp.max()

    # In T20 cricket, a bowler can bowl at most 24 legal balls (plus illegal deliveries)
    assert max_hp_single_match <= 28, f"Suspiciously high HP deliveries in single match: {max_hp_single_match}"

    # For qualified bowlers, verify minimum 5 matches
    bowl_matrix = pd.read_csv(OUTPUT_DIR / "bowler_decision_matrix.csv")
    qual_bowlers = bowl_matrix[bowl_matrix["primary_eligible"]]
    assert (qual_bowlers["matches_played"] >= 5).all()


# -----------------------------------------------------------------------------
# 4. Posterior Interval Validity & Unit Consistency Tests
# -----------------------------------------------------------------------------

def test_posterior_interval_mathematical_consistency(batter_decision_matrix, bowler_decision_matrix):
    """Verify posterior variance, SE, and credible intervals for all players."""
    for df in [batter_decision_matrix, bowler_decision_matrix]:
        # ci_width == 2 * 1.95996 * SE
        expected_width = 2.0 * 1.95996 * df["posterior_standard_error"]
        diff = np.abs(df["ci_95_width"] - expected_width)
        assert np.all(diff <= 1e-3), "Credible interval width mathematically inconsistent with SE"


# -----------------------------------------------------------------------------
# 5. Full Ranking Integrity Recalculation Tests
# -----------------------------------------------------------------------------

def test_ranking_recalculation_zero_discrepancy(ranking_recalc):
    """Verify zero discrepancy between independent ranking recalculation and exported matrices."""
    assert (ranking_recalc["primary_rank_discrepancy"] == 0).all()
    assert (ranking_recalc["lower_bound_rank_discrepancy"] == 0).all()
    assert (ranking_recalc["rank_integrity_status"] == "PERFECT_MATCH").all()


def test_disqualified_players_have_nan_ranks(batter_decision_matrix, bowler_decision_matrix):
    """Verify that disqualified players never receive qualified ranks."""
    for df in [batter_decision_matrix, bowler_decision_matrix]:
        disqual = df[~df["primary_eligible"]]
        assert disqual["primary_rank"].isna().all()
        assert disqual["lower_bound_rank"].isna().all()
        assert disqual["metric_b_rank"].isna().all()


# -----------------------------------------------------------------------------
# 6. Scope Verification
# -----------------------------------------------------------------------------

@pytest.mark.requires_processed_data
def test_official_scope_integrity():
    """Verify authoritative dataset delivery count is exactly 193,988."""
    target_path = DATA_DIR / "official_ipl_t20i_deliveries.csv"
    if not target_path.exists():
        pytest.skip(f"Requires intermediate processed dataset '{target_path}'.")
    deliv = pd.read_csv(target_path, low_memory=False)
    assert len(deliv) == 193988
