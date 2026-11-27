"""Unit and integration tests for Venue-Par Architecture and Empirical Bayes Shrinkage.

Validates:
1. Training strictly on the 820 eligible completed matches.
2. Format-level priors (T20 / IPL vs T20I).
3. Empirical Bayes shrinkage properties across sample sizes.
4. Leave-One-Match-Out (LOO) data leakage prevention.
5. Realistic bounds and attachment to match state features.
6. Integrity of outputs/pressure/venue_par_summary.csv.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.superr_selector.venue_par import VenueParModel

PROCESSED_DIR = Path("data/processed")
OUTPUTS_DIR = Path("outputs/pressure")
RAW_DIR = Path("data/raw")

pytestmark = [pytest.mark.requires_processed_data, pytest.mark.requires_raw_data]


@pytest.fixture(scope="session")
def venue_par_data():
    """Load model and outputs."""
    m_path = PROCESSED_DIR / "matches_cleaned.csv"
    c_path = RAW_DIR / "competitions.csv"
    if not m_path.exists() or not c_path.exists():
        pytest.skip(
            "Requires 'data/processed/matches_cleaned.csv' and 'data/raw/competitions.csv' "
            "(excluded from Git repository). "
            "To generate, run the Phase 2 pipeline with authorized raw competition data."
        )
    matches = pd.read_csv(m_path)
    comps = pd.read_csv(c_path)
    summary = pd.read_csv(OUTPUTS_DIR / "venue_par_summary.csv")
    state = pd.read_csv(PROCESSED_DIR / "match_state_features.csv", low_memory=False)

    model = VenueParModel(shrinkage_k=5.0)
    model.fit(matches, comps)

    return {
        "matches": matches,
        "comps": comps,
        "summary": summary,
        "state": state,
        "model": model,
    }


def test_venue_par_training_eligible_set(venue_par_data):
    """Verify that model fits exclusively on the 820 eligible matches."""
    model = venue_par_data["model"]
    assert len(model.eligible_matches_) == 820
    assert (model.eligible_matches_["is_venue_par_eligible"] == True).all()

    # Format counts: 388 T20 (358 IPL + 30 Emerging), 432 T20I
    assert model.format_counts_["T20"] == 388
    assert model.format_counts_["T20I"] == 432


def test_format_priors_values(venue_par_data):
    """Verify format-level prior means."""
    model = venue_par_data["model"]

    # T20 prior ~ 174.94
    assert 174.0 <= model.format_priors_["T20"] <= 176.0

    # T20I prior ~ 162.26
    assert 161.5 <= model.format_priors_["T20I"] <= 163.5

    # T20 scoring is significantly higher than T20I
    assert model.format_priors_["T20"] > model.format_priors_["T20I"]


def test_empirical_bayes_shrinkage_behavior(venue_par_data):
    """Verify James-Stein shrinkage: weight scales with sample size."""
    summary = venue_par_data["summary"]

    assert len(summary) == 111

    # Venues with n=1 must have weight = 1 / (1 + 5) = 0.1667
    n1 = summary[summary["matches_count"] == 1]
    assert len(n1) > 0
    np.testing.assert_allclose(n1["shrinkage_weight"].values, 1.0 / 6.0, rtol=1e-4)

    # Large venues (n >= 30) must have weight > 0.85
    large = summary[summary["matches_count"] >= 30]
    assert len(large) > 0
    assert (large["shrinkage_weight"] >= 30.0 / 35.0).all()

    # Shrunk runs must always be between raw mean and format prior
    for _, r in summary.iterrows():
        raw_m = r["raw_mean_runs"]
        prior_m = r["format_prior_mean"]
        shrunk_m = r["shrunk_par_runs"]
        min_b = min(raw_m, prior_m)
        max_b = max(raw_m, prior_m)
        assert min_b - 1e-4 <= shrunk_m <= max_b + 1e-4


def test_leave_one_out_leakage_prevention(venue_par_data):
    """Verify that Leave-One-Out venue par prevents single-match outcome leakage."""
    model = venue_par_data["model"]
    matches = venue_par_data["matches"]

    loo_df = model.compute_leave_one_out_par(matches)

    # Pick an eligible match with an extreme first-innings score (e.g. >= 240 runs)
    high_score_match = matches[(matches["is_venue_par_eligible"] == True) & (matches["inn1_actual_runs"] >= 240)].iloc[0]
    mid = high_score_match["match_id"]
    vid = high_score_match["venue_id"]
    fmt = "T20" if high_score_match["comp_id"] in {1358, 1715, 2193, 2725, 3298} else "T20I"

    # Full model prediction (including this match)
    full_runs, _ = model.predict_venue_par(fmt, vid)

    # LOO prediction (excluding this match)
    loo_runs = loo_df.loc[loo_df["match_id"] == mid, "venue_par_runs"].values[0]

    # When a 240+ score is removed, the LOO par MUST be strictly lower than the full par!
    assert loo_runs < full_runs, f"Expected LOO {loo_runs} < Full {full_runs} for extreme high score"


def test_venue_par_features_in_match_state(venue_par_data):
    """Verify realistic venue par runs and RPO populated in match state features."""
    state = venue_par_data["state"]

    assert "venue_par_runs" in state.columns
    assert "venue_par_rpo" in state.columns

    # Must be non-null for all 193,988 rows
    assert state["venue_par_runs"].notna().all()
    assert state["venue_par_rpo"].notna().all()

    # RPO == Runs / 20
    np.testing.assert_allclose(state["venue_par_rpo"].values, state["venue_par_runs"].values / 20.0, rtol=1e-5)

    # Realistic bounds across professional cricket venues
    assert (state["venue_par_runs"] >= 135.0).all()
    assert (state["venue_par_runs"] <= 215.0).all()
    assert (state["venue_par_rpo"] >= 6.75).all()
    assert (state["venue_par_rpo"] <= 10.75).all()
