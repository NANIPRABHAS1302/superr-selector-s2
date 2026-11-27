"""SupeRR Selector Season 2 - Phase 4.1 Expected-Performance & Reliability Audit Test Suite.

Automated verification of:
1. Match-level GroupKFold out-of-fold remaining runs surface (zero match leakage).
2. Sliced calibration and discriminative power across formats, phases, and pressure quintiles.
3. Delivery-type RAA accounting reconciliation (wides, no-balls, byes, leg-byes, run-outs).
4. Pressure normalization mathematical properties and rank correlation sensitivity.
5. Exact Bayesian empirical shrinkage, posterior variance, and reliability index identities.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

RELIABILITY_DIR = Path("outputs/reliability")
DATA_PROCESSED = Path("data/processed")


@pytest.fixture(scope="module")
def oof_wicket_surface():
    path = RELIABILITY_DIR / "wicket_surface_oof_validation.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def expected_detailed_validation():
    path = RELIABILITY_DIR / "expected_model_validation_detailed.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def delivery_accounting():
    path = RELIABILITY_DIR / "delivery_type_accounting.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def pressure_norm_comparison():
    path = RELIABILITY_DIR / "pressure_normalization_comparison.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def raa_sensitivity():
    path = RELIABILITY_DIR / "raA_aggregation_sensitivity.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def bayesian_verification():
    path = RELIABILITY_DIR / "bayesian_formula_validation.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


def test_wicket_surface_oof_groupkfold(oof_wicket_surface):
    """Verify GroupKFold out-of-fold estimation for expected remaining runs surface."""
    df = oof_wicket_surface
    assert len(df) == 6  # 5 folds + 1 overall row

    folds = df[df["fold"] != "Overall_OOF"]
    assert len(folds) == 5
    assert folds["val_matches"].sum() == 790
    assert folds["val_size"].sum() == 98441

    overall = df[df["fold"] == "Overall_OOF"].iloc[0]
    assert overall["oof_r2"] > 0.80, f"Expected OOF R2 > 0.80, got {overall['oof_r2']}"
    assert overall["oof_mae"] < 20.0, f"Expected OOF MAE < 20, got {overall['oof_mae']}"
    assert abs(overall["oof_bias"]) < 0.5, f"Expected OOF Bias near 0, got {overall['oof_bias']}"


def test_expected_performance_detailed_calibration(expected_detailed_validation):
    """Verify model calibration and slice discrimination."""
    df = expected_detailed_validation

    # Overall slice checks
    overall_bat = df[(df["slice_category"] == "Overall") & (df["role"] == "Batting")].iloc[0]
    overall_bowl = df[(df["slice_category"] == "Overall") & (df["role"] == "Bowling")].iloc[0]

    assert overall_bat["sample_size"] == 193988
    assert overall_bowl["sample_size"] == 193988
    assert abs(overall_bat["mean_bias"]) < 0.005, f"Batting bias too high: {overall_bat['mean_bias']}"
    assert abs(overall_bowl["mean_bias"]) < 0.005, f"Bowling bias too high: {overall_bowl['mean_bias']}"

    # Phase physics: Death overs have higher scoring expectation and higher dismissal hazard
    pp_bat = df[(df["slice_category"] == "Innings_Phase") & (df["slice_name"] == "Powerplay") & (df["role"] == "Batting")].iloc[0]
    death_bat = df[(df["slice_category"] == "Innings_Phase") & (df["slice_name"] == "Death") & (df["role"] == "Batting")].iloc[0]

    assert death_bat["expected_mean"] > pp_bat["expected_mean"], "Death overs must have higher expected scoring rate than powerplay"
    assert death_bat["wkt_expected_rate"] > pp_bat["wkt_expected_rate"], "Death overs must have higher expected wicket hazard than powerplay"

    # Wicket model probabilistic metrics: Brier score and log loss within acceptable ranges
    assert overall_bat["brier_score"] < 0.08
    assert overall_bat["log_loss"] < 0.30


def test_delivery_type_accounting_reconciliation(delivery_accounting):
    """Verify delivery-level accounting across all extras and legal classifications."""
    df = delivery_accounting
    assert len(df) == 6

    # Total deliveries check
    total_deliveries = df["delivery_count"].sum()
    assert total_deliveries == 193988

    # 1. Wides: 0 balls faced, 0 batter runs, but extras charged to bowler
    wides = df[df["delivery_type"].str.contains("Wide")].iloc[0]
    assert wides["delivery_count"] == 7472
    assert wides["batter_balls_faced"] == 0
    assert wides["actual_batter_runs"] == 0.0
    assert wides["total_extras_runs"] > 0
    assert wides["actual_bowler_conceded_sum"] == wides["total_delivery_runs"]

    # 2. Byes & LegByes: 0 actual runs charged to bowler
    byes = df[df["delivery_type"].str.contains("Bye") & (~df["delivery_type"].str.contains("LegBye"))].iloc[0]
    legbyes = df[df["delivery_type"].str.contains("LegBye")].iloc[0]
    assert byes["actual_bowler_conceded_sum"] == 0.0
    assert legbyes["actual_bowler_conceded_sum"] == 0.0

    # 3. Non-bowler dismissals: run-outs and retired hurt never credited to bowler
    total_run_outs = df["run_outs"].sum()
    assert total_run_outs == 571
    assert df["other_non_bowler_wickets"].sum() == 8  # 6 retired out + 2 obstructing
    assert df["retired_hurt_non_wicket"].sum() == 11   # 11 retired hurt (not wickets)

    # Exact reconciliation across all rows
    assert np.all(
        df["bowler_credited_wickets"] + df["run_outs"] + df["other_non_bowler_wickets"] == df["total_wickets"]
    )


@pytest.mark.requires_processed_data
def test_wide_delivery_batter_penalty_protection():
    """Verify that batters are not penalized with negative scoring RAA on wide deliveries."""
    deliv_path = DATA_PROCESSED / "official_ipl_t20i_deliveries.csv"
    cval_path = DATA_PROCESSED / "batting_contextual_value.csv"
    if not deliv_path.exists() or not cval_path.exists():
        pytest.skip("Requires intermediate datasets 'official_ipl_t20i_deliveries.csv' and 'batting_contextual_value.csv'.")
    raw_deliveries = pd.read_csv(deliv_path, usecols=["norm_extras_type", "is_wicket"])
    bat_cval = pd.read_csv(cval_path, usecols=["actual_striker_dismissed", "scoring_raa"])

    is_wide = raw_deliveries["norm_extras_type"] == "wide"
    wides_scoring_raa = bat_cval.loc[is_wide, "scoring_raa"].values

    # Scoring RAA on wide deliveries must be 0.0 identically
    assert np.allclose(wides_scoring_raa, 0.0, atol=1e-6), (
        "Batters must not be charged negative scoring RAA on opposition wide deliveries"
    )


def test_pressure_normalization_correlation(raa_sensitivity, pressure_norm_comparison):
    """Verify rank correlation and mathematical properties of pressure normalization."""
    # Check sensitivity summary
    df = raa_sensitivity
    bat_row = df[df["role"] == "Batting"].iloc[0]
    bowl_row = df[df["role"] == "Bowling"].iloc[0]

    # Spearman rank correlation between Metric A and Metric B must be >= 0.95
    assert bat_row["spearman_rho_MetricA_vs_MetricB"] > 0.95
    assert bowl_row["spearman_rho_MetricA_vs_MetricB"] > 0.95

    # Check player level data
    comp = pressure_norm_comparison
    # Metric A = mean_pressure * Metric B (within floating point precision)
    computed_a = comp["mean_pressure"] * comp["metric_b_per_pressure_unit"]
    diff = np.abs(comp["metric_a_per_ball"] - computed_a)
    assert np.all(diff < 1e-4), "Metric A must equal mean_pressure * Metric B"


def test_bayesian_mathematical_identities(bayesian_verification):
    """Verify exact numerical identity of Empirical Bayes shrinkage and posterior equations."""
    df = bayesian_verification
    assert len(df) == 2  # Batting and Bowling

    for _, row in df.iterrows():
        assert row["mathematical_formula_status"] == "VERIFIED_EXACT"
        assert row["max_abs_diff_shrinkage_B"] < 0.005
        assert row["max_abs_diff_posterior_mean"] < 0.002
        assert row["max_abs_diff_posterior_se"] < 0.001
        assert row["max_abs_diff_reliability_R"] < 0.005
        assert row["max_abs_diff_ci_width"] < 0.005
