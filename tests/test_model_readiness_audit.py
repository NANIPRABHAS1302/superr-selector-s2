"""SupeRR Selector Season 2 - Phase 4.2 Model Readiness & Targeted Corrections Test Suite.

Automated verification of:
1. Expected-performance usefulness against simple baselines (global, format, phase).
2. Wicket probability calibration curve and monotonic risk sorting.
3. Full-precision Bayesian empirical shrinkage, variance, and credible interval identities.
4. Corrected pressure aggregation identity Metric A = Mean_P * Metric B and signed ratio robustness.
5. Chronological expanding-window temporal generalization across 2022-2026 matches.
6. Contextual RAA sensitivity and model dependency properties.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

RELIABILITY_DIR = Path("outputs/reliability")


@pytest.fixture(scope="module")
def baseline_comparison():
    path = RELIABILITY_DIR / "expected_model_baseline_comparison.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def wicket_calibration():
    path = RELIABILITY_DIR / "wicket_probability_calibration.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def bayesian_full_precision():
    path = RELIABILITY_DIR / "bayesian_full_precision_validation.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def pressure_identity():
    path = RELIABILITY_DIR / "pressure_identity_validation.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def pressure_comparison():
    path = RELIABILITY_DIR / "pressure_normalization_comparison.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def temporal_validation():
    path = RELIABILITY_DIR / "wicket_surface_temporal_validation.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def raa_sensitivity():
    path = RELIABILITY_DIR / "raa_model_sensitivity.csv"
    assert path.exists(), f"Missing {path}"
    return pd.read_csv(path)


def test_expected_performance_usefulness_and_skill_scores(baseline_comparison):
    """Verify situational models outperform global, format, and phase baselines."""
    df = baseline_comparison

    # Batting runs: Situational Ridge model R2 must beat Format x Phase baseline
    bat_runs = df[(df["target_type"] == "Runs") & (df["role"] == "Batting")].set_index("model_name")
    ridge_r2 = bat_runs.loc["5_Situational_Ridge_OOF", "r2_score"]
    fmt_phase_r2 = bat_runs.loc["4_Format_x_Phase_Mean", "r2_score"]
    assert ridge_r2 > 0.020, f"Expected Ridge R2 > 0.02, got {ridge_r2}"
    assert ridge_r2 > 4.0 * fmt_phase_r2, "Situational Ridge model must substantially outperform format x phase baseline"

    # Bowling runs: Situational Ridge model R2 must beat Format x Phase baseline
    bowl_runs = df[(df["target_type"] == "Runs") & (df["role"] == "Bowling")].set_index("model_name")
    bowl_ridge_r2 = bowl_runs.loc["5_Situational_Ridge_OOF", "r2_score"]
    bowl_fmt_phase_r2 = bowl_runs.loc["4_Format_x_Phase_Mean", "r2_score"]
    assert bowl_ridge_r2 > 0.020, f"Expected Bowling Ridge R2 > 0.02, got {bowl_ridge_r2}"
    assert bowl_ridge_r2 > 4.0 * bowl_fmt_phase_r2

    # Wickets: Positive Brier Skill Score and Log Loss Skill Score over global base rate
    bat_wkt = df[(df["target_type"] == "Wickets") & (df["role"] == "Batting")].set_index("model_name")
    assert bat_wkt.loc["5_Situational_Logistic_OOF", "brier_skill_score_pct"] > 0.50
    assert bat_wkt.loc["5_Situational_Logistic_OOF", "logloss_skill_score_pct"] > 1.00


def test_wicket_probability_calibration_properties(wicket_calibration):
    """Verify calibration curve monotonicity and bounded calibration errors."""
    df = wicket_calibration

    for role in ["Batting", "Bowling"]:
        sub = df[df["role"] == role].sort_values("bin_index").reset_index(drop=True)
        assert len(sub) == 10

        # Calibration error must be bounded across large bins (delivery_count > 5000)
        large_bins = sub[sub["delivery_count"] > 5000]
        assert (large_bins["calibration_error"].abs() < 0.015).all()

        # Monotonic sorting of risk: highest bin observed rate must be substantially higher than lowest bin
        lowest_bin_rate = sub.iloc[0]["observed_wicket_rate"]
        highest_bin_rate = sub.iloc[-1]["observed_wicket_rate"]
        assert highest_bin_rate > 3.0 * lowest_bin_rate, (
            f"{role}: Expected top risk bin ({highest_bin_rate}) to be > 3x lowest ({lowest_bin_rate})"
        )


def test_bayesian_full_precision_reconciliation(bayesian_full_precision):
    """Verify algebraic identities hold in full float64 precision down to machine epsilon."""
    df = bayesian_full_precision
    assert len(df) == 2  # Batting and Bowling

    for _, row in df.iterrows():
        assert row["full_precision_status"] == "EXACT_MACHINE_EPSILON"
        assert row["full_precision_max_diff_B_plus_R_minus_1"] < 1e-14
        assert row["full_precision_max_diff_post_mean_identity"] < 1e-14
        assert row["full_precision_max_diff_posterior_var_identity"] < 1e-14
        assert row["full_precision_max_diff_ci_width_identity"] < 1e-14

        # Discrepancy from substituting rounded tau2 is documented and non-zero
        assert row["max_discrepancy_from_rounded_tau2"] > 0.002
        assert row["max_discrepancy_from_rounded_tau2"] < 0.005


def test_pressure_identity_and_signed_ratio_robustness(pressure_identity, pressure_comparison):
    """Verify Metric A = Mean_P * Metric B identity holds and signed ratios are accurate."""
    # Summary assertions
    for _, row in pressure_identity.iterrows():
        assert row["identity_verification_status"] == "EXACT_IDENTITY_VERIFIED"
        assert row["max_abs_identity_residual"] < 1e-12
        assert row["max_abs_diff_ratio_vs_mean_pressure"] < 0.001
        assert row["negative_metric_b_players"] > 150  # Must include negative metric B players

    # Specific benchmark players from user request
    p_comp = pressure_comparison.set_index(["role", "player_name"]).sort_index()

    # 1. Piyush Chawla (Batting: negative metric B)
    chawla_bat = p_comp.loc[("Batting", "Piyush Chawla")].squeeze()
    assert chawla_bat["metric_b_per_pressure_unit"] < 0
    assert abs(chawla_bat["ratio_metric_a_to_b"] - chawla_bat["mean_pressure"]) < 0.001

    # 2. Wriddhiman Saha (Batting: negative metric B)
    saha_bat = p_comp.loc[("Batting", "Wriddhiman Saha")].squeeze()
    assert saha_bat["metric_b_per_pressure_unit"] < 0
    assert abs(saha_bat["ratio_metric_a_to_b"] - saha_bat["mean_pressure"]) < 0.001

    # 3. Virat Kohli (Batting: positive metric B)
    kohli_bat = p_comp.loc[("Batting", "Virat Kohli")].squeeze()
    assert kohli_bat["metric_b_per_pressure_unit"] > 0
    assert abs(kohli_bat["ratio_metric_a_to_b"] - kohli_bat["mean_pressure"]) < 0.001


def test_wicket_surface_temporal_generalization(temporal_validation):
    """Verify temporal expanding window validation properties across 2022-2026."""
    df = temporal_validation
    assert len(df) == 5  # 4 sequential expanding splits + 1 consolidated

    # All expanding splits must achieve R2 > 0.79
    expanding_splits = df[df["validation_split"] != "Consolidated_Temporal_OOF"]
    assert (expanding_splits["temporal_r2"] > 0.79).all()

    # Consolidated temporal OOF R2 > 0.81
    cons = df[df["validation_split"] == "Consolidated_Temporal_OOF"].iloc[0]
    assert cons["temporal_r2"] > 0.81
    assert cons["val_matches"] == 617
    assert cons["temporal_mae"] < 19.0


def test_raa_model_sensitivity_properties(raa_sensitivity):
    """Verify RAA sensitivity metrics and rank correlation bounds."""
    df = raa_sensitivity.set_index("role")

    # High rank correlation overall (preserves broad player hierarchy)
    assert df.loc["Batting", "spearman_rho_model_vs_baseline"] > 0.85
    assert df.loc["Bowling", "spearman_rho_model_vs_baseline"] > 0.94

    # Substantial rank shifts demonstrate situational model is actively adjusting for difficulty
    assert df.loc["Batting", "mean_absolute_rank_shift"] > 30.0
    assert df.loc["Bowling", "mean_absolute_rank_shift"] > 20.0
    assert df.loc["Batting", "pct_players_shift_gt_20"] > 50.0
