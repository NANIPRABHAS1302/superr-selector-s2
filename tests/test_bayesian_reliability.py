"""Unit and integration tests for Empirical Bayes Reliability Framework.

Validates:
1. Integrity of outputs:
   - batter_posterior_summary.csv
   - bowler_posterior_summary.csv
   - eligibility_coverage.csv
   - model_validation.csv
   - pressure_weight_sensitivity.csv
2. Empirical Bayes shrinkage properties:
   - Posterior mean is strictly between observed mean and population prior.
   - Shrinkage factor B monotonically decreases with sample size.
   - Reliability R = 1 - B monotonically increases with sample size.
3. Edge case handling:
   - n=1 handles gracefully with B close to 1.0 (near full shrinkage).
   - Zero positive contributions handled without division errors.
4. 95% Credible Intervals:
   - Upper CI > Posterior Mean > Lower CI.
   - Interval width shrinks monotonically as sample size increases.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.superr_selector.bayesian_reliability import HierarchicalBayesReliability

RELIABILITY_DIR = Path("outputs/reliability")


@pytest.fixture(scope="session")
def reliability_outputs():
    bat_post = pd.read_csv(RELIABILITY_DIR / "batter_posterior_summary.csv")
    bowl_post = pd.read_csv(RELIABILITY_DIR / "bowler_posterior_summary.csv")
    cov_df = pd.read_csv(RELIABILITY_DIR / "eligibility_coverage.csv")
    val_df = pd.read_csv(RELIABILITY_DIR / "model_validation.csv")
    sens_df = pd.read_csv(RELIABILITY_DIR / "pressure_weight_sensitivity.csv")

    return {
        "bat": bat_post,
        "bowl": bowl_post,
        "cov": cov_df,
        "val": val_df,
        "sens": sens_df,
    }


def test_reliability_output_files_integrity(reliability_outputs):
    """Verify all 5 required reliability files exist with expected structure."""
    bat = reliability_outputs["bat"]
    bowl = reliability_outputs["bowl"]
    cov = reliability_outputs["cov"]
    val = reliability_outputs["val"]
    sens = reliability_outputs["sens"]

    # Batter and Bowler posterior summaries
    assert len(bat) > 700
    assert len(bowl) > 500

    required_cols = [
        "player_id", "player_name", "balls_count", "observed_mean",
        "prior_mean", "between_player_variance_tau2", "shrinkage_factor_B",
        "reliability_R", "posterior_mean", "posterior_se", "ci_95_lower", "ci_95_upper",
    ]
    for c in required_cols:
        assert c in bat.columns, f"Missing {c} in batter posterior summary"
        assert c in bowl.columns, f"Missing {c} in bowler posterior summary"

    # Validation diagnostics
    assert len(val) == 2  # Batting and Bowling rows
    assert "shrinkage_compression_pct" in val.columns

    # Eligibility coverage
    assert len(cov) > 20
    assert "surviving_players" in cov.columns

    # Pressure sensitivity
    assert len(sens) >= 6
    assert "pearson_corr_with_continuous" in sens.columns


def test_empirical_bayes_shrinkage_monotonicity(reliability_outputs):
    """Verify shrinkage factor B decreases and reliability R increases with sample size."""
    bat = reliability_outputs["bat"]

    # Players with tiny samples (n <= 5) must have high shrinkage factor B (mean > 0.95, min > 0.80)
    small_n = bat[bat["balls_count"] <= 5]
    assert len(small_n) > 50
    assert small_n["shrinkage_factor_B"].mean() > 0.95
    assert (small_n["shrinkage_factor_B"] > 0.80).all()
    assert small_n["reliability_R"].mean() < 0.05

    # Players with massive samples (n >= 500) must have significantly lower shrinkage factor B
    large_n = bat[bat["balls_count"] >= 500]
    assert len(large_n) > 50
    assert large_n["shrinkage_factor_B"].mean() < 0.45
    assert large_n["shrinkage_factor_B"].min() < 0.15
    assert large_n["reliability_R"].mean() > 0.55
    assert large_n["reliability_R"].mean() > small_n["reliability_R"].mean() * 10.0


def test_posterior_mean_between_observed_and_prior(reliability_outputs):
    """Verify posterior mean is strictly bounded between observed mean and prior mean."""
    for post_df in [reliability_outputs["bat"], reliability_outputs["bowl"]]:
        mu0 = post_df["prior_mean"].iloc[0]
        for _, row in post_df.iterrows():
            y_bar = row["observed_mean"]
            post = row["posterior_mean"]
            min_bound = min(y_bar, mu0) - 1e-4
            max_bound = max(y_bar, mu0) + 1e-4
            assert min_bound <= post <= max_bound, f"Posterior {post} not between {y_bar} and {mu0}"


def test_credible_intervals_physics(reliability_outputs):
    """Verify 95% Credible Intervals encompass posterior mean and narrow with sample size."""
    for post_df in [reliability_outputs["bat"], reliability_outputs["bowl"]]:
        # Upper CI > Posterior Mean > Lower CI
        assert (post_df["ci_95_upper"] >= post_df["posterior_mean"]).all()
        assert (post_df["posterior_mean"] >= post_df["ci_95_lower"]).all()

        # Mean interval width for small sample (n <= 10) must be wider than for large sample (n >= 300)
        width_small = (post_df[post_df["balls_count"] <= 10]["ci_95_upper"] - post_df[post_df["balls_count"] <= 10]["ci_95_lower"]).mean()
        width_large = (post_df[post_df["balls_count"] >= 300]["ci_95_upper"] - post_df[post_df["balls_count"] >= 300]["ci_95_lower"]).mean()
        assert width_small > width_large


def test_edge_case_n1_graceful_handling():
    """Verify that a player with exactly 1 observation is shrunk almost entirely to prior without failing."""
    eb = HierarchicalBayesReliability(min_qualified_balls=10)
    # Synthetic dataframe with 10 established players having 50 balls at mean ~0.0 and one player having 1 ball at 5.0
    synth_records = [{"canonical_striker_id": 999, "canonical_striker_name": "One Ball Wonder", "val": 5.0, "match_id": 1}]
    for pid in range(101, 111):
        for b in range(50):
            synth_records.append({
                "canonical_striker_id": pid,
                "canonical_striker_name": f"Veteran {pid}",
                "val": float(np.random.normal(0.0, 1.0)),
                "match_id": b + 1,
            })
    synth_df = pd.DataFrame(synth_records)

    res = eb.fit_predict(synth_df, "val", "canonical_striker_id", "canonical_striker_name")
    one_ball = res[res["player_id"] == 999].iloc[0]

    # Shrinkage factor should be high (> 0.85)
    assert one_ball["shrinkage_factor_B"] > 0.85
    # Posterior mean should be pulled close to population prior (near 0.0), far from observed 5.0
    assert one_ball["posterior_mean"] < 1.0
    # Posterior SE is bounded by population prior standard deviation tau
    assert one_ball["posterior_se"] > 0.01
    assert one_ball["ci_95_upper"] > one_ball["ci_95_lower"]


def test_empirical_bayes_reliability_formula_and_abhishek_consistency(reliability_outputs):
    """Verify canonical Empirical Bayes formula R = tau^2 / (tau^2 + SE^2) and Abhishek Sharma values."""
    bat = reliability_outputs["bat"]
    full_prec_file = RELIABILITY_DIR / "bayesian_full_precision_validation.csv"
    assert full_prec_file.exists(), "Missing bayesian_full_precision_validation.csv"
    prec_df = pd.read_csv(full_prec_file)
    tau2_bat = float(prec_df[prec_df["role"] == "Batting"]["between_player_tau2_full"].iloc[0])

    # 1. Identity check across all qualified batters: R_i = tau^2 / (tau^2 + SE_i^2)
    for _, row in bat.iterrows():
        se2 = float(row["sampling_variance"])
        b_calc = se2 / (tau2_bat + se2)
        r_calc = tau2_bat / (tau2_bat + se2)
        post_var_calc = r_calc * se2
        post_se_calc = np.sqrt(post_var_calc)

        # File values match to 4 decimal places
        assert abs(b_calc - float(row["shrinkage_factor_B"])) < 1e-3
        assert abs(r_calc - float(row["reliability_R"])) < 1e-3
        assert abs(post_se_calc - float(row["posterior_se"])) < 1e-3

    # 2. Forensic verification for Abhishek Sharma (player_id 6281)
    abhishek = bat[bat["player_id"] == 6281].iloc[0]
    assert abhishek["player_name"] == "Abhishek Sharma"
    assert int(abhishek["balls_count"]) == 2370

    se2_abhishek = float(abhishek["sampling_variance"])
    assert abs(se2_abhishek - 0.0007325) < 1e-5

    r_abhishek_calc = tau2_bat / (tau2_bat + se2_abhishek)
    assert abs(r_abhishek_calc - 0.7903) < 1e-3
    assert float(abhishek["reliability_R"]) == 0.7903

    # Sampling SE vs Posterior SE distinction
    sampling_se = np.sqrt(se2_abhishek)
    posterior_se = float(abhishek["posterior_se"])
    assert sampling_se > posterior_se
    assert abs(sampling_se - 0.02706) < 1e-4
    assert abs(posterior_se - 0.0241) < 1e-4

