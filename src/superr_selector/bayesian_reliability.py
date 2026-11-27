"""SupeRR Selector Season 2 - Empirical Bayes Reliability Framework.

Implements hierarchical Empirical Bayes models to estimate player reliability and contextual ability:
1. Normal-Normal hierarchical model with non-arbitrary between-player variance (tau^2) estimation.
2. Player-level sampling variance with Empirical Bayes variance stabilization for low-sample players.
3. Partial pooling / James-Stein shrinkage toward empirical population priors.
4. Computation of posterior mean, posterior standard deviation, 95% credible intervals, and reliability (R).
5. Robust handling of edge cases (n=1, high variance, zero positive contributions, unobserved states).
6. Comprehensive sensitivity across pressure weighting schemes and eligibility thresholds.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats

logger = logging.getLogger(__name__)


class HierarchicalBayesReliability:
    """Estimates player contextual ability and reliability via Empirical Bayes partial pooling."""

    def __init__(self, min_qualified_balls: int = 10) -> None:
        self.min_qualified_balls = min_qualified_balls
        self.prior_mean_: float = 0.0
        self.between_var_tau2_: float = 0.0
        self.pooled_within_var_: float = 1.0
        self.k_players_: int = 0
        self.is_fitted_: bool = False

    def fit_predict(
        self,
        df: pd.DataFrame,
        value_col: str,
        id_col: str,
        name_col: str,
        match_id_col: str = "match_id",
        season_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """Estimate Empirical Bayes posterior distributions for all players in df."""
        clean_df = df.dropna(subset=[value_col, id_col]).copy()

        # Group deliveries by player
        grouped = clean_df.groupby([id_col, name_col])

        records: List[Dict[str, Any]] = []
        for (pid, pname), group in grouped:
            vals = group[value_col].values
            n_obs = len(vals)
            y_bar = float(np.mean(vals))
            s2 = float(np.var(vals, ddof=1)) if n_obs > 1 else 0.0
            n_matches = int(group[match_id_col].nunique()) if match_id_col in group.columns else 1
            n_seasons = int(group[season_col].nunique()) if (season_col and season_col in group.columns) else 1

            records.append({
                "player_id": pid,
                "player_name": pname,
                "balls_count": n_obs,
                "matches_count": n_matches,
                "seasons_count": n_seasons,
                "observed_mean": y_bar,
                "sample_variance": s2,
            })

        player_df = pd.DataFrame(records)
        if len(player_df) == 0:
            raise ValueError("No player observations available for Empirical Bayes modeling.")

        # 1. Estimate Pooled Within-Player Variance (sigma_0^2) across established players
        est_mask = player_df["balls_count"] >= self.min_qualified_balls
        if est_mask.sum() > 5:
            qual_players = player_df[est_mask]
            df_weights = qual_players["balls_count"] - 1
            self.pooled_within_var_ = float(np.sum(df_weights * qual_players["sample_variance"]) / np.sum(df_weights))
        else:
            self.pooled_within_var_ = float(np.var(clean_df[value_col].values, ddof=1))

        self.pooled_within_var_ = max(0.10, self.pooled_within_var_)

        # 2. Empirical Bayes Variance Stabilization for individual players
        # Smooths small-sample noisy variances toward the population pooled variance
        smoothed_s2 = []
        for _, row in player_df.iterrows():
            n = row["balls_count"]
            s = row["sample_variance"]
            if n <= 1:
                sm = self.pooled_within_var_
            else:
                sm = ((n - 1) * s + 4.0 * self.pooled_within_var_) / (n + 3.0)
            smoothed_s2.append(float(sm))

        player_df["smoothed_variance"] = smoothed_s2
        player_df["sampling_variance"] = player_df["smoothed_variance"] / player_df["balls_count"]

        # 3. Estimate Population Prior Mean (mu_0) and Between-Player Variance (tau^2)
        # Using DerSimonian-Laird random-effects estimator on qualified players
        qual = player_df[est_mask].copy()
        if len(qual) > 5:
            w_fe = 1.0 / qual["sampling_variance"].values
            y_fe = float(np.sum(w_fe * qual["observed_mean"].values) / np.sum(w_fe))
            q_stat = float(np.sum(w_fe * ((qual["observed_mean"].values - y_fe) ** 2)))
            k = len(qual)
            sum_w = float(np.sum(w_fe))
            sum_w_sq = float(np.sum(w_fe ** 2))
            c_scale = sum_w - (sum_w_sq / sum_w)

            # DerSimonian-Laird tau^2 estimate
            tau2 = max(0.0005, (q_stat - (k - 1)) / max(1e-6, c_scale))
            self.between_var_tau2_ = float(tau2)

            # Random-effects weighted population mean
            w_re = 1.0 / (qual["sampling_variance"].values + self.between_var_tau2_)
            self.prior_mean_ = float(np.sum(w_re * qual["observed_mean"].values) / np.sum(w_re))
            self.k_players_ = k
        else:
            self.prior_mean_ = float(player_df["observed_mean"].mean())
            self.between_var_tau2_ = 0.05
            self.k_players_ = len(player_df)

        self.is_fitted_ = True
        logger.info(
            "Fitted Empirical Bayes: prior_mean=%.4f, tau2=%.4f, pooled_s2=%.4f (across %d qualified players)",
            self.prior_mean_,
            self.between_var_tau2_,
            self.pooled_within_var_,
            self.k_players_,
        )

        # 4. Posterior Shrinkage and Credibility Calculations
        tau2 = self.between_var_tau2_
        mu0 = self.prior_mean_
        sig2 = player_df["sampling_variance"].values

        # Shrinkage factor B_i in [0, 1]: weight placed on the population prior
        shrinkage_b = sig2 / (sig2 + tau2)
        shrinkage_b = np.clip(shrinkage_b, 0.0, 1.0)

        # Reliability index R_i in [0, 1]: weight placed on player's observed mean (1 - B_i)
        reliability_r = 1.0 - shrinkage_b

        # Posterior mean: weighted combination of observed mean and population prior
        post_mean = (1.0 - shrinkage_b) * player_df["observed_mean"].values + shrinkage_b * mu0

        # Posterior variance and standard error
        post_var = (1.0 - shrinkage_b) * sig2
        post_se = np.sqrt(np.maximum(1e-8, post_var))

        # 95% Credible Intervals (Normal approximation)
        ci_lower = post_mean - 1.96 * post_se
        ci_upper = post_mean + 1.96 * post_se

        # Cumulative Shrunk Total Contextual Contribution (Runs Above Average)
        shrunk_total_raa = player_df["balls_count"].values * post_mean

        # Effective Sample Size (fraction of information relative to pure signal)
        n_eff = player_df["balls_count"].values * reliability_r

        player_df["prior_mean"] = np.round(mu0, 4)
        player_df["between_player_variance_tau2"] = np.round(tau2, 4)
        player_df["shrinkage_factor_B"] = np.round(shrinkage_b, 4)
        player_df["reliability_R"] = np.round(reliability_r, 4)
        player_df["posterior_mean"] = np.round(post_mean, 4)
        player_df["posterior_se"] = np.round(post_se, 4)
        player_df["ci_95_lower"] = np.round(ci_lower, 4)
        player_df["ci_95_upper"] = np.round(ci_upper, 4)
        player_df["shrunk_total_raa"] = np.round(shrunk_total_raa, 2)
        player_df["effective_sample_size"] = np.round(n_eff, 1)

        # Sort by posterior mean for clean presentation
        return player_df.sort_values("posterior_mean", ascending=False).reset_index(drop=True)


def compute_eligibility_coverage(
    bat_cval_df: pd.DataFrame,
    bowl_cval_df: pd.DataFrame,
    state_df: pd.DataFrame,
) -> pd.DataFrame:
    """Analyze player sample size coverage across candidate eligibility thresholds."""
    logger.info("Computing eligibility coverage across candidate threshold grids...")

    # Attach match and season metadata
    bat = bat_cval_df.copy()
    bowl = bowl_cval_df.copy()

    if "season" not in bat.columns:
        match_meta = state_df[["match_id", "season"]].drop_duplicates().set_index("match_id")["season"].to_dict()
        bat["season"] = bat["match_id"].map(match_meta)
        bowl["season"] = bowl["match_id"].map(match_meta)

    # Candidate Threshold Grids
    ball_thresholds = [1, 20, 30, 50, 60, 100, 150]
    match_thresholds = [1, 3, 5, 8, 10]
    season_thresholds = [1, 2]

    records: List[Dict[str, Any]] = []

    # 1. Batting Coverage (Overall and High-Pressure Balls tau >= 0.65)
    bat_hp = bat[bat["is_high_pressure"] == 1]

    bat_summary = bat.groupby(["canonical_striker_id", "canonical_striker_name"]).agg(
        total_balls=("actual_batter_runs", "count"),
        matches=("match_id", "nunique"),
        seasons=("season", "nunique"),
    )
    hp_counts_bat = bat_hp.groupby("canonical_striker_id")["actual_batter_runs"].count().to_dict()
    bat_summary["hp_balls"] = [hp_counts_bat.get(pid, 0) for pid in bat_summary.index.get_level_values(0)]

    for min_b in ball_thresholds:
        for min_m in [1, 5, 10]:
            surv_all = (bat_summary["total_balls"] >= min_b) & (bat_summary["matches"] >= min_m)
            surv_hp = (bat_summary["hp_balls"] >= min_b) & (bat_summary["matches"] >= min_m)

            records.append({
                "role": "Batting",
                "filter_type": "Overall Balls",
                "min_balls": min_b,
                "min_matches": min_m,
                "min_seasons": 1,
                "surviving_players": int(surv_all.sum()),
                "pct_all_players": round(float(surv_all.sum() / len(bat_summary) * 100), 1),
            })
            records.append({
                "role": "Batting",
                "filter_type": "High-Pressure Balls (tau>=0.65)",
                "min_balls": min_b,
                "min_matches": min_m,
                "min_seasons": 1,
                "surviving_players": int(surv_hp.sum()),
                "pct_all_players": round(float(surv_hp.sum() / len(bat_summary) * 100), 1),
            })

    # 2. Bowling Coverage
    bowl_hp = bowl[bowl["is_high_pressure"] == 1]

    bowl_summary = bowl.groupby(["canonical_bowler_id", "canonical_bowler_name"]).agg(
        total_balls=("actual_runs_conceded", "count"),
        matches=("match_id", "nunique"),
        seasons=("season", "nunique"),
    )
    hp_counts_bowl = bowl_hp.groupby("canonical_bowler_id")["actual_runs_conceded"].count().to_dict()
    bowl_summary["hp_balls"] = [hp_counts_bowl.get(pid, 0) for pid in bowl_summary.index.get_level_values(0)]

    for min_b in ball_thresholds:
        for min_m in [1, 5, 10]:
            surv_all = (bowl_summary["total_balls"] >= min_b) & (bowl_summary["matches"] >= min_m)
            surv_hp = (bowl_summary["hp_balls"] >= min_b) & (bowl_summary["matches"] >= min_m)

            records.append({
                "role": "Bowling",
                "filter_type": "Overall Balls",
                "min_balls": min_b,
                "min_matches": min_m,
                "min_seasons": 1,
                "surviving_players": int(surv_all.sum()),
                "pct_all_players": round(float(surv_all.sum() / len(bowl_summary) * 100), 1),
            })
            records.append({
                "role": "Bowling",
                "filter_type": "High-Pressure Balls (tau>=0.65)",
                "min_balls": min_b,
                "min_matches": min_m,
                "min_seasons": 1,
                "surviving_players": int(surv_hp.sum()),
                "pct_all_players": round(float(surv_hp.sum() / len(bowl_summary) * 100), 1),
            })

    return pd.DataFrame(records)


def compute_pressure_weight_sensitivity(
    bat_cval_df: pd.DataFrame,
    bowl_cval_df: pd.DataFrame,
) -> pd.DataFrame:
    """Benchmark player performance stability across 6 alternative pressure weighting schemes."""
    logger.info("Computing pressure weighting sensitivity across alternative specifications...")

    schemes = [
        ("1_Unweighted_RAA", "unweighted_batting_raa", "unweighted_bowling_raa"),
        ("2_Continuous_Pressure_Weighted", "pressure_weighted_batting_val", "pressure_weighted_bowling_val"),
        ("3_High_Pressure_Only_tau_065", "high_pressure_batting_val", "high_pressure_bowling_val"),
    ]

    records: List[Dict[str, Any]] = []

    # Batting benchmark
    eb = HierarchicalBayesReliability(min_qualified_balls=20)
    base_bat = eb.fit_predict(bat_cval_df, "pressure_weighted_batting_val", "canonical_striker_id", "canonical_striker_name")
    base_bat_map = base_bat.set_index("player_id")["posterior_mean"].to_dict()

    for scheme_name, bat_col, bowl_col in schemes:
        bat_res = eb.fit_predict(bat_cval_df, bat_col, "canonical_striker_id", "canonical_striker_name")
        bat_res["base_mean"] = bat_res["player_id"].map(base_bat_map)
        valid = bat_res.dropna(subset=["posterior_mean", "base_mean"])

        pearson_r = float(np.corrcoef(valid["posterior_mean"], valid["base_mean"])[0, 1])
        spearman_rho = float(stats.spearmanr(valid["posterior_mean"], valid["base_mean"]).statistic)

        records.append({
            "role": "Batting",
            "weighting_scheme": scheme_name,
            "population_prior_mean": eb.prior_mean_,
            "between_player_tau2": eb.between_var_tau2_,
            "pooled_within_var": eb.pooled_within_var_,
            "mean_reliability_R": round(float(bat_res["reliability_R"].mean()), 4),
            "pearson_corr_with_continuous": round(pearson_r, 4),
            "spearman_rank_corr_with_continuous": round(spearman_rho, 4),
        })

    # Bowling benchmark
    base_bowl = eb.fit_predict(bowl_cval_df, "pressure_weighted_bowling_val", "canonical_bowler_id", "canonical_bowler_name")
    base_bowl_map = base_bowl.set_index("player_id")["posterior_mean"].to_dict()

    for scheme_name, bat_col, bowl_col in schemes:
        bowl_res = eb.fit_predict(bowl_cval_df, bowl_col, "canonical_bowler_id", "canonical_bowler_name")
        bowl_res["base_mean"] = bowl_res["player_id"].map(base_bowl_map)
        valid = bowl_res.dropna(subset=["posterior_mean", "base_mean"])

        pearson_r = float(np.corrcoef(valid["posterior_mean"], valid["base_mean"])[0, 1])
        spearman_rho = float(stats.spearmanr(valid["posterior_mean"], valid["base_mean"]).statistic)

        records.append({
            "role": "Bowling",
            "weighting_scheme": scheme_name,
            "population_prior_mean": eb.prior_mean_,
            "between_player_tau2": eb.between_var_tau2_,
            "pooled_within_var": eb.pooled_within_var_,
            "mean_reliability_R": round(float(bowl_res["reliability_R"].mean()), 4),
            "pearson_corr_with_continuous": round(pearson_r, 4),
            "spearman_rank_corr_with_continuous": round(spearman_rho, 4),
        })

    return pd.DataFrame(records)


def compute_model_validation_summary(
    bat_posterior: pd.DataFrame,
    bowl_posterior: pd.DataFrame,
    bat_cval_df: pd.DataFrame,
    bowl_cval_df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate comprehensive Bayesian model diagnostics and validation metrics."""
    records: List[Dict[str, Any]] = []

    for role, post_df, cval_df, p_col in [
        ("Batting", bat_posterior, bat_cval_df, "pressure_weighted_batting_val"),
        ("Bowling", bowl_posterior, bowl_cval_df, "pressure_weighted_bowling_val"),
    ]:
        n_players = len(post_df)
        qual = post_df[post_df["balls_count"] >= 30]

        records.append({
            "role": role,
            "total_players": n_players,
            "qualified_players_ge_30_balls": len(qual),
            "population_prior_mean": post_df["prior_mean"].iloc[0],
            "between_player_variance_tau2": post_df["between_player_variance_tau2"].iloc[0],
            "mean_shrinkage_factor_B": round(float(post_df["shrinkage_factor_B"].mean()), 4),
            "mean_reliability_R": round(float(post_df["reliability_R"].mean()), 4),
            "qualified_mean_reliability_R": round(float(qual["reliability_R"].mean()), 4),
            "mean_effective_sample_size": round(float(post_df["effective_sample_size"].mean()), 1),
            "pct_players_R_ge_070": round(float((post_df["reliability_R"] >= 0.70).sum() / n_players * 100), 1),
            "raw_metric_std": round(float(cval_df[p_col].std()), 4),
            "posterior_mean_std": round(float(post_df["posterior_mean"].std()), 4),
            "shrinkage_compression_pct": round(float((1.0 - post_df["posterior_mean"].std() / max(1e-4, post_df["observed_mean"].std())) * 100), 1),
        })

    return pd.DataFrame(records)


def run_bayesian_reliability_pipeline(
    bat_cval_path: Path | str = "data/processed/batting_contextual_value.csv",
    bowl_cval_path: Path | str = "data/processed/bowling_contextual_value.csv",
    match_state_path: Path | str = "data/processed/match_state_features.csv",
    output_dir: Path | str = "outputs/reliability",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute complete Bayesian player reliability estimation pipeline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading contextual value datasets...")
    bat_cval = pd.read_csv(bat_cval_path)
    bowl_cval = pd.read_csv(bowl_cval_path)
    state_df = pd.read_csv(match_state_path, low_memory=False)

    # 1. Fit Empirical Bayes for Batters
    logger.info("Fitting Empirical Bayes Model for Batters...")
    eb_bat = HierarchicalBayesReliability(min_qualified_balls=20)
    bat_post = eb_bat.fit_predict(
        bat_cval,
        value_col="pressure_weighted_batting_val",
        id_col="canonical_striker_id",
        name_col="canonical_striker_name",
        match_id_col="match_id",
    )
    bat_out_p = out_dir / "batter_posterior_summary.csv"
    bat_post.to_csv(bat_out_p, index=False)
    logger.info("Saved Batter Posterior Summary to %s (%d players)", bat_out_p, len(bat_post))

    # 2. Fit Empirical Bayes for Bowlers
    logger.info("Fitting Empirical Bayes Model for Bowlers...")
    eb_bowl = HierarchicalBayesReliability(min_qualified_balls=20)
    bowl_post = eb_bowl.fit_predict(
        bowl_cval,
        value_col="pressure_weighted_bowling_val",
        id_col="canonical_bowler_id",
        name_col="canonical_bowler_name",
        match_id_col="match_id",
    )
    bowl_out_p = out_dir / "bowler_posterior_summary.csv"
    bowl_post.to_csv(bowl_out_p, index=False)
    logger.info("Saved Bowler Posterior Summary to %s (%d players)", bowl_out_p, len(bowl_post))

    # 3. Eligibility Coverage Grid
    logger.info("Generating Eligibility Coverage Grid...")
    cov_df = compute_eligibility_coverage(bat_cval, bowl_cval, state_df)
    cov_out_p = out_dir / "eligibility_coverage.csv"
    cov_df.to_csv(cov_out_p, index=False)
    logger.info("Saved Eligibility Coverage to %s", cov_out_p)

    # 4. Pressure Weighting Sensitivity
    logger.info("Generating Pressure Weight Sensitivity Table...")
    sens_df = compute_pressure_weight_sensitivity(bat_cval, bowl_cval)
    sens_out_p = out_dir / "pressure_weight_sensitivity.csv"
    sens_df.to_csv(sens_out_p, index=False)
    logger.info("Saved Pressure Weight Sensitivity to %s", sens_out_p)

    # 5. Model Validation Diagnostics
    logger.info("Generating Model Validation Diagnostics...")
    val_df = compute_model_validation_summary(bat_post, bowl_post, bat_cval, bowl_cval)
    val_out_p = out_dir / "model_validation.csv"
    val_df.to_csv(val_out_p, index=False)
    logger.info("Saved Model Validation to %s", val_out_p)

    return bat_post, bowl_post


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_bayesian_reliability_pipeline()
