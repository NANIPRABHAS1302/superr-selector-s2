"""SupeRR Selector Season 2 - Player Selection & Decision Matrix Engine.

Constructs transparent, scientifically defensible player evaluation systems:
1. Batter Reliability Index & Decision Matrix.
2. Bowler Reliability Index & Decision Matrix.

Key Principles:
- Strictly separate evaluation systems for batters and bowlers (never combined).
- Official IPL and Men's T20I deliveries only (193,988 deliveries; no developmental, no Super Overs).
- Primary statistical ranking by Empirical Bayes Posterior Mean (pressure-weighted RAA per ball).
- Strict non-redundancy: does NOT double-count Bayesian shrinkage by multiplying/adding reliability index R.
- Metric B retained as complementary diagnostic of rate efficiency per pressure unit.
- Conservative Lower 95% Credible Bound evaluated as risk-averse ranking alternative.
- Non-arbitrary, justified sample eligibility thresholds with full sensitivity analysis.
- Explicit qualification reasons: ineligible players are never ranked on qualified leaderboards.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

logger = logging.getLogger(__name__)


class PlayerMetricsBuilder:
    """Aggregates delivery-level contextual contributions into player-level analytical metrics."""

    def __init__(
        self,
        deliveries_path: str | Path = "data/processed/official_ipl_t20i_deliveries.csv",
        state_path: str | Path = "data/processed/match_state_features.csv",
        bat_cval_path: str | Path = "data/processed/batting_contextual_value.csv",
        bowl_cval_path: str | Path = "data/processed/bowling_contextual_value.csv",
        bat_post_path: str | Path = "outputs/reliability/batter_posterior_summary.csv",
        bowl_post_path: str | Path = "outputs/reliability/bowler_posterior_summary.csv",
    ) -> None:
        self.deliveries_path = Path(deliveries_path)
        self.state_path = Path(state_path)
        self.bat_cval_path = Path(bat_cval_path)
        self.bowl_cval_path = Path(bowl_cval_path)
        self.bat_post_path = Path(bat_post_path)
        self.bowl_post_path = Path(bowl_post_path)

    def build_all_metrics(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Build complete analytical datasets for batters and bowlers."""
        logger.info("Loading cleaned datasets for player metrics construction...")
        raw_deliv = pd.read_csv(self.deliveries_path, low_memory=False)
        state_df = pd.read_csv(self.state_path, low_memory=False)
        bat_cval = pd.read_csv(self.bat_cval_path)
        bowl_cval = pd.read_csv(self.bowl_cval_path)
        bat_post = pd.read_csv(self.bat_post_path)
        bowl_post = pd.read_csv(self.bowl_post_path)

        # Integrity check: row parity
        n_rows = len(raw_deliv)
        if not (len(state_df) == n_rows == len(bat_cval) == len(bowl_cval)):
            raise ValueError(f"Row count mismatch across delivery inputs: {n_rows}")

        # Attach format and pressure metadata
        format_col = state_df["match_format"].fillna("T20I").values
        bat_cval["match_format"] = format_col
        bowl_cval["match_format"] = format_col
        bat_cval["is_legal_delivery"] = raw_deliv["is_legal_delivery"].values
        bowl_cval["is_legal_delivery"] = raw_deliv["is_legal_delivery"].values

        bat_metrics = self._build_batter_metrics(bat_cval, bat_post)
        bowl_metrics = self._build_bowler_metrics(bowl_cval, bowl_post)

        return bat_metrics, bowl_metrics

    def _build_batter_metrics(self, cval: pd.DataFrame, post: pd.DataFrame) -> pd.DataFrame:
        """Aggregate batting contextual performance across all deliveries."""
        logger.info("Aggregating batter analytical metrics across %d deliveries...", len(cval))

        grouped = cval.groupby(["canonical_striker_id", "canonical_striker_name"])
        post_map = post.set_index("player_id").to_dict(orient="index")

        records: List[Dict[str, Any]] = []
        for (pid, pname), grp in grouped:
            n_delivs = len(grp)
            n_legal = int(grp["is_legal_delivery"].sum())
            n_matches = int(grp["match_id"].nunique())
            
            p_vals = grp["batting_pressure"].values.astype(float)
            pw_vals = grp["pressure_weighted_batting_val"].values.astype(float)
            unw_vals = grp["unweighted_batting_raa"].values.astype(float)
            runs_actual = grp["actual_batter_runs"].values.astype(float)
            runs_exp = grp["expected_batter_runs"].values.astype(float)
            wkts_actual = grp["actual_striker_dismissed"].values.astype(float)
            wkt_costs = grp["dismissal_cost"].values.astype(float)
            hp_mask = grp["is_high_pressure"].values == 1

            sum_p = float(np.sum(p_vals))
            mean_p = float(np.mean(p_vals))
            sum_pw = float(np.sum(pw_vals))
            sum_unw = float(np.sum(unw_vals))
            hp_balls = int(hp_mask.sum())
            hp_pw_sum = float(np.sum(pw_vals[hp_mask]))

            # Metric A: per delivery
            metric_a = sum_pw / n_delivs
            # Metric B: per pressure unit
            metric_b = sum_pw / sum_p if sum_p > 1e-6 else 0.0
            # Metric C: unweighted per delivery
            metric_c = sum_unw / n_delivs

            # Format Exposure
            ipl_mask = grp["match_format"] == "T20"
            t20i_mask = grp["match_format"] == "T20I"
            ipl_balls = int(ipl_mask.sum())
            t20i_balls = int(t20i_mask.sum())
            ipl_matches = int(grp.loc[ipl_mask, "match_id"].nunique())
            t20i_matches = int(grp.loc[t20i_mask, "match_id"].nunique())
            ipl_hp_balls = int((ipl_mask & hp_mask).sum())
            t20i_hp_balls = int((t20i_mask & hp_mask).sum())

            if ipl_balls > 0 and t20i_balls > 0:
                format_exposure = "Both_IPL_and_T20I"
            elif ipl_balls > 0:
                format_exposure = "IPL_Only"
            else:
                format_exposure = "T20I_Only"

            # Traditional sub-components
            tot_runs = float(np.sum(runs_actual))
            tot_exp_runs = float(np.sum(runs_exp))
            tot_dismissals = int(np.sum(wkts_actual))
            strike_rate = (tot_runs / n_legal * 100.0) if n_legal > 0 else 0.0

            # Bayesian posterior metrics
            p_info = post_map.get(pid, {})
            post_mean = float(p_info.get("posterior_mean", metric_a))
            post_se = float(p_info.get("posterior_se", 0.05))
            ci_lower = float(p_info.get("ci_95_lower", post_mean - 1.95996 * post_se))
            ci_upper = float(p_info.get("ci_95_upper", post_mean + 1.95996 * post_se))
            rel_r = float(p_info.get("reliability_R", 0.0))
            shrinkage_b = float(p_info.get("shrinkage_factor_B", 1.0))

            # Eligibility thresholds
            spec1_qual = bool(hp_balls >= 30 and n_matches >= 5)
            spec2_qual = bool(hp_balls >= 60 and n_matches >= 5)
            spec3_qual = bool(hp_balls >= 100 and n_matches >= 8)

            # Qualification Reason for Primary Specification (Spec 2)
            if spec2_qual:
                elig_status = "Qualified"
            elif hp_balls < 60 and n_matches < 5:
                elig_status = f"Disqualified_Low_HP_and_Matches (HP={hp_balls}<60, M={n_matches}<5)"
            elif hp_balls < 60:
                elig_status = f"Disqualified_Low_HP_Balls (HP={hp_balls}<60)"
            else:
                elig_status = f"Disqualified_Low_Matches (M={n_matches}<5)"

            records.append({
                "role": "Batter",
                "player_id": pid,
                "player_name": pname,
                "matches_played": n_matches,
                "deliveries_faced": n_delivs,
                "legal_balls_faced": n_legal,
                "high_pressure_deliveries": hp_balls,
                "mean_pressure_exposure": round(mean_p, 4),
                "total_pressure_units": round(sum_p, 2),
                "metric_a_per_delivery": round(metric_a, 4),
                "metric_b_per_pressure_unit": round(metric_b, 4),
                "metric_c_unweighted_per_delivery": round(metric_c, 4),
                "high_pressure_metric_a": round(hp_pw_sum / hp_balls, 4) if hp_balls > 0 else 0.0,
                "actual_batter_runs_sum": int(tot_runs),
                "expected_batter_runs_sum": round(tot_exp_runs, 1),
                "scoring_raa_sum": round(tot_runs - tot_exp_runs, 1),
                "strikers_dismissed_count": tot_dismissals,
                "dismissal_cost_sum": round(float(np.sum(wkt_costs)), 1),
                "striker_strike_rate": round(strike_rate, 2),
                "bayesian_posterior_mean": round(post_mean, 4),
                "posterior_standard_error": round(post_se, 4),
                "ci_95_lower": round(ci_lower, 4),
                "ci_95_upper": round(ci_upper, 4),
                "ci_95_width": round(ci_upper - ci_lower, 4),
                "reliability_index_R": round(rel_r, 4),
                "shrinkage_factor_B": round(shrinkage_b, 4),
                "shrunk_total_raa": round(n_delivs * post_mean, 2),
                "format_exposure_type": format_exposure,
                "ipl_matches": ipl_matches,
                "ipl_deliveries": ipl_balls,
                "ipl_hp_deliveries": ipl_hp_balls,
                "t20i_matches": t20i_matches,
                "t20i_deliveries": t20i_balls,
                "t20i_hp_deliveries": t20i_hp_balls,
                "eligible_spec1_lenient": spec1_qual,
                "eligible_spec2_moderate": spec2_qual,
                "eligible_spec3_strict": spec3_qual,
                "primary_eligible": spec2_qual,
                "eligibility_status": elig_status,
            })

        df = pd.DataFrame(records)
        return df.sort_values("bayesian_posterior_mean", ascending=False).reset_index(drop=True)

    def _build_bowler_metrics(self, cval: pd.DataFrame, post: pd.DataFrame) -> pd.DataFrame:
        """Aggregate bowling contextual performance across all deliveries."""
        logger.info("Aggregating bowler analytical metrics across %d deliveries...", len(cval))

        grouped = cval.groupby(["canonical_bowler_id", "canonical_bowler_name"])
        post_map = post.set_index("player_id").to_dict(orient="index")

        records: List[Dict[str, Any]] = []
        for (pid, pname), grp in grouped:
            n_delivs = len(grp)
            n_legal = int(grp["is_legal_delivery"].sum())
            n_matches = int(grp["match_id"].nunique())
            
            p_vals = grp["bowling_pressure"].values.astype(float)
            pw_vals = grp["pressure_weighted_bowling_val"].values.astype(float)
            unw_vals = grp["unweighted_bowling_raa"].values.astype(float)
            runs_actual = grp["actual_runs_conceded"].values.astype(float)
            runs_exp = grp["expected_runs_conceded"].values.astype(float)
            wkts_actual = grp["actual_bowler_wicket"].values.astype(float)
            wkt_credits = grp["wicket_gain"].values.astype(float)
            hp_mask = grp["is_high_pressure"].values == 1

            sum_p = float(np.sum(p_vals))
            mean_p = float(np.mean(p_vals))
            sum_pw = float(np.sum(pw_vals))
            sum_unw = float(np.sum(unw_vals))
            hp_balls = int(hp_mask.sum())
            hp_pw_sum = float(np.sum(pw_vals[hp_mask]))

            # Metric A: per delivery
            metric_a = sum_pw / n_delivs
            # Metric B: per pressure unit
            metric_b = sum_pw / sum_p if sum_p > 1e-6 else 0.0
            # Metric C: unweighted per delivery
            metric_c = sum_unw / n_delivs

            # Format Exposure
            ipl_mask = grp["match_format"] == "T20"
            t20i_mask = grp["match_format"] == "T20I"
            ipl_balls = int(ipl_mask.sum())
            t20i_balls = int(t20i_mask.sum())
            ipl_matches = int(grp.loc[ipl_mask, "match_id"].nunique())
            t20i_matches = int(grp.loc[t20i_mask, "match_id"].nunique())
            ipl_hp_balls = int((ipl_mask & hp_mask).sum())
            t20i_hp_balls = int((t20i_mask & hp_mask).sum())

            if ipl_balls > 0 and t20i_balls > 0:
                format_exposure = "Both_IPL_and_T20I"
            elif ipl_balls > 0:
                format_exposure = "IPL_Only"
            else:
                format_exposure = "T20I_Only"

            # Traditional sub-components
            tot_conceded = float(np.sum(runs_actual))
            tot_exp_conceded = float(np.sum(runs_exp))
            tot_bowler_wkts = int(np.sum(wkts_actual))
            econ_rate = (tot_conceded / n_legal * 6.0) if n_legal > 0 else 0.0
            strike_rate = (n_legal / tot_bowler_wkts) if tot_bowler_wkts > 0 else 999.0

            # Bayesian posterior metrics
            p_info = post_map.get(pid, {})
            post_mean = float(p_info.get("posterior_mean", metric_a))
            post_se = float(p_info.get("posterior_se", 0.05))
            ci_lower = float(p_info.get("ci_95_lower", post_mean - 1.95996 * post_se))
            ci_upper = float(p_info.get("ci_95_upper", post_mean + 1.95996 * post_se))
            rel_r = float(p_info.get("reliability_R", 0.0))
            shrinkage_b = float(p_info.get("shrinkage_factor_B", 1.0))

            # Eligibility thresholds
            spec1_qual = bool(hp_balls >= 30 and n_matches >= 5)
            spec2_qual = bool(hp_balls >= 60 and n_matches >= 5)
            spec3_qual = bool(hp_balls >= 100 and n_matches >= 8)

            # Qualification Reason for Primary Specification (Spec 2)
            if spec2_qual:
                elig_status = "Qualified"
            elif hp_balls < 60 and n_matches < 5:
                elig_status = f"Disqualified_Low_HP_and_Matches (HP={hp_balls}<60, M={n_matches}<5)"
            elif hp_balls < 60:
                elig_status = f"Disqualified_Low_HP_Balls (HP={hp_balls}<60)"
            else:
                elig_status = f"Disqualified_Low_Matches (M={n_matches}<5)"

            records.append({
                "role": "Bowler",
                "player_id": pid,
                "player_name": pname,
                "matches_played": n_matches,
                "deliveries_bowled": n_delivs,
                "legal_balls_bowled": n_legal,
                "high_pressure_deliveries": hp_balls,
                "mean_pressure_exposure": round(mean_p, 4),
                "total_pressure_units": round(sum_p, 2),
                "metric_a_per_delivery": round(metric_a, 4),
                "metric_b_per_pressure_unit": round(metric_b, 4),
                "metric_c_unweighted_per_delivery": round(metric_c, 4),
                "high_pressure_metric_a": round(hp_pw_sum / hp_balls, 4) if hp_balls > 0 else 0.0,
                "actual_runs_conceded_sum": int(tot_conceded),
                "expected_runs_conceded_sum": round(tot_exp_conceded, 1),
                "suppression_raa_sum": round(tot_exp_conceded - tot_conceded, 1),
                "bowler_credited_wickets_count": tot_bowler_wkts,
                "wicket_credit_sum": round(float(np.sum(wkt_credits)), 1),
                "bowler_economy_rate": round(econ_rate, 2),
                "bowler_strike_rate": round(strike_rate, 2),
                "bayesian_posterior_mean": round(post_mean, 4),
                "posterior_standard_error": round(post_se, 4),
                "ci_95_lower": round(ci_lower, 4),
                "ci_95_upper": round(ci_upper, 4),
                "ci_95_width": round(ci_upper - ci_lower, 4),
                "reliability_index_R": round(rel_r, 4),
                "shrinkage_factor_B": round(shrinkage_b, 4),
                "shrunk_total_raa": round(n_delivs * post_mean, 2),
                "format_exposure_type": format_exposure,
                "ipl_matches": ipl_matches,
                "ipl_deliveries": ipl_balls,
                "ipl_hp_deliveries": ipl_hp_balls,
                "t20i_matches": t20i_matches,
                "t20i_deliveries": t20i_balls,
                "t20i_hp_deliveries": t20i_hp_balls,
                "eligible_spec1_lenient": spec1_qual,
                "eligible_spec2_moderate": spec2_qual,
                "eligible_spec3_strict": spec3_qual,
                "primary_eligible": spec2_qual,
                "eligibility_status": elig_status,
            })

        df = pd.DataFrame(records)
        return df.sort_values("bayesian_posterior_mean", ascending=False).reset_index(drop=True)


class EligibilitySensitivityAnalyzer:
    """Evaluates population coverage, excluded player counts, and uncertainty across candidate thresholds."""

    @staticmethod
    def evaluate(bat_df: pd.DataFrame, bowl_df: pd.DataFrame) -> pd.DataFrame:
        """Benchmark candidate specifications and sample size survival curves."""
        specs = [
            ("Spec_1_Lenient", 30, 5),
            ("Spec_2_Moderate_Primary", 60, 5),
            ("Spec_3_Strict", 100, 8),
            ("Spec_4_Very_Lenient", 20, 3),
            ("Spec_5_Elite_Volume", 150, 10),
        ]

        records: List[Dict[str, Any]] = []
        for role_name, p_df, b_col in [("Batting", bat_df, "deliveries_faced"), ("Bowling", bowl_df, "deliveries_bowled")]:
            total_players = len(p_df)
            for spec_name, min_hp, min_m in specs:
                qual_mask = (p_df["high_pressure_deliveries"] >= min_hp) & (p_df["matches_played"] >= min_m)
                qual_df = p_df[qual_mask]
                n_qual = len(qual_df)
                n_excl = total_players - n_qual

                mean_balls = float(qual_df[b_col].mean()) if n_qual > 0 else 0.0
                med_balls = float(qual_df[b_col].median()) if n_qual > 0 else 0.0
                iqr_balls = float(qual_df[b_col].quantile(0.75) - qual_df[b_col].quantile(0.25)) if n_qual > 0 else 0.0
                mean_se = float(qual_df["posterior_standard_error"].mean()) if n_qual > 0 else 0.0
                mean_r = float(qual_df["reliability_index_R"].mean()) if n_qual > 0 else 0.0

                dual_fmt = int((qual_df["format_exposure_type"] == "Both_IPL_and_T20I").sum())
                ipl_only = int((qual_df["format_exposure_type"] == "IPL_Only").sum())
                t20i_only = int((qual_df["format_exposure_type"] == "T20I_Only").sum())

                records.append({
                    "role": role_name,
                    "specification_name": spec_name,
                    "min_high_pressure_balls": min_hp,
                    "min_matches": min_m,
                    "total_player_population": total_players,
                    "eligible_player_count": n_qual,
                    "excluded_player_count": n_excl,
                    "eligible_pct": round(n_qual / total_players * 100.0, 1),
                    "mean_total_deliveries": round(mean_balls, 1),
                    "median_total_deliveries": round(med_balls, 1),
                    "iqr_total_deliveries": round(iqr_balls, 1),
                    "average_posterior_se": round(mean_se, 4),
                    "average_reliability_R": round(mean_r, 4),
                    "dual_format_players": dual_fmt,
                    "ipl_only_players": ipl_only,
                    "t20i_only_players": t20i_only,
                    "recommendation_status": "RECOMMENDED_PRIMARY" if spec_name == "Spec_2_Moderate_Primary" else "ALTERNATIVE",
                })

        return pd.DataFrame(records)


class RankingSensitivityAnalyzer:
    """Evaluates rank correlations and sensitivity across alternative ranking models."""

    @staticmethod
    def evaluate(bat_matrix: pd.DataFrame, bowl_matrix: pd.DataFrame) -> pd.DataFrame:
        """Compare Primary Posterior Mean, Lower 95% Credible Bound, and Metric B."""
        records: List[Dict[str, Any]] = []

        for role_name, m_df in [("Batting", bat_matrix), ("Bowling", bowl_matrix)]:
            qual = m_df[m_df["primary_eligible"] == True].copy()
            n_qual = len(qual)

            # Ranks
            rank_primary = qual["primary_rank"].values.astype(float)
            rank_lower = qual["lower_bound_rank"].values.astype(float)
            rank_metric_b = qual["metric_b_rank"].values.astype(float)

            # Comparisons
            for comp_name, r1, r2, v1, v2 in [
                ("Primary_Posterior_vs_Lower_Bound", rank_primary, rank_lower, qual["bayesian_posterior_mean"], qual["ci_95_lower"]),
                ("Primary_Posterior_vs_Metric_B", rank_primary, rank_metric_b, qual["bayesian_posterior_mean"], qual["metric_b_per_pressure_unit"]),
                ("Lower_Bound_vs_Metric_B", rank_lower, rank_metric_b, qual["ci_95_lower"], qual["metric_b_per_pressure_unit"]),
            ]:
                pearson_r = float(np.corrcoef(v1, v2)[0, 1])
                spearman_rho = float(stats.spearmanr(r1, r2).statistic)
                rank_diff = np.abs(r1 - r2)
                mean_shift = float(np.mean(rank_diff))
                med_shift = float(np.median(rank_diff))
                max_shift = int(np.max(rank_diff))
                pct_le_5 = float((rank_diff <= 5).mean() * 100.0)
                pct_le_10 = float((rank_diff <= 10).mean() * 100.0)
                pct_gt_20 = float((rank_diff > 20).mean() * 100.0)

                records.append({
                    "role": role_name,
                    "qualified_sample_size": n_qual,
                    "ranking_comparison": comp_name,
                    "pearson_r": round(pearson_r, 4),
                    "spearman_rho": round(spearman_rho, 4),
                    "mean_absolute_rank_shift": round(mean_shift, 2),
                    "median_rank_shift": round(med_shift, 1),
                    "max_rank_shift": max_shift,
                    "pct_shift_within_5_places": round(pct_le_5, 1),
                    "pct_shift_within_10_places": round(pct_le_10, 1),
                    "pct_shift_greater_20_places": round(pct_gt_20, 1),
                })

        return pd.DataFrame(records)


class FormatComparisonAnalyzer:
    """Evaluates player consistency and performance differences between IPL and T20I."""

    @staticmethod
    def evaluate(bat_df: pd.DataFrame, bowl_df: pd.DataFrame) -> pd.DataFrame:
        """Analyze format breakdown and cross-format performance correlation for dual-format players."""
        records: List[Dict[str, Any]] = []

        for role_name, p_df, b_col in [("Batting", bat_df, "deliveries_faced"), ("Bowling", bowl_df, "deliveries_bowled")]:
            total = len(p_df)
            dual = p_df[p_df["format_exposure_type"] == "Both_IPL_and_T20I"]
            ipl_only = p_df[p_df["format_exposure_type"] == "IPL_Only"]
            t20i_only = p_df[p_df["format_exposure_type"] == "T20I_Only"]

            # Dual format players with substantial sample in both (>= 30 balls in each format)
            dual_well_sampled = dual[(dual["ipl_deliveries"] >= 30) & (dual["t20i_deliveries"] >= 30)]

            records.append({
                "role": role_name,
                "total_players": total,
                "dual_format_players_count": len(dual),
                "dual_format_pct": round(len(dual) / total * 100.0, 1),
                "ipl_only_players_count": len(ipl_only),
                "ipl_only_pct": round(len(ipl_only) / total * 100.0, 1),
                "t20i_only_players_count": len(t20i_only),
                "t20i_only_pct": round(len(t20i_only) / total * 100.0, 1),
                "dual_format_established_sample_count": len(dual_well_sampled),
                "primary_qualified_dual_format": int((dual["primary_eligible"] == True).sum()),
                "primary_qualified_ipl_only": int((ipl_only["primary_eligible"] == True).sum()),
                "primary_qualified_t20i_only": int((t20i_only["primary_eligible"] == True).sum()),
            })

        return pd.DataFrame(records)


class DecisionMatrixBuilder:
    """Builds transparent player decision matrices with primary ranks, sensitivity ranks, and decision tiers."""

    @staticmethod
    def build_matrix(metrics_df: pd.DataFrame) -> pd.DataFrame:
        """Assign ranks and actionable decision tiers."""
        df = metrics_df.copy()

        # Separate qualified from disqualified
        qual_mask = df["primary_eligible"] == True
        qual = df[qual_mask].copy()

        # Primary Rank: by Bayesian Posterior Mean descending (tie-broken by lower posterior SE, then higher HP balls)
        qual = qual.sort_values(
            by=["bayesian_posterior_mean", "posterior_standard_error", "high_pressure_deliveries"],
            ascending=[False, True, False],
        )
        qual["primary_rank"] = np.arange(1, len(qual) + 1, dtype=int)

        # Sensitivity Rank 1: by Conservative Lower Bound (ci_95_lower) descending
        qual_lb = qual.sort_values(
            by=["ci_95_lower", "posterior_standard_error", "high_pressure_deliveries"],
            ascending=[False, True, False],
        )
        qual_lb["lower_bound_rank"] = np.arange(1, len(qual_lb) + 1, dtype=int)
        qual["lower_bound_rank"] = qual_lb["lower_bound_rank"]

        # Sensitivity Rank 2: by Pressure Rate Efficiency (metric_b) descending
        qual_mb = qual.sort_values(
            by=["metric_b_per_pressure_unit", "high_pressure_deliveries"],
            ascending=[False, False],
        )
        qual_mb["metric_b_rank"] = np.arange(1, len(qual_mb) + 1, dtype=int)
        qual["metric_b_rank"] = qual_mb["metric_b_rank"]

        n_qual = len(qual)
        # Assign Actionable Decision Tiers
        tiers = []
        for _, row in qual.iterrows():
            rk = row["primary_rank"]
            post_m = row["bayesian_posterior_mean"]
            rel_r = row["reliability_index_R"]

            if rk <= max(10, int(0.10 * n_qual)) and rel_r >= 0.50:
                tier = "Tier_1_Elite_Reliable"
            elif rk <= int(0.30 * n_qual) and post_m > 0.02:
                tier = "Tier_2_High_Impact_Specialist"
            elif post_m > 0.0:
                tier = "Tier_3_Solid_Contributor"
            else:
                tier = "Tier_4_Replacement_Level"
            tiers.append(tier)

        qual["decision_tier"] = tiers

        # For disqualified players, rank is NaN and tier reflects reason
        disqual = df[~qual_mask].copy()
        disqual["primary_rank"] = np.nan
        disqual["lower_bound_rank"] = np.nan
        disqual["metric_b_rank"] = np.nan

        disqual_tiers = []
        for _, row in disqual.iterrows():
            hp = row["high_pressure_deliveries"]
            post_m = row["bayesian_posterior_mean"]
            if hp >= 20 and post_m > 0.02:
                disqual_tiers.append("Subthreshold_Developing_Talent")
            else:
                disqual_tiers.append("Subthreshold_Low_Sample")

        disqual["decision_tier"] = disqual_tiers

        # Recombine while maintaining consistent order
        full = pd.concat([qual, disqual], ignore_index=True)
        # Sort qualified by primary_rank first, disqualified by posterior_mean second
        full = full.sort_values(
            by=["primary_eligible", "primary_rank", "bayesian_posterior_mean"],
            ascending=[False, True, False]
        ).reset_index(drop=True)

        return full


class Visualizer:
    """Generates publication-quality charts for Phase 5 Player Decision Matrix."""

    @staticmethod
    def generate_all_figures(
        bat_matrix: pd.DataFrame,
        bowl_matrix: pd.DataFrame,
        elig_df: pd.DataFrame,
        sens_df: pd.DataFrame,
        output_dir: str | Path = "outputs/player_selection/figures",
    ) -> List[Path]:
        """Generate the 6 required publication-quality figures."""
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        saved_paths: List[Path] = []

        sns.set_theme(style="whitegrid", palette="muted")
        plt.rcParams.update({"font.sans-serif": "Arial", "font.family": "sans-serif"})

        # ------------------ FIGURE 1: BATTER PERFORMANCE VS UNCERTAINTY ------------------
        fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
        qual_bat = bat_matrix[bat_matrix["primary_eligible"] == True].copy()
        sub_bat = bat_matrix[bat_matrix["primary_eligible"] == False].copy()

        ax.errorbar(
            qual_bat["bayesian_posterior_mean"],
            qual_bat["deliveries_faced"],
            xerr=1.95996 * qual_bat["posterior_standard_error"],
            fmt="o",
            color="#1f77b4",
            ecolor="#aec7e8",
            elinewidth=1.2,
            capsize=2,
            alpha=0.75,
            label=f"Qualified Batters (N={len(qual_bat)})",
        )
        ax.scatter(
            sub_bat["bayesian_posterior_mean"],
            sub_bat["deliveries_faced"],
            color="#7f7f7f",
            alpha=0.35,
            s=15,
            label=f"Sub-threshold Batters (N={len(sub_bat)})",
        )
        ax.axvline(0.0, color="red", linestyle="--", linewidth=1.2, label="League Baseline (0.0 RAA/ball)")
        ax.set_xlabel("Empirical Bayes Posterior Mean (Runs Above Average per Ball)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Deliveries Faced (Official Scope 2022–2026)", fontsize=11, fontweight="bold")
        ax.set_title("Batter Reliability: Posterior Performance vs 95% Credible Interval", fontsize=13, fontweight="bold", pad=12)
        ax.set_yscale("log")
        ax.legend(frameon=True, loc="upper left")
        plt.tight_layout()
        p1 = out_p / "batter_performance_uncertainty.png"
        fig.savefig(p1)
        plt.close(fig)
        saved_paths.append(p1)

        # ------------------ FIGURE 2: BOWLER PERFORMANCE VS UNCERTAINTY ------------------
        fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
        qual_bowl = bowl_matrix[bowl_matrix["primary_eligible"] == True].copy()
        sub_bowl = bowl_matrix[bowl_matrix["primary_eligible"] == False].copy()

        ax.errorbar(
            qual_bowl["bayesian_posterior_mean"],
            qual_bowl["deliveries_bowled"],
            xerr=1.95996 * qual_bowl["posterior_standard_error"],
            fmt="o",
            color="#2ca02c",
            ecolor="#98df8a",
            elinewidth=1.2,
            capsize=2,
            alpha=0.75,
            label=f"Qualified Bowlers (N={len(qual_bowl)})",
        )
        ax.scatter(
            sub_bowl["bayesian_posterior_mean"],
            sub_bowl["deliveries_bowled"],
            color="#7f7f7f",
            alpha=0.35,
            s=15,
            label=f"Sub-threshold Bowlers (N={len(sub_bowl)})",
        )
        ax.axvline(0.0, color="red", linestyle="--", linewidth=1.2, label="League Baseline (0.0 RAA/ball)")
        ax.set_xlabel("Empirical Bayes Posterior Mean (Runs Suppressed & Wickets per Ball)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Deliveries Bowled (Official Scope 2022–2026)", fontsize=11, fontweight="bold")
        ax.set_title("Bowler Reliability: Posterior Performance vs 95% Credible Interval", fontsize=13, fontweight="bold", pad=12)
        ax.set_yscale("log")
        ax.legend(frameon=True, loc="upper left")
        plt.tight_layout()
        p2 = out_p / "bowler_performance_uncertainty.png"
        fig.savefig(p2)
        plt.close(fig)
        saved_paths.append(p2)

        # ------------------ FIGURE 3: PRESSURE CONTRIBUTION DISTRIBUTION ------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
        sns.kdeplot(qual_bat["metric_a_per_delivery"], ax=ax1, color="#1f77b4", fill=True, label="Batting Metric A (Per Ball)")
        sns.kdeplot(qual_bat["metric_b_per_pressure_unit"], ax=ax1, color="#aec7e8", fill=True, linestyle="--", label="Batting Metric B (Per Pressure Unit)")
        ax1.axvline(0.0, color="red", linestyle=":", linewidth=1.2)
        ax1.set_xlabel("Contribution Value (Runs/Unit)", fontsize=10, fontweight="bold")
        ax1.set_title("Batting Contextual Distribution (Metric A vs Metric B)", fontsize=11, fontweight="bold")
        ax1.legend()

        sns.kdeplot(qual_bowl["metric_a_per_delivery"], ax=ax2, color="#2ca02c", fill=True, label="Bowling Metric A (Per Ball)")
        sns.kdeplot(qual_bowl["metric_b_per_pressure_unit"], ax=ax2, color="#98df8a", fill=True, linestyle="--", label="Bowling Metric B (Per Pressure Unit)")
        ax2.axvline(0.0, color="red", linestyle=":", linewidth=1.2)
        ax2.set_xlabel("Contribution Value (Runs/Unit)", fontsize=10, fontweight="bold")
        ax2.set_title("Bowling Contextual Distribution (Metric A vs Metric B)", fontsize=11, fontweight="bold")
        ax2.legend()
        plt.tight_layout()
        p3 = out_p / "pressure_contribution_distribution.png"
        fig.savefig(p3)
        plt.close(fig)
        saved_paths.append(p3)

        # ------------------ FIGURE 4: SAMPLE SIZE VS POSTERIOR UNCERTAINTY ------------------
        fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
        ax.scatter(bat_matrix["deliveries_faced"], bat_matrix["posterior_standard_error"], color="#1f77b4", alpha=0.6, s=25, label="Batters")
        ax.scatter(bowl_matrix["deliveries_bowled"], bowl_matrix["posterior_standard_error"], color="#2ca02c", alpha=0.6, s=25, label="Bowlers")
        ax.set_xscale("log")
        ax.set_xlabel("Total Deliveries Sample Size (Log Scale)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Posterior Standard Error (SE)", fontsize=11, fontweight="bold")
        ax.set_title("Empirical Bayes Shrinkage: Sample Size vs Posterior Uncertainty (1/√n Decay)", fontsize=13, fontweight="bold", pad=12)
        ax.legend(frameon=True)
        plt.tight_layout()
        p4 = out_p / "sample_size_vs_posterior_uncertainty.png"
        fig.savefig(p4)
        plt.close(fig)
        saved_paths.append(p4)

        # ------------------ FIGURE 5: ELIGIBILITY COVERAGE SURVIVAL CURVE ------------------
        fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
        hp_thresholds = [10, 20, 30, 40, 50, 60, 75, 100, 125, 150]
        bat_surv = [int(((bat_matrix["high_pressure_deliveries"] >= th) & (bat_matrix["matches_played"] >= 5)).sum()) for th in hp_thresholds]
        bowl_surv = [int(((bowl_matrix["high_pressure_deliveries"] >= th) & (bowl_matrix["matches_played"] >= 5)).sum()) for th in hp_thresholds]

        ax.plot(hp_thresholds, bat_surv, marker="o", linewidth=2.0, color="#1f77b4", label="Batters (Min Matches ≥ 5)")
        ax.plot(hp_thresholds, bowl_surv, marker="s", linewidth=2.0, color="#2ca02c", label="Bowlers (Min Matches ≥ 5)")
        ax.axvline(60, color="orange", linestyle="--", linewidth=1.5, label="Recommended Primary Threshold (60 HP Balls)")
        ax.set_xlabel("High-Pressure Deliveries Threshold (tau ≥ 0.65)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Surviving Eligible Player Count", fontsize=11, fontweight="bold")
        ax.set_title("Eligibility Sensitivity: Player Retention vs Sample Stringency", fontsize=13, fontweight="bold", pad=12)
        ax.legend(frameon=True)
        plt.tight_layout()
        p5 = out_p / "eligibility_coverage_curve.png"
        fig.savefig(p5)
        plt.close(fig)
        saved_paths.append(p5)

        # ------------------ FIGURE 6: METRIC RANKING SENSITIVITY ------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
        ax1.scatter(qual_bat["primary_rank"], qual_bat["lower_bound_rank"], color="#1f77b4", alpha=0.7, s=30, label="Batters (Primary vs Lower Bound)")
        ax1.plot([1, len(qual_bat)], [1, len(qual_bat)], color="black", linestyle="--", linewidth=1.0)
        ax1.set_xlabel("Primary Rank (Posterior Mean)", fontsize=10, fontweight="bold")
        ax1.set_ylabel("Conservative Rank (Lower 95% Credible Bound)", fontsize=10, fontweight="bold")
        ax1.set_title("Batting Rank Sensitivity: Primary vs Risk-Averse Bound", fontsize=11, fontweight="bold")
        ax1.legend()

        ax2.scatter(qual_bowl["primary_rank"], qual_bowl["lower_bound_rank"], color="#2ca02c", alpha=0.7, s=30, label="Bowlers (Primary vs Lower Bound)")
        ax2.plot([1, len(qual_bowl)], [1, len(qual_bowl)], color="black", linestyle="--", linewidth=1.0)
        ax2.set_xlabel("Primary Rank (Posterior Mean)", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Conservative Rank (Lower 95% Credible Bound)", fontsize=10, fontweight="bold")
        ax2.set_title("Bowling Rank Sensitivity: Primary vs Risk-Averse Bound", fontsize=11, fontweight="bold")
        ax2.legend()
        plt.tight_layout()
        p6 = out_p / "metric_ranking_sensitivity.png"
        fig.savefig(p6)
        plt.close(fig)
        saved_paths.append(p6)

        logger.info("Successfully generated and saved all 6 figures to %s", out_p)
        return saved_paths
