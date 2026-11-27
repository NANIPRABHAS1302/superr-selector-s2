"""Script to build and export Phase 5 Player Decision Matrix and Visualizations.

Executes:
1. PlayerMetricsBuilder -> batter_player_metrics.csv, bowler_player_metrics.csv
2. DecisionMatrixBuilder -> batter_decision_matrix.csv, bowler_decision_matrix.csv
3. EligibilitySensitivityAnalyzer -> eligibility_sensitivity.csv
4. RankingSensitivityAnalyzer -> ranking_sensitivity.csv
5. FormatComparisonAnalyzer -> format_comparison.csv
6. Visualizer -> 6 publication-quality figures
7. Export comprehensive selection_summary.json
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.superr_selector.player_selection import (
    DecisionMatrixBuilder,
    EligibilitySensitivityAnalyzer,
    FormatComparisonAnalyzer,
    PlayerMetricsBuilder,
    RankingSensitivityAnalyzer,
    Visualizer,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("build_player_decision_matrix")


def main() -> None:
    logger.info("Initializing Phase 5 Player Decision Matrix Pipeline...")

    output_dir = PROJECT_ROOT / "outputs" / "player_selection"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build Player Metrics
    logger.info("Step 1: Building player metrics from delivery and posterior data...")
    builder = PlayerMetricsBuilder(
        deliveries_path=PROJECT_ROOT / "data/processed/official_ipl_t20i_deliveries.csv",
        state_path=PROJECT_ROOT / "data/processed/match_state_features.csv",
        bat_cval_path=PROJECT_ROOT / "data/processed/batting_contextual_value.csv",
        bowl_cval_path=PROJECT_ROOT / "data/processed/bowling_contextual_value.csv",
        bat_post_path=PROJECT_ROOT / "outputs/reliability/batter_posterior_summary.csv",
        bowl_post_path=PROJECT_ROOT / "outputs/reliability/bowler_posterior_summary.csv",
    )
    bat_metrics, bowl_metrics = builder.build_all_metrics()

    bat_metrics_path = output_dir / "batter_player_metrics.csv"
    bowl_metrics_path = output_dir / "bowler_player_metrics.csv"
    bat_metrics.to_csv(bat_metrics_path, index=False)
    bowl_metrics.to_csv(bowl_metrics_path, index=False)
    logger.info("Saved batter metrics (%d rows) to %s", len(bat_metrics), bat_metrics_path)
    logger.info("Saved bowler metrics (%d rows) to %s", len(bowl_metrics), bowl_metrics_path)

    # 2. Build Decision Matrices
    logger.info("Step 2: Assigning primary and sensitivity ranks and decision tiers...")
    bat_matrix = DecisionMatrixBuilder.build_matrix(bat_metrics)
    bowl_matrix = DecisionMatrixBuilder.build_matrix(bowl_metrics)

    bat_matrix_path = output_dir / "batter_decision_matrix.csv"
    bowl_matrix_path = output_dir / "bowler_decision_matrix.csv"
    bat_matrix.to_csv(bat_matrix_path, index=False)
    bowl_matrix.to_csv(bowl_matrix_path, index=False)
    logger.info("Saved batter decision matrix (%d rows) to %s", len(bat_matrix), bat_matrix_path)
    logger.info("Saved bowler decision matrix (%d rows) to %s", len(bowl_matrix), bowl_matrix_path)

    # 3. Evaluate Eligibility Sensitivity
    logger.info("Step 3: Evaluating sample-size eligibility thresholds...")
    elig_df = EligibilitySensitivityAnalyzer.evaluate(bat_metrics, bowl_metrics)
    elig_path = output_dir / "eligibility_sensitivity.csv"
    elig_df.to_csv(elig_path, index=False)
    logger.info("Saved eligibility sensitivity analysis to %s", elig_path)

    # 4. Evaluate Ranking Sensitivity
    logger.info("Step 4: Evaluating ranking model sensitivity and rank correlations...")
    sens_df = RankingSensitivityAnalyzer.evaluate(bat_matrix, bowl_matrix)
    sens_path = output_dir / "ranking_sensitivity.csv"
    sens_df.to_csv(sens_path, index=False)
    logger.info("Saved ranking sensitivity analysis to %s", sens_path)

    # 5. Evaluate Format Comparison
    logger.info("Step 5: Evaluating format exposure and IPL vs T20I dynamics...")
    fmt_df = FormatComparisonAnalyzer.evaluate(bat_metrics, bowl_metrics)
    fmt_path = output_dir / "format_comparison.csv"
    fmt_df.to_csv(fmt_path, index=False)
    logger.info("Saved format comparison analysis to %s", fmt_path)

    # 6. Generate Figures
    logger.info("Step 6: Generating 6 publication-quality figures...")
    saved_figs = Visualizer.generate_all_figures(
        bat_matrix=bat_matrix,
        bowl_matrix=bowl_matrix,
        elig_df=elig_df,
        sens_df=sens_df,
        output_dir=figures_dir,
    )
    for fig_p in saved_figs:
        logger.info("Saved figure: %s", fig_p.name)

    # 7. Generate Selection Summary JSON
    logger.info("Step 7: Compiling executive selection summary JSON...")
    qual_bat = bat_matrix[bat_matrix["primary_eligible"] == True]
    qual_bowl = bowl_matrix[bowl_matrix["primary_eligible"] == True]

    summary = {
        "pipeline_phase": "Phase 5 - Composite Index Construction & Player Decision Matrix",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "competitions": ["IPL", "T20I"],
            "period": "2022-2026",
            "total_official_deliveries": 193988,
            "developmental_included": False,
            "super_overs_included": False,
        },
        "populations": {
            "batters": {
                "total_unique_players": len(bat_matrix),
                "primary_qualified_spec2": len(qual_bat),
                "disqualified_count": len(bat_matrix) - len(qual_bat),
                "qualification_rate_pct": round(len(qual_bat) / len(bat_matrix) * 100.0, 2),
                "tier_1_elite_count": int((qual_bat["decision_tier"] == "Tier_1_Elite_Reliable").sum()),
                "tier_2_specialist_count": int((qual_bat["decision_tier"] == "Tier_2_High_Impact_Specialist").sum()),
                "tier_3_solid_count": int((qual_bat["decision_tier"] == "Tier_3_Solid_Contributor").sum()),
                "tier_4_replacement_count": int((qual_bat["decision_tier"] == "Tier_4_Replacement_Level").sum()),
                "top_5_posterior_mean": [
                    {
                        "rank": int(r["primary_rank"]),
                        "player_name": r["player_name"],
                        "player_id": r["player_id"],
                        "posterior_mean": float(r["bayesian_posterior_mean"]),
                        "posterior_se": float(r["posterior_standard_error"]),
                        "ci_95_lower": float(r["ci_95_lower"]),
                        "reliability_R": float(r["reliability_index_R"]),
                        "deliveries_faced": int(r["deliveries_faced"]),
                        "hp_deliveries": int(r["high_pressure_deliveries"]),
                        "tier": r["decision_tier"],
                    }
                    for _, r in qual_bat.head(5).iterrows()
                ],
            },
            "bowlers": {
                "total_unique_players": len(bowl_matrix),
                "primary_qualified_spec2": len(qual_bowl),
                "disqualified_count": len(bowl_matrix) - len(qual_bowl),
                "qualification_rate_pct": round(len(qual_bowl) / len(bowl_matrix) * 100.0, 2),
                "tier_1_elite_count": int((qual_bowl["decision_tier"] == "Tier_1_Elite_Reliable").sum()),
                "tier_2_specialist_count": int((qual_bowl["decision_tier"] == "Tier_2_High_Impact_Specialist").sum()),
                "tier_3_solid_count": int((qual_bowl["decision_tier"] == "Tier_3_Solid_Contributor").sum()),
                "tier_4_replacement_count": int((qual_bowl["decision_tier"] == "Tier_4_Replacement_Level").sum()),
                "top_5_posterior_mean": [
                    {
                        "rank": int(r["primary_rank"]),
                        "player_name": r["player_name"],
                        "player_id": r["player_id"],
                        "posterior_mean": float(r["bayesian_posterior_mean"]),
                        "posterior_se": float(r["posterior_standard_error"]),
                        "ci_95_lower": float(r["ci_95_lower"]),
                        "reliability_R": float(r["reliability_index_R"]),
                        "deliveries_bowled": int(r["deliveries_bowled"]),
                        "hp_deliveries": int(r["high_pressure_deliveries"]),
                        "tier": r["decision_tier"],
                    }
                    for _, r in qual_bowl.head(5).iterrows()
                ],
            },
        },
        "eligibility_threshold_specifications": {
            "spec_1_lenient": {"min_hp_balls": 30, "min_matches": 5},
            "spec_2_moderate_primary": {"min_hp_balls": 60, "min_matches": 5, "recommended": True},
            "spec_3_strict": {"min_hp_balls": 100, "min_matches": 8},
        },
        "sensitivity_correlations": {
            "batting_primary_vs_lower_bound_spearman": float(
                sens_df.loc[
                    (sens_df["role"] == "Batting") & (sens_df["ranking_comparison"] == "Primary_Posterior_vs_Lower_Bound"),
                    "spearman_rho",
                ].values[0]
            ),
            "batting_primary_vs_metric_b_spearman": float(
                sens_df.loc[
                    (sens_df["role"] == "Batting") & (sens_df["ranking_comparison"] == "Primary_Posterior_vs_Metric_B"),
                    "spearman_rho",
                ].values[0]
            ),
            "bowling_primary_vs_lower_bound_spearman": float(
                sens_df.loc[
                    (sens_df["role"] == "Bowling") & (sens_df["ranking_comparison"] == "Primary_Posterior_vs_Lower_Bound"),
                    "spearman_rho",
                ].values[0]
            ),
            "bowling_primary_vs_metric_b_spearman": float(
                sens_df.loc[
                    (sens_df["role"] == "Bowling") & (sens_df["ranking_comparison"] == "Primary_Posterior_vs_Metric_B"),
                    "spearman_rho",
                ].values[0]
            ),
        },
        "figures_generated": [p.name for p in saved_figs],
    }

    summary_path = output_dir / "selection_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved selection summary JSON to %s", summary_path)
    logger.info("Phase 5 Player Decision Matrix Pipeline completed successfully!")


if __name__ == "__main__":
    main()
