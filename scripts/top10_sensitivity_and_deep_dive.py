"""
Comprehensive Top 10 Sensitivity and Deep-Dive Analysis for Phase 7.2
SupeRR Selector Season 2
"""
import json
import os
import numpy as np
import pandas as pd

def run_deep_dive_analysis():
    print("Starting deep-dive calculations...")
    os.makedirs("outputs/research", exist_ok=True)

    # 1. Load data
    bdm = pd.read_csv("outputs/player_selection/batter_decision_matrix.csv")
    bowdm = pd.read_csv("outputs/player_selection/bowler_decision_matrix.csv")
    b_cv = pd.read_csv("data/processed/batting_contextual_value.csv", low_memory=False)
    bow_cv = pd.read_csv("data/processed/bowling_contextual_value.csv", low_memory=False)
    ms = pd.read_csv("data/processed/match_state_features.csv", low_memory=False)
    deliveries_df = pd.read_csv("data/processed/official_ipl_t20i_deliveries.csv", low_memory=False)

    bow_cv["bowling_type"] = deliveries_df["bowling_type"]
    bow_cv["match_format"] = ms["match_format"]
    bow_cv["innings_phase"] = ms["innings_phase"]
    bow_cv["overid"] = ms["overid"]
    bow_cv["innings"] = ms["innings"]

    # -------------------------------------------------------------
    # Investigation 4: Stricter Eligibility Thresholds (90, 120, 150 HP balls)
    # -------------------------------------------------------------
    print("Investigation 4: Stricter Eligibility Thresholds...")
    thresholds = [60, 90, 120, 150]
    
    # Batters
    batter_thresh_results = []
    for t in thresholds:
        qual = bdm[(bdm["high_pressure_deliveries"] >= t) & (bdm["matches_played"] >= 5)].copy()
        qual = qual.sort_values("bayesian_posterior_mean", ascending=False).reset_index(drop=True)
        qual["rank_at_thresh"] = qual.index + 1
        
        top10_at_t = qual.head(10)[["rank_at_thresh", "player_id", "player_name", "bayesian_posterior_mean", "high_pressure_deliveries", "matches_played"]]
        top10_at_t["threshold_hp_balls"] = t
        batter_thresh_results.append(top10_at_t)

    df_batter_thresh = pd.concat(batter_thresh_results, ignore_index=True)
    df_batter_thresh.to_csv("outputs/research/top10_batters_threshold_sensitivity.csv", index=False)

    # Bowlers
    bowler_thresh_results = []
    for t in thresholds:
        qual = bowdm[(bowdm["high_pressure_deliveries"] >= t) & (bowdm["matches_played"] >= 5)].copy()
        qual = qual.sort_values("bayesian_posterior_mean", ascending=False).reset_index(drop=True)
        qual["rank_at_thresh"] = qual.index + 1
        
        top10_at_t = qual.head(10)[["rank_at_thresh", "player_id", "player_name", "bayesian_posterior_mean", "high_pressure_deliveries", "matches_played"]]
        top10_at_t["threshold_hp_balls"] = t
        bowler_thresh_results.append(top10_at_t)

    df_bowler_thresh = pd.concat(bowler_thresh_results, ignore_index=True)
    df_bowler_thresh.to_csv("outputs/research/top10_bowlers_threshold_sensitivity.csv", index=False)

    # -------------------------------------------------------------
    # Investigation 5: Alternate Pressure Cutoffs (0.55, 0.60, 0.65)
    # -------------------------------------------------------------
    print("Investigation 5: Alternate Pressure Cutoffs...")
    # Calculate for batters
    p_cutoffs = [0.55, 0.60, 0.65]
    b_pressure_cutoffs = []
    
    top10_batters_ids = [6396, 1699, 6281, 4260, 1318, 5039, 7897, 4708, 6726, 143]
    for pid in top10_batters_ids:
        p_balls = b_cv[b_cv["canonical_striker_id"] == pid]
        p_name = p_balls["canonical_striker_name"].iloc[0] if len(p_balls) > 0 else "Unknown"
        row_dict = {"player_id": pid, "player_name": p_name}
        for c in p_cutoffs:
            c_balls = p_balls[p_balls["batting_pressure"] >= c]
            row_dict[f"balls_p_{int(c*100)}"] = len(c_balls)
            row_dict[f"mean_raa_p_{int(c*100)}"] = round(c_balls["unweighted_batting_raa"].mean(), 4) if len(c_balls) > 0 else np.nan
        b_pressure_cutoffs.append(row_dict)
    
    df_b_p_cutoffs = pd.DataFrame(b_pressure_cutoffs)
    df_b_p_cutoffs.to_csv("outputs/research/top10_batters_pressure_cutoff_sensitivity.csv", index=False)

    # Bowlers
    top10_bowlers_ids = [2933, 781, 4722, 6256, 3644, 7920, 8661, 2490, 360, 4900]
    bow_pressure_cutoffs = []
    for pid in top10_bowlers_ids:
        p_balls = bow_cv[bow_cv["canonical_bowler_id"] == pid]
        p_name = p_balls["canonical_bowler_name"].iloc[0] if len(p_balls) > 0 else "Unknown"
        row_dict = {"player_id": pid, "player_name": p_name}
        for c in p_cutoffs:
            c_balls = p_balls[p_balls["bowling_pressure"] >= c]
            row_dict[f"balls_p_{int(c*100)}"] = len(c_balls)
            row_dict[f"mean_raa_p_{int(c*100)}"] = round(c_balls["unweighted_bowling_raa"].mean(), 4) if len(c_balls) > 0 else np.nan
        bow_pressure_cutoffs.append(row_dict)
    
    df_bow_p_cutoffs = pd.DataFrame(bow_pressure_cutoffs)
    df_bow_p_cutoffs.to_csv("outputs/research/top10_bowlers_pressure_cutoff_sensitivity.csv", index=False)

    # -------------------------------------------------------------
    # Investigation 6: Lower Bound Sorting (Conservative Sorting)
    # -------------------------------------------------------------
    print("Investigation 6: Conservative Lower Bound Sorting...")
    # Batters
    b_qual = bdm[bdm["primary_eligible"] == True].copy()
    b_qual_post = b_qual.sort_values("primary_rank").head(10)
    b_qual_lb = b_qual.sort_values("lower_bound_rank").head(10)
    
    b_comp = []
    for i in range(10):
        p_row = b_qual_post.iloc[i]
        lb_row = b_qual_lb.iloc[i]
        b_comp.append({
            "rank": i + 1,
            "primary_player": p_row["player_name"],
            "primary_post_mean": round(p_row["bayesian_posterior_mean"], 4),
            "primary_post_se": round(p_row["posterior_standard_error"], 4),
            "primary_lb": round(p_row["ci_95_lower"], 4),
            "lb_player": lb_row["player_name"],
            "lb_post_mean": round(lb_row["bayesian_posterior_mean"], 4),
            "lb_post_se": round(lb_row["posterior_standard_error"], 4),
            "lb_value": round(lb_row["ci_95_lower"], 4)
        })
    df_b_comp = pd.DataFrame(b_comp)
    df_b_comp.to_csv("outputs/research/top10_batters_conservative_lb_comparison.csv", index=False)

    # Bowlers
    bow_qual = bowdm[bowdm["primary_eligible"] == True].copy()
    bow_qual_post = bow_qual.sort_values("primary_rank").head(10)
    bow_qual_lb = bow_qual.sort_values("lower_bound_rank").head(10)
    
    bow_comp = []
    for i in range(10):
        p_row = bow_qual_post.iloc[i]
        lb_row = bow_qual_lb.iloc[i]
        bow_comp.append({
            "rank": i + 1,
            "primary_player": p_row["player_name"],
            "primary_post_mean": round(p_row["bayesian_posterior_mean"], 4),
            "primary_post_se": round(p_row["posterior_standard_error"], 4),
            "primary_lb": round(p_row["ci_95_lower"], 4),
            "lb_player": lb_row["player_name"],
            "lb_post_mean": round(lb_row["bayesian_posterior_mean"], 4),
            "lb_post_se": round(lb_row["posterior_standard_error"], 4),
            "lb_value": round(lb_row["ci_95_lower"], 4)
        })
    df_bow_comp = pd.DataFrame(bow_comp)
    df_bow_comp.to_csv("outputs/research/top10_bowlers_conservative_lb_comparison.csv", index=False)

    # -------------------------------------------------------------
    # Investigation 7: Innings Phase Baseline Advantage
    # -------------------------------------------------------------
    print("Investigation 7: Innings Phase Baseline Advantage...")
    phase_stats = []
    for ph in ["Powerplay", "Middle", "Death"]:
        sub_b = b_cv[ms["innings_phase"] == ph]
        sub_bow = bow_cv[ms["innings_phase"] == ph]
        phase_stats.append({
            "innings_phase": ph,
            "balls": len(sub_b),
            "bat_actual_runs_mean": round(sub_b["actual_batter_runs"].mean(), 4),
            "bat_expected_runs_mean": round(sub_b["expected_batter_runs"].mean(), 4),
            "bat_scoring_raa_mean": round(sub_b["scoring_raa"].mean(), 6),
            "bat_dismissal_cost_mean": round(sub_b["dismissal_cost"].mean(), 4),
            "bat_unweighted_raa_mean": round(sub_b["unweighted_batting_raa"].mean(), 6),
            "bat_unweighted_raa_std": round(sub_b["unweighted_batting_raa"].std(), 4),
            "bat_pressure_mean": round(sub_b["batting_pressure"].mean(), 4),
            "bat_hp_balls_share": round((sub_b["batting_pressure"] >= 0.65).mean(), 4),
            "bow_actual_conceded_mean": round(sub_bow["actual_runs_conceded"].mean(), 4),
            "bow_expected_conceded_mean": round(sub_bow["expected_runs_conceded"].mean(), 4),
            "bow_suppression_raa_mean": round(sub_bow["suppression_raa"].mean(), 6),
            "bow_wicket_gain_mean": round(sub_bow["wicket_gain"].mean(), 4),
            "bow_unweighted_raa_mean": round(sub_bow["unweighted_bowling_raa"].mean(), 6),
            "bow_unweighted_raa_std": round(sub_bow["unweighted_bowling_raa"].std(), 4),
            "bow_pressure_mean": round(sub_bow["bowling_pressure"].mean(), 4),
            "bow_hp_balls_share": round((sub_bow["bowling_pressure"] >= 0.65).mean(), 4),
        })
    df_phase_stats = pd.DataFrame(phase_stats)
    df_phase_stats.to_csv("outputs/research/innings_phase_baseline_advantage_audit.csv", index=False)

    # -------------------------------------------------------------
    # Investigation 8: Death Overs Granularity (16-18 vs 19-20)
    # -------------------------------------------------------------
    print("Investigation 8: Death Overs Granularity (16-18 vs 19-20)...")
    death_granularity = []
    for ov_group, ov_list in [("Early_Death_Overs_16_18", [16, 17, 18]), ("Late_Death_Overs_19_20", [19, 20])]:
        mask = ms["overid"].isin(ov_list)
        sub_b = b_cv[mask]
        sub_bow = bow_cv[mask]
        death_granularity.append({
            "over_group": ov_group,
            "overs_included": str(ov_list),
            "balls": len(sub_b),
            "bat_run_rate_per_over": round(sub_b["actual_batter_runs"].mean() * 6.0, 2),
            "bat_expected_run_rate": round(sub_b["expected_batter_runs"].mean() * 6.0, 2),
            "bat_dismissal_rate_per_ball": round(sub_b["actual_striker_dismissed"].mean(), 4),
            "bat_mean_pressure": round(sub_b["batting_pressure"].mean(), 4),
            "bat_hp_balls_share": round((sub_b["batting_pressure"] >= 0.65).mean(), 4),
            "bow_conceded_rate_per_over": round(sub_bow["actual_runs_conceded"].mean() * 6.0, 2),
            "bow_expected_conceded_rate": round(sub_bow["expected_runs_conceded"].mean() * 6.0, 2),
            "bow_wicket_rate_per_ball": round(sub_bow["actual_bowler_wicket"].mean(), 4),
            "bow_mean_pressure": round(sub_bow["bowling_pressure"].mean(), 4),
            "bow_hp_balls_share": round((sub_bow["bowling_pressure"] >= 0.65).mean(), 4),
        })
    df_death_granularity = pd.DataFrame(death_granularity)
    df_death_granularity.to_csv("outputs/research/death_overs_granularity_audit.csv", index=False)

    # Player-level breakdown in 16-18 vs 19-20 for Top 10
    death_player_breakdown = []
    for pid in top10_batters_ids:
        p_balls = b_cv[b_cv["canonical_striker_id"] == pid]
        p_name = p_balls["canonical_striker_name"].iloc[0]
        b_16_18 = p_balls[p_balls["overid"].isin([16, 17, 18])]
        b_19_20 = p_balls[p_balls["overid"].isin([19, 20])]
        death_player_breakdown.append({
            "role": "Batter",
            "player_id": pid,
            "player_name": p_name,
            "balls_16_18": len(b_16_18),
            "runs_16_18": b_16_18["actual_batter_runs"].sum() if len(b_16_18) > 0 else 0,
            "sr_16_18": round(b_16_18["actual_batter_runs"].sum() / len(b_16_18) * 100, 1) if len(b_16_18) > 0 else np.nan,
            "mean_raa_16_18": round(b_16_18["unweighted_batting_raa"].mean(), 4) if len(b_16_18) > 0 else np.nan,
            "balls_19_20": len(b_19_20),
            "runs_19_20": b_19_20["actual_batter_runs"].sum() if len(b_19_20) > 0 else 0,
            "sr_19_20": round(b_19_20["actual_batter_runs"].sum() / len(b_19_20) * 100, 1) if len(b_19_20) > 0 else np.nan,
            "mean_raa_19_20": round(b_19_20["unweighted_batting_raa"].mean(), 4) if len(b_19_20) > 0 else np.nan,
        })
    df_death_player_breakdown = pd.DataFrame(death_player_breakdown)
    df_death_player_breakdown.to_csv("outputs/research/top10_batters_death_granularity.csv", index=False)

    # -------------------------------------------------------------
    # Investigation 9: Spinner vs Pace Bowler Rankings
    # -------------------------------------------------------------
    print("Investigation 9: Spinner vs Pace Bowlers...")
    spin_pace_breakdown = []
    for pid in top10_bowlers_ids:
        p_balls = bow_cv[bow_cv["canonical_bowler_id"] == pid]
        p_name = p_balls["canonical_bowler_name"].iloc[0]
        b_types = p_balls["bowling_type"].dropna().unique().tolist()
        style = "Spin" if any(s in " ".join(b_types).lower() for s in ["spin", "break", "orthodox", "chinaman", "slow"]) else "Pace"
        
        # Format breakdown
        ipl_balls = p_balls[p_balls["match_format"] == "T20"]
        t20i_balls = p_balls[p_balls["match_format"] == "T20I"]

        # Phase breakdown
        pp_balls = p_balls[p_balls["innings_phase"] == "Powerplay"]
        mid_balls = p_balls[p_balls["innings_phase"] == "Middle"]
        death_balls = p_balls[p_balls["innings_phase"] == "Death"]

        # Innings breakdown
        inn1_balls = p_balls[p_balls["innings"] == 1]
        inn2_balls = p_balls[p_balls["innings"] == 2]

        spin_pace_breakdown.append({
            "player_id": pid,
            "player_name": p_name,
            "bowling_style": style,
            "total_balls": len(p_balls),
            "ipl_balls": len(ipl_balls),
            "ipl_balls_pct": round(len(ipl_balls) / len(p_balls) * 100, 1),
            "t20i_balls": len(t20i_balls),
            "t20i_balls_pct": round(len(t20i_balls) / len(p_balls) * 100, 1),
            "powerplay_pct": round(len(pp_balls) / len(p_balls) * 100, 1),
            "middle_pct": round(len(mid_balls) / len(p_balls) * 100, 1),
            "death_pct": round(len(death_balls) / len(p_balls) * 100, 1),
            "inn1_pct": round(len(inn1_balls) / len(p_balls) * 100, 1),
            "inn2_pct": round(len(inn2_balls) / len(p_balls) * 100, 1),
            "econ_rate_overall": round(p_balls["actual_runs_conceded"].sum() / (len(p_balls) / 6.0), 2),
            "wickets_overall": int(p_balls["actual_bowler_wicket"].sum()),
            "suppression_raa_sum": round(p_balls["suppression_raa"].sum(), 2),
            "wicket_gain_sum": round(p_balls["wicket_gain"].sum(), 2),
            "mean_pressure": round(p_balls["bowling_pressure"].mean(), 4),
            "hp_balls_share": round((p_balls["bowling_pressure"] >= 0.65).mean(), 4),
        })
    df_spin_pace = pd.DataFrame(spin_pace_breakdown)
    df_spin_pace.to_csv("outputs/research/top10_bowlers_spin_vs_pace_audit.csv", index=False)

    print("All deep dive calculations complete and CSVs saved.")

if __name__ == "__main__":
    run_deep_dive_analysis()
