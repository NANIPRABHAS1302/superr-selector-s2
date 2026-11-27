"""
Forensic Player Investigation for Phase 7.2: Top 10 Ranking Verification
SupeRR Selector Season 2
"""
import json
import os
import numpy as np
import pandas as pd

def run_forensic_investigation():
    print("Loading authoritative datasets...")
    # 1. Load decision matrices
    bdm = pd.read_csv("outputs/player_selection/batter_decision_matrix.csv")
    bowdm = pd.read_csv("outputs/player_selection/bowler_decision_matrix.csv")

    # 2. Load delivery-level datasets
    deliveries_df = pd.read_csv("data/processed/official_ipl_t20i_deliveries.csv", low_memory=False)
    match_state = pd.read_csv("data/processed/match_state_features.csv", low_memory=False)
    b_cv = pd.read_csv("data/processed/batting_contextual_value.csv", low_memory=False)
    bow_cv = pd.read_csv("data/processed/bowling_contextual_value.csv", low_memory=False)

    print(f"Deliveries: {len(deliveries_df)}, Match State: {len(match_state)}, Batting CV: {len(b_cv)}, Bowling CV: {len(bow_cv)}")

    # Extract Top 10 Batters and Bowlers
    top10_batters = bdm[bdm["primary_rank"].notna()].sort_values("primary_rank").head(10).copy()
    top10_bowlers = bowdm[bowdm["primary_rank"].notna()].sort_values("primary_rank").head(10).copy()

    top10_batters_ids = top10_batters["player_id"].tolist()
    top10_bowlers_ids = top10_bowlers["player_id"].tolist()

    print(f"Top 10 Batters IDs: {top10_batters_ids}")
    print(f"Top 10 Bowlers IDs: {top10_bowlers_ids}")

    # Add match state features to cv dataframes
    b_cv["season"] = match_state["season"]
    b_cv["match_format"] = match_state["match_format"]
    b_cv["innings_phase"] = match_state["innings_phase"]
    b_cv["overid"] = match_state["overid"]
    b_cv["innings"] = match_state["innings"]

    bow_cv["season"] = match_state["season"]
    bow_cv["match_format"] = match_state["match_format"]
    bow_cv["innings_phase"] = match_state["innings_phase"]
    bow_cv["overid"] = match_state["overid"]
    bow_cv["innings"] = match_state["innings"]
    bow_cv["bowling_type"] = deliveries_df["bowling_type"]

    # -------------------------------------------------------------
    # 1. Generate Detailed Forensic Profile for Batters
    # -------------------------------------------------------------
    print("Generating forensic profiles for Top 10 Batters...")
    batter_profiles = []
    for _, row in top10_batters.iterrows():
        pid = row["player_id"]
        pname = row["player_name"]
        p_deliveries = b_cv[b_cv["canonical_striker_id"] == pid]
        
        # Season exposure
        s_counts = p_deliveries["season"].astype(str).value_counts().to_dict()
        s_2022 = s_counts.get("2022", 0) + s_counts.get("2022/23", 0)
        s_2023 = s_counts.get("2023", 0) + s_counts.get("2023/24", 0)
        s_2024 = s_counts.get("2024", 0) + s_counts.get("2024/25", 0)
        s_2025 = s_counts.get("2025", 0)
        s_2026 = s_counts.get("2026", 0)

        # Phase exposure
        ph_counts = p_deliveries["innings_phase"].value_counts().to_dict()
        ph_pp = ph_counts.get("Powerplay", 0)
        ph_mid = ph_counts.get("Middle", 0)
        ph_death = ph_counts.get("Death", 0)

        # Granular death overs
        ov_16_18 = p_deliveries[p_deliveries["overid"].isin([16, 17, 18])].shape[0]
        ov_19_20 = p_deliveries[p_deliveries["overid"].isin([19, 20])].shape[0]

        # Format exposure
        fmt_counts = p_deliveries["match_format"].value_counts().to_dict()
        f_ipl = fmt_counts.get("T20", 0)
        f_t20i = fmt_counts.get("T20I", 0)

        # Actual vs Expected
        act_runs = p_deliveries["actual_batter_runs"].sum()
        exp_runs = p_deliveries["expected_batter_runs"].sum()
        scoring_raa = p_deliveries["scoring_raa"].sum()
        dismissal_cost = p_deliveries["dismissal_cost"].sum()
        contextual_raa = p_deliveries["unweighted_batting_raa"].sum()
        pw_contextual_val = p_deliveries["pressure_weighted_batting_val"].sum()

        # Pressure counts at various cutoffs
        hp_65 = (p_deliveries["batting_pressure"] >= 0.65).sum()
        hp_60 = (p_deliveries["batting_pressure"] >= 0.60).sum()
        hp_55 = (p_deliveries["batting_pressure"] >= 0.55).sum()

        batter_profiles.append({
            "primary_rank": int(row["primary_rank"]),
            "player_id": int(pid),
            "player_name": pname,
            "decision_tier": row["decision_tier"],
            "posterior_mean": round(float(row["bayesian_posterior_mean"]), 4),
            "posterior_se": round(float(row["posterior_standard_error"]), 4),
            "ci_95_lower": round(float(row["ci_95_lower"]), 4),
            "ci_95_upper": round(float(row["ci_95_upper"]), 4),
            "conservative_lower_bound": round(float(row["ci_95_lower"]), 4),
            "lower_bound_rank": int(row["lower_bound_rank"]) if pd.notna(row["lower_bound_rank"]) else None,
            "reliability_index_R": round(float(row["reliability_index_R"]), 4),
            "shrinkage_factor_B": round(float(row["shrinkage_factor_B"]), 4),
            "matches_played": int(row["matches_played"]),
            "total_balls_faced": len(p_deliveries),
            "hp_balls_p65": int(hp_65),
            "hp_balls_p60": int(hp_60),
            "hp_balls_p55": int(hp_55),
            "balls_2022": int(s_2022),
            "balls_2023": int(s_2023),
            "balls_2024": int(s_2024),
            "balls_2025": int(s_2025),
            "balls_2026": int(s_2026),
            "balls_powerplay": int(ph_pp),
            "balls_middle": int(ph_mid),
            "balls_death": int(ph_death),
            "balls_overs_16_18": int(ov_16_18),
            "balls_overs_19_20": int(ov_19_20),
            "balls_ipl": int(f_ipl),
            "balls_t20i": int(f_t20i),
            "actual_runs": int(act_runs),
            "expected_runs": round(float(exp_runs), 2),
            "scoring_raa": round(float(scoring_raa), 2),
            "dismissal_cost": round(float(dismissal_cost), 2),
            "contextual_raa": round(float(contextual_raa), 2),
            "pressure_weighted_val": round(float(pw_contextual_val), 2),
            "qualifies_spec2_60": bool(hp_65 >= 60 and row["matches_played"] >= 5),
            "qualifies_spec_90": bool(hp_65 >= 90 and row["matches_played"] >= 5),
            "qualifies_spec_120": bool(hp_65 >= 120 and row["matches_played"] >= 5),
            "qualifies_spec_150": bool(hp_65 >= 150 and row["matches_played"] >= 5),
        })

    df_batter_profiles = pd.DataFrame(batter_profiles)

    # -------------------------------------------------------------
    # 2. Generate Detailed Forensic Profile for Bowlers
    # -------------------------------------------------------------
    print("Generating forensic profiles for Top 10 Bowlers...")
    bowler_profiles = []
    for _, row in top10_bowlers.iterrows():
        pid = row["player_id"]
        pname = row["player_name"]
        p_deliveries = bow_cv[bow_cv["canonical_bowler_id"] == pid]
        
        # Season exposure
        s_counts = p_deliveries["season"].astype(str).value_counts().to_dict()
        s_2022 = s_counts.get("2022", 0) + s_counts.get("2022/23", 0)
        s_2023 = s_counts.get("2023", 0) + s_counts.get("2023/24", 0)
        s_2024 = s_counts.get("2024", 0) + s_counts.get("2024/25", 0)
        s_2025 = s_counts.get("2025", 0)
        s_2026 = s_counts.get("2026", 0)

        # Phase exposure
        ph_counts = p_deliveries["innings_phase"].value_counts().to_dict()
        ph_pp = ph_counts.get("Powerplay", 0)
        ph_mid = ph_counts.get("Middle", 0)
        ph_death = ph_counts.get("Death", 0)

        # Granular death overs
        ov_16_18 = p_deliveries[p_deliveries["overid"].isin([16, 17, 18])].shape[0]
        ov_19_20 = p_deliveries[p_deliveries["overid"].isin([19, 20])].shape[0]

        # Format exposure
        fmt_counts = p_deliveries["match_format"].value_counts().to_dict()
        f_ipl = fmt_counts.get("T20", 0)
        f_t20i = fmt_counts.get("T20I", 0)

        # Bowling Style (Spin vs Pace)
        b_types = p_deliveries["bowling_type"].dropna().unique().tolist()
        style = "Spin" if any(s in " ".join(b_types).lower() for s in ["spin", "break", "orthodox", "chinaman", "slow"]) else "Pace"

        # Actual vs Expected
        act_conceded = p_deliveries["actual_runs_conceded"].sum()
        exp_conceded = p_deliveries["expected_runs_conceded"].sum()
        suppression_raa = p_deliveries["suppression_raa"].sum()
        wicket_gain = p_deliveries["wicket_gain"].sum()
        contextual_raa = p_deliveries["unweighted_bowling_raa"].sum()
        pw_contextual_val = p_deliveries["pressure_weighted_bowling_val"].sum()

        # Pressure counts at various cutoffs
        hp_65 = (p_deliveries["bowling_pressure"] >= 0.65).sum()
        hp_60 = (p_deliveries["bowling_pressure"] >= 0.60).sum()
        hp_55 = (p_deliveries["bowling_pressure"] >= 0.55).sum()

        bowler_profiles.append({
            "primary_rank": int(row["primary_rank"]),
            "player_id": int(pid),
            "player_name": pname,
            "bowling_style": style,
            "decision_tier": row["decision_tier"],
            "posterior_mean": round(float(row["bayesian_posterior_mean"]), 4),
            "posterior_se": round(float(row["posterior_standard_error"]), 4),
            "ci_95_lower": round(float(row["ci_95_lower"]), 4),
            "ci_95_upper": round(float(row["ci_95_upper"]), 4),
            "conservative_lower_bound": round(float(row["ci_95_lower"]), 4),
            "lower_bound_rank": int(row["lower_bound_rank"]) if pd.notna(row["lower_bound_rank"]) else None,
            "reliability_index_R": round(float(row["reliability_index_R"]), 4),
            "shrinkage_factor_B": round(float(row["shrinkage_factor_B"]), 4),
            "matches_played": int(row["matches_played"]),
            "total_balls_bowled": len(p_deliveries),
            "hp_balls_p65": int(hp_65),
            "hp_balls_p60": int(hp_60),
            "hp_balls_p55": int(hp_55),
            "balls_2022": int(s_2022),
            "balls_2023": int(s_2023),
            "balls_2024": int(s_2024),
            "balls_2025": int(s_2025),
            "balls_2026": int(s_2026),
            "balls_powerplay": int(ph_pp),
            "balls_middle": int(ph_mid),
            "balls_death": int(ph_death),
            "balls_overs_16_18": int(ov_16_18),
            "balls_overs_19_20": int(ov_19_20),
            "balls_ipl": int(f_ipl),
            "balls_t20i": int(f_t20i),
            "actual_runs_conceded": int(act_conceded),
            "expected_runs_conceded": round(float(exp_conceded), 2),
            "suppression_raa": round(float(suppression_raa), 2),
            "wicket_gain": round(float(wicket_gain), 2),
            "contextual_raa": round(float(contextual_raa), 2),
            "pressure_weighted_val": round(float(pw_contextual_val), 2),
            "qualifies_spec2_60": bool(hp_65 >= 60 and row["matches_played"] >= 5),
            "qualifies_spec_90": bool(hp_65 >= 90 and row["matches_played"] >= 5),
            "qualifies_spec_120": bool(hp_65 >= 120 and row["matches_played"] >= 5),
            "qualifies_spec_150": bool(hp_65 >= 150 and row["matches_played"] >= 5),
        })

    df_bowler_profiles = pd.DataFrame(bowler_profiles)

    # Save forensic profiles to outputs/research
    os.makedirs("outputs/research", exist_ok=True)
    df_batter_profiles.to_csv("outputs/research/top10_batters_forensic_profile.csv", index=False)
    df_bowler_profiles.to_csv("outputs/research/top10_bowlers_forensic_profile.csv", index=False)
    print("Saved top10_batters_forensic_profile.csv and top10_bowlers_forensic_profile.csv.")

    return df_batter_profiles, df_bowler_profiles

if __name__ == "__main__":
    run_forensic_investigation()
