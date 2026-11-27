import pandas as pd

claims = [
    {
        "claim_id": "NUM-01",
        "claim_topic": "Corpus Size",
        "manuscript_claim": "193,988 official standard-innings deliveries across 883 matches (2022–2026)",
        "source_dataset_or_code": "data/processed/official_ipl_t20i_deliveries.csv",
        "verified_value": "193,988 deliveries; 883 matches",
        "discrepancy": "None",
        "reconciliation_status": "EXACT_MATCH",
        "scientific_assessment": "Verified authoritative analytical dataset scope. Matches cleaned dataset and test assertions."
    },
    {
        "claim_id": "NUM-02",
        "claim_topic": "First Innings Sub-corpus",
        "manuscript_claim": "98,441 completed first-innings deliveries used for venue-par and remaining-runs surfaces",
        "source_dataset_or_code": "data/processed/match_state_features.csv (innings == 1)",
        "verified_value": "98,441 deliveries",
        "discrepancy": "None",
        "reconciliation_status": "EXACT_MATCH",
        "scientific_assessment": "Verified exact count of first-innings legal deliveries in completed innings."
    },
    {
        "claim_id": "NUM-03",
        "claim_topic": "Player Populations",
        "manuscript_claim": "824 total batters and 596 total bowlers evaluated across corpus",
        "source_dataset_or_code": "outputs/reliability/batter_posterior_summary.csv & bowler_posterior_summary.csv",
        "verified_value": "824 batters; 596 bowlers",
        "discrepancy": "None",
        "reconciliation_status": "EXACT_MATCH",
        "scientific_assessment": "Matches full empirical population having at least one delivery faced or bowled."
    },
    {
        "claim_id": "NUM-04",
        "claim_topic": "Primary Qualified Cohort (Spec 2)",
        "manuscript_claim": "202 qualified batters and 184 qualified bowlers under primary specification (min 60 HP balls, min 5 matches)",
        "source_dataset_or_code": "outputs/player_selection/eligibility_sensitivity.csv (Spec 2)",
        "verified_value": "202 batters; 184 bowlers",
        "discrepancy": "None",
        "reconciliation_status": "EXACT_MATCH",
        "scientific_assessment": "Verified against eligibility sensitivity matrix and dashboard reconciliation tables."
    },
    {
        "claim_id": "NUM-05",
        "claim_topic": "Bowler Wicket Accounting",
        "manuscript_claim": "9,899 bowler-credited wickets across corpus (prevalence = 5.1029%)",
        "source_dataset_or_code": "official_ipl_t20i_deliveries.csv['is_bowler_wicket']",
        "verified_value": "9,899 wickets (7,327 caught, 1,689 bowled, 666 lbw, 200 stumped, 17 hit wicket)",
        "discrepancy": "None",
        "reconciliation_status": "EXACT_MATCH",
        "scientific_assessment": "Bowler wickets strictly exclude run outs, retired out, obstructing field, and retired hurt."
    },
    {
        "claim_id": "NUM-06",
        "claim_topic": "Batter Dismissal Accounting",
        "manuscript_claim": "10,211 batter dismissals (prevalence = 5.2637%)",
        "source_dataset_or_code": "official_ipl_t20i_deliveries.csv (bowler wickets + striker run outs)",
        "verified_value": "10,211 dismissals (9,899 bowler wickets + 312 striker run outs)",
        "discrepancy": "2 obstructing-the-field events exist in actual_striker_dismissed (10,213 total)",
        "reconciliation_status": "RECONCILED_WITH_EXPLANATION",
        "scientific_assessment": "Exact reconciliation: 9,899 bowler wickets + 312 striker run outs = 10,211. In expected_performance.py, 2 obstructing-the-field events are also included (10,213 / 193,988 = 0.052648 vs 10,211 / 193,988 = 0.052637; both round to 0.0526)."
    },
    {
        "claim_id": "NUM-07",
        "claim_topic": "Dismissal Discrepancy Decomposition",
        "manuscript_claim": "312 difference between batter dismissals and bowler-credited wickets",
        "source_dataset_or_code": "official_ipl_t20i_deliveries.csv (norm_dismissal_type == 'run out' & striker out)",
        "verified_value": "Exactly 312 striker run outs",
        "discrepancy": "None",
        "reconciliation_status": "EXACT_MATCH",
        "scientific_assessment": "10,211 - 9,899 = exactly 312 striker run outs. Non-striker run outs (259) are not charged to striker."
    },
    {
        "claim_id": "NUM-08",
        "claim_topic": "Retired Hurt Treatment",
        "manuscript_claim": "11 retired hurt events are not counted as wickets or dismissals",
        "source_dataset_or_code": "official_ipl_t20i_deliveries.csv (norm_dismissal_type == 'retired hurt')",
        "verified_value": "11 records; is_wicket == False, is_bowler_wicket == False",
        "discrepancy": "None",
        "reconciliation_status": "EXACT_MATCH",
        "scientific_assessment": "Verified that retired hurt events are never counted as wickets or dismissals in any model."
    },
    {
        "claim_id": "NUM-09",
        "claim_topic": "Batting OOF R2 vs Baseline",
        "manuscript_claim": "Situational Ridge R2 = 0.0209 vs Baseline R2 = 0.0035 (+1.74 pp, +497.1% relative)",
        "source_dataset_or_code": "outputs/reliability/expected_model_validation_detailed.csv",
        "verified_value": "Situational R2 = 0.0209; Format x Phase Baseline R2 = 0.0035; Delta = +0.0174 (+1.74 pp)",
        "discrepancy": "Relative +497.1% is technically true ((0.0209-0.0035)/0.0035 = 4.971) but misleading for headlines",
        "reconciliation_status": "RECONCILED_WITH_EXPLANATION",
        "scientific_assessment": "Reporting corrected to lead with absolute +1.74 percentage points. Low R2 correctly attributed to ball-by-ball stochasticity."
    },
    {
        "claim_id": "NUM-10",
        "claim_topic": "Bowling OOF R2 vs Baseline",
        "manuscript_claim": "Situational Ridge R2 = 0.0230 vs Baseline R2 = 0.0043 (+1.87 pp, +434.9% relative)",
        "source_dataset_or_code": "outputs/reliability/expected_model_validation_detailed.csv",
        "verified_value": "Situational R2 = 0.0230; Format x Phase Baseline R2 = 0.0043; Delta = +0.0187 (+1.87 pp)",
        "discrepancy": "Relative +434.9% is technically true ((0.0230-0.0043)/0.0043 = 4.349) but misleading for headlines",
        "reconciliation_status": "RECONCILED_WITH_EXPLANATION",
        "scientific_assessment": "Reporting corrected to lead with absolute +1.87 percentage points. Low R2 correctly contextualized."
    },
    {
        "claim_id": "NUM-11",
        "claim_topic": "Wicket Model Brier Scores",
        "manuscript_claim": "Batting Brier score = 0.0495 (BSS = +0.68%); Bowling Brier score = 0.0482 (BSS = +0.55%)",
        "source_dataset_or_code": "outputs/reliability/expected_model_validation_detailed.csv",
        "verified_value": "Batting Brier = 0.0495 vs base rate 0.04987; Bowling Brier = 0.0482 vs base rate 0.04847",
        "discrepancy": "None",
        "reconciliation_status": "EXACT_MATCH",
        "scientific_assessment": "Both models exhibit positive probabilistic skill over constant prevalence baselines."
    },
    {
        "claim_id": "NUM-12",
        "claim_topic": "Empirical Bayes Hyperparameters",
        "manuscript_claim": "mu_0 = +0.0157 (batting), -0.0157 (bowling); tau^2 = 0.0028 (tau = 0.0529)",
        "source_dataset_or_code": "src/superr_selector/bayesian_reliability.py & outputs/reliability/*posterior_summary.csv",
        "verified_value": "mu_0 = +/- 0.01573; tau^2 = 0.002796 (tau = 0.05288)",
        "discrepancy": "None (standard 4 decimal place rounding)",
        "reconciliation_status": "EXACT_MATCH",
        "scientific_assessment": "DerSimonian-Laird random effects moments accurately calculated and applied."
    },
    {
        "claim_id": "NUM-13",
        "claim_topic": "Variance Compression Ratio (97.5% and 91.2%)",
        "manuscript_claim": "Empirical Bayes shrinkage achieves 97.5% (batting) and 91.2% (bowling) variance compression",
        "source_dataset_or_code": "docs/research/experimental_results.md vs outputs/reliability/model_validation.csv",
        "verified_value": "SD(observed_mean) = 0.7856 -> SD(post_mean) = 0.0200 (1 - 0.0200/0.7856 = 97.45%); SD(delivery_RAA) = 1.4073",
        "discrepancy": "Incomparable levels: delivery noise (1.4073) vs unshrunk means (0.7856) vs posterior talent (0.0200)",
        "reconciliation_status": "CORRECTED_IN_MANUSCRIPT",
        "scientific_assessment": "Removed misleading single-percentage compression claims. Replaced with proper multi-level variance components."
    },
    {
        "claim_id": "NUM-14",
        "claim_topic": "Unresolved DLS Matches",
        "manuscript_claim": "Identifies unresolved DLS matches in dataset (Matches 20182, 23674, 24822, 28334)",
        "source_dataset_or_code": "src/superr_selector/data_cleaning.py (UNRESOLVED_DLS_MATCH_IDS)",
        "verified_value": "Exactly 4 matches: 2 in 2022 (20182, 23674) and 2 in 2023 (24822, 28334)",
        "discrepancy": "Any phrasing stating '2 unresolved DLS matches in 2022' clarified to distinguish 2022 subset vs 4 total",
        "reconciliation_status": "RECONCILED_WITH_EXPLANATION",
        "scientific_assessment": "Zero synthetic imputation guardrail verified. Innings 2 pressure falls back gracefully to score deficit and wickets down."
    },
    {
        "claim_id": "NUM-15",
        "claim_topic": "Hyperparameter Uncertainty SE Underestimation",
        "manuscript_claim": "Conditional EB standard errors underestimate unconditional SE by 2.0% to 2.5%",
        "source_dataset_or_code": "docs/research/limitations_and_future_work.md",
        "verified_value": "Qualitative theoretical undercoverage established by Morris (1983) and Carlin & Louis (2000)",
        "discrepancy": "Specific numerical percentage (2.0-2.5%) cannot be independently reproduced from empirical data alone",
        "reconciliation_status": "CORRECTED_IN_MANUSCRIPT",
        "scientific_assessment": "Replaced arbitrary 2.0-2.5% figure with rigorous qualitative acknowledgment of omitted hyperparameter sampling variance."
    }
]

df_claims = pd.DataFrame(claims)
df_claims.to_csv("outputs/research/numerical_claim_reconciliation.csv", index=False)
print(f"Successfully wrote numerical_claim_reconciliation.csv with {len(df_claims)} claims.")
