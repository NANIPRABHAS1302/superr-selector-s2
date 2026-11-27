import pandas as pd

gaps = [
    {
        "gap_id": "GAP-01",
        "category": "Mathematical Formulation",
        "topic": "Bayesian Variance Compression Incomparability",
        "original_claim": "Empirical Bayes shrinkage achieves 97.5% (batting) and 91.2% (bowling) variance compression.",
        "audit_finding": "Conflated Level-1 delivery noise (sigma=1.4073) with Level-2 observed sample mean standard deviation (0.7856) and posterior talent dispersion (0.0200).",
        "severity": "HIGH",
        "remediation_action": "Removed 97.5% and 91.2% percentage compression metrics from experimental_results.md. Replaced with rigorous hierarchical variance decomposition (Level-1 delivery noise vs Level-2 between-player heterogeneity tau^2).",
        "verification_status": "REMEDIATED"
    },
    {
        "gap_id": "GAP-02",
        "category": "Literature & Bibliography",
        "topic": "Reference Discrepancies and Incomplete Literature Matrix",
        "original_claim": "18 references in references.md vs only 12 in literature_matrix.csv; erroneous citations for Bailey (2005), Albert (2006), Swartz et al. (2006), and Silver (2006).",
        "audit_finding": "Bailey & Clarke (2006) had wrong author, title, and year; Albert (2006) had wrong title and DOI; Swartz et al. (2006) had wrong DOI; Silver (2003) had wrong edition year.",
        "severity": "HIGH",
        "remediation_action": "Expanded literature_matrix.csv to all 18 references. Corrected bibliographic records in references.md, research_paper.md, and literature_review.md. Generated outputs/research/reference_verification_matrix.csv.",
        "verification_status": "REMEDIATED"
    },
    {
        "gap_id": "GAP-03",
        "category": "Experimental Results",
        "topic": "Headline R2 Reporting Presentation",
        "original_claim": "+497.1% and +434.9% relative R2 increases featured prominently in headlines.",
        "audit_finding": "While mathematically accurate relative to naive baselines (0.0035 and 0.0043), presenting +400%+ relative increases can mislead readers regarding predictive power in a high-entropy domain.",
        "severity": "MEDIUM",
        "remediation_action": "Updated research_paper.md, experimental_results.md, and limitations_and_future_work.md to lead with absolute increments (+1.74 pp and +1.87 pp) and contextualized ball-by-ball stochasticity.",
        "verification_status": "REMEDIATED"
    },
    {
        "gap_id": "GAP-04",
        "category": "Statistical Theory",
        "topic": "Unsupported 2.0-2.5% Hyperparameter Uncertainty Underestimation",
        "original_claim": "Conditional EB credible intervals underestimate unconditional standard errors by exactly 2.0% to 2.5%.",
        "audit_finding": "The 2.0-2.5% figure was cited from theoretical literature heuristics but could not be derived or verified from empirical project data.",
        "severity": "MEDIUM",
        "remediation_action": "Removed exact unsupported percentage from research_paper.md and limitations_and_future_work.md. Replaced with rigorous qualitative discussion of omitted hyperparameter sampling variance per Morris (1983) and Carlin & Louis (2000).",
        "verification_status": "REMEDIATED"
    },
    {
        "gap_id": "GAP-05",
        "category": "Data Accounting",
        "topic": "Dismissal vs Wicket Discrepancy Decomposition",
        "original_claim": "10,211 batter dismissals vs 9,899 bowler wickets (312 difference) without complete breakdown.",
        "audit_finding": "Difference was exactly 312 striker run outs. In addition, 2 obstructing the field events were included in striker dismissal model target (10,213 total), while retired hurt (11) was correctly treated as non-wicket.",
        "severity": "LOW",
        "remediation_action": "Documented full categorical dismissal breakdown in numerical_claim_reconciliation.csv and audit report, validating that retired hurt is never counted as a wicket.",
        "verification_status": "REMEDIATED"
    },
    {
        "gap_id": "GAP-06",
        "category": "Data Quality & Scoping",
        "topic": "Unresolved DLS Match Corpus Scope",
        "original_claim": "Informal references to '2 unresolved DLS matches in 2022'.",
        "audit_finding": "Dataset contains 4 unresolved DLS matches total: 2 in 2022 (Matches 20182, 23674) and 2 in 2023 (Matches 24822, 28334).",
        "severity": "LOW",
        "remediation_action": "Standardized documentation to explicitly identify all 4 matches and confirm zero synthetic imputation policy.",
        "verification_status": "REMEDIATED"
    },
    {
        "gap_id": "GAP-07",
        "category": "Methodological Scope",
        "topic": "Heuristic Nature of Composite Reliability Weights",
        "original_claim": "Composite index weights (0.45/0.35/0.20 for batters, 0.40/0.40/0.20 for bowlers) presented without explicit optimization proof.",
        "audit_finding": "Weights represent subjective, operational decision-support preferences balancing expected value, conservatism, and sample adequacy, not a mathematical optimum.",
        "severity": "LOW",
        "remediation_action": "Explicitly characterized composite weights as operational selector preferences in mathematical formulation and limitations sections.",
        "verification_status": "REMEDIATED"
    },
    {
        "gap_id": "GAP-08",
        "category": "Scope of Application",
        "topic": "Retrospective Valuation vs Prospective Prediction",
        "original_claim": "Player rankings represent player quality and reliability under pressure.",
        "audit_finding": "Evaluation is strictly retrospective over the 2022–2026 sample period; prospective forecasting requires additional time-series and opponent modeling.",
        "severity": "LOW",
        "remediation_action": "Formalized boundary in limitations section, distinguishing backward-looking valuation from future performance forecasting.",
        "verification_status": "REMEDIATED"
    }
]

df_gaps = pd.DataFrame(gaps)
df_gaps.to_csv("outputs/research/evidence_gap_register.csv", index=False)
print(f"Successfully wrote evidence_gap_register.csv with {len(df_gaps)} gaps.")
