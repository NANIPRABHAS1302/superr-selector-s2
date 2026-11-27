# Research Documentation Index & Evidence Traceability
## SupeRR Selector Season 2 — Pressure-Based Cricket Player Reliability Analytics

This index catalogs the complete research paper, methodology monographs, independent scientific audit reports, and numerical reproduction artifacts developed for the SupeRR Selector Season 2 research project.

---

## 1. Academic Research Paper & Core Chapters

The primary research manuscript is structured into academic chapters under `docs/research/`:

| Document | Description | Key Focus / Highlights |
| :--- | :--- | :--- |
| [research_paper.md](research/research_paper.md) | **Complete Academic Research Manuscript** | Integrated 7-section paper detailing background, continuous pressure index, expected-performance models, empirical Bayes reliability, and primary player selections. |
| [abstract.md](research/abstract.md) | **Executive Research Abstract** | High-level synthesis of problem statement, methodology, 193,988-delivery dataset scope, and key empirical findings. |
| [literature_review.md](research/literature_review.md) | **Literature Review & Theoretical Context** | Review of win probability models, leverage metrics, clutch performance debates, and hierarchical Bayesian reliability in modern sports analytics. |
| [research_gap_and_objectives.md](research/research_gap_and_objectives.md) | **Research Gap & Formal Objectives** | Identifies critical limitations of raw strike rates and unweighted averages; establishes formal research questions for contextual pressure modeling. |
| [mathematical_formulation.md](research/mathematical_formulation.md) | **Mathematical Formulation** | Rigorous definitions of the continuous Pressure Index ($PI \in [0, 1]$), expected performance baselines, contextual value attribution, and conjugate normal shrinkage. |
| [experimental_results.md](research/experimental_results.md) | **Experimental Results & Decision Matrices** | Full analytical results, 202 qualified batters and 184 qualified bowlers under Spec 2, Top 10 rankings, and 2D classification quadrant matrices. |
| [limitations_and_future_work.md](research/limitations_and_future_work.md) | **Documented Limitations & Future Research** | Transparent documentation of match-level constraints, lack of ball-tracking tracking coordinates, DLS rain revisions, and avenues for hierarchical spatiotemporal extension. |
| [references.md](research/references.md) | **Academic Bibliography & Citations** | Complete verified bibliography across cricket analytics, win probability modeling, psychometrics, and empirical Bayes statistics. |

---

## 2. Independent Audit & Forensic Verification Monographs

To guarantee academic integrity and numerical reproducibility, five progressive forensic audits were conducted across Phases 7.1 to 7.3.3:

| Audit Document | Phase & Scope | Major Audit Outcomes |
| :--- | :--- | :--- |
| [phase7_1_independent_audit.md](research/phase7_1_independent_audit.md) | **Phase 7.1**: Independent Research Manuscript Audit | Audited mathematical claims, corrected variance reporting, verified bibliography, and reconciled out-of-fold $R^2$ interpretations. |
| [phase7_2_top10_verification.md](research/phase7_2_top10_verification.md) | **Phase 7.2**: Top 10 Player Forensic Verification | Detailed forensic investigation of all 20 Top 10 players across match formats, death-over splits, pressure cutoffs, and decision tier stability. |
| [phase7_3_independent_reproduction.md](research/phase7_3_independent_reproduction.md) | **Phase 7.3**: Independent Delivery-Level Ranking Reproduction | Full delivery-level re-computation from 193,988 records; established zero discrepancy against authoritative decision matrices. |
| [phase7_3_1_numerical_reconciliation.md](research/phase7_3_1_numerical_reconciliation.md) | **Phase 7.3.1**: Numerical Discrepancy Investigation | Traced and eliminated draft text interpretation errors; confirmed exact match between Phase 7.2 forensic profiles and primary decision matrices. |
| [phase7_3_2_final_artifact_integrity_audit.md](research/phase7_3_2_final_artifact_integrity_audit.md) | **Phase 7.3.2**: Final Exposure, Reliability & Classification Audit | Reconciled delivery exposure definitions, audited Empirical Bayes parameter matrices, reconciled 95% credible intervals, and rebuilt the 2D classification grid. |
| [phase7_3_3_bayesian_documentation_correction.md](research/phase7_3_3_bayesian_documentation_correction.md) | **Phase 7.3.3**: Final Bayesian Documentation Correction | Corrected the historical $0.7924$ derivation; rigorously formalized the distinction between sampling variance $\text{SE}_i^2$ and posterior variance $\text{SE}_{\text{post}, i}^2$; proved canonical $R_i = 0.7903$. |

---

## 3. Supporting Audit Datasets & Evidence Matrices

All empirical claims in the research documents are cross-referenced to machine-readable evidence files:

- [evidence_traceability_matrix.csv](research/evidence_traceability_matrix.csv): Traceability matrix mapping every section and claim to source code and output files.
- [literature_matrix.csv](research/literature_matrix.csv): Matrix of cited literature, methodology mappings, and academic comparisons.
- [phase7_3_3_formula_verification.json](../outputs/research/phase7_3_3_formula_verification.json): Machine-readable forensic verification of Empirical Bayes formulas across all 20 Top 10 players.
- [phase7_3_2_reliability_reconciliation.csv](../outputs/research/phase7_3_2_reliability_reconciliation.csv): Master Empirical Bayes parameter table for all 20 players.
- [phase7_3_2_posterior_interval_reconciliation.csv](../outputs/research/phase7_3_2_posterior_interval_reconciliation.csv): 95% credible intervals and lower bound calculations.
- [phase7_3_2_exposure_definition_reconciliation.csv](../outputs/research/phase7_3_2_exposure_definition_reconciliation.csv): Reconciliation of delivery counts across raw, legal, IPL, T20I, and high-pressure exposures.
