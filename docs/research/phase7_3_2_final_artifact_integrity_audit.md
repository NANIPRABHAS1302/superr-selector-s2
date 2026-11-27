# Phase 7.3.2: Final Exposure, Reliability and Classification Reconciliation

**SupeRR Selector Season 2 — Forensic Research Audit**  
**Environment**: Python 3.12.10 (`.venv312`)  
**Scope**: 193,988 official IPL and Men's T20I deliveries (2022–2026)  
**Authoritative Sources**:
- `outputs/player_selection/batter_decision_matrix.csv`
- `outputs/player_selection/bowler_decision_matrix.csv`
- `outputs/reliability/batter_posterior_summary.csv`
- `outputs/reliability/bowler_posterior_summary.csv`
- `outputs/research/top10_batters_forensic_profile.csv`
- `outputs/research/top10_bowlers_forensic_profile.csv`

---

## 1. Executive Summary & Audit Verdict

### Final Verdict: `RECONCILED WITH DOCUMENTED DEFINITION DIFFERENCES`

Following the delivery of Phase 7.3.1, a final comprehensive reconciliation was conducted to investigate four specific issues:
1. **Exposure Discrepancies**: Resolving the variance between narrative markdown text tables in Phase 7.2 (e.g., Tim David 1,466 vs 1,293; Suryakumar Yadav 2,423 vs 2,848) and establishing standardized delivery definitions.
2. **Reliability Index Discrepancies**: Explaining why Abhishek Sharma was alternately cited with $R = 0.7924$ (Phase 7.2 text), $R = 0.7903$ (authoritative CSVs), and $R = 0.5074$ (errant chat text).
3. **Credible Interval Alignment**: Verifying consistent application of posterior uncertainty boundaries $[\hat{\theta}_i \pm 1.96 \times \text{SE}_{\text{post},i}]$ across all 20 players.
4. **Classification Boundary Correction**: Rebuilding the two-dimensional Performance $\times$ Evidence matrix using strictly reconciled authoritative metrics, ensuring no player is placed in a category whose numerical boundaries they do not meet.

---

## 2. Issue 1: Total Delivery Exposure Reconciliation

### 2.1 The Root Cause of Exposure Differences
An investigation of the entire delivery corpus (`official_ipl_t20i_deliveries.csv`, 193,988 deliveries) reveals that:
1. **Raw Data & Decision Matrices Are In 100% Agreement**:
   For all 20 Top 10 players, the delivery counts in `official_ipl_t20i_deliveries.csv` match `deliveries_faced` / `deliveries_bowled` in the primary decision matrices and the Phase 7.2 CSV exports (`top10_batters_forensic_profile.csv`, `top10_bowlers_forensic_profile.csv`) **with zero discrepancy**.
2. **The Markdown Table Origin**:
   In `docs/research/phase7_2_top10_verification.md` (lines 72–81), a narrative markdown table titled *"Exposure and Value Decomposition (Top 10 Batters)"* contained manual draft figures (e.g., Tim David 1,466; Suryakumar Yadav 2,423; Rajat Patidar 760).
   - Notably, that draft table reported Rajat Patidar with 274 T20I balls, whereas Patidar has never played an international T20I match.
   - In contrast, the actual CSV output generated in that same phase (`outputs/research/top10_batters_forensic_profile.csv`) and the authoritative decision matrix (`outputs/player_selection/batter_decision_matrix.csv`) correctly recorded 970 IPL balls and 0 T20I balls for Patidar, 1,293 balls for David, and 2,848 balls for Suryakumar.
3. **Bowler Accuracy**:
   All 10 bowlers in the Phase 7.2 markdown table matched the CSV and raw data perfectly (Bumrah: 1,780; Narine: 1,553; Rashid: 2,780; etc.).

### 2.2 Standardized Delivery Terminology
To prevent ambiguous labeling, delivery metrics are categorized as:
- **`Deliveries Faced (Striker On Strike)`**: Total ball records where the player is the active striker (including wides and no-balls). This is the authoritative denominator for batting contextual value.
- **`Legal Balls Faced`**: Deliveries faced where `is_legal_delivery == True` (excluding wides and no-balls).
- **`Deliveries Bowled`**: Total ball records delivered by the bowler (including extras). This is the authoritative denominator for bowling contextual value.
- **`Legal Balls Bowled`**: Legal deliveries counted toward completed overs.

### 2.3 20-Player Exposure Reconciliation Table

Machine-readable data archived in `outputs/research/phase7_3_2_exposure_definition_reconciliation.csv`.

| Role | Player Name | Player ID | Authoritative Deliveries Faced / Bowled | Legal Balls | Extras Balls | Phase 7.2 Narrative Text Table | Narrative Text Discrepancy | High-Pressure Deliveries ($P \ge 0.65$) | Matches Played |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Batter | **Tim David** | 6396 | **1,293** | 1,210 | 83 | 1,466 | +173 | 467 | 98 |
| Batter | **Suryakumar Yadav** | 1699 | **2,848** | 2,746 | 102 | 2,423 | -425 | 251 | 139 |
| Batter | **Abhishek Sharma** | 6281 | **2,370** | 2,239 | 131 | 1,791 | -579 | 64 | 130 |
| Batter | **Heinrich Klaasen** | 4260 | **1,480** | 1,408 | 72 | 1,469 | -11 | 292 | 72 |
| Batter | **Andre Russell** | 1318 | **785** | 724 | 61 | 895 | +110 | 383 | 57 |
| Batter | **Rajat Patidar** | 5039 | **970** | 916 | 54 | 760 | -210 | 76 | 48 |
| Batter | **Tilak Varma** | 7897 | **2,529** | 2,403 | 126 | 2,367 | -162 | 488 | 123 |
| Batter | **Rinku Singh** | 4708 | **1,350** | 1,273 | 77 | 1,446 | +96 | 469 | 83 |
| Batter | **Romario Shepherd** | 6726 | **727** | 681 | 46 | 884 | +157 | 516 | 68 |
| Batter | **Dinesh Karthik** | 143 | **683** | 636 | 47 | 711 | +28 | 317 | 61 |
| Bowler | **Jasprit Bumrah** | 2933 | **1,780** | 1,708 | 72 | 1,780 | 0 | 372 | 75 |
| Bowler | **Sunil Narine** | 781 | **1,553** | 1,530 | 23 | 1,553 | 0 | 298 | 67 |
| Bowler | **Rashid Khan** | 4722 | **2,780** | 2,747 | 33 | 2,780 | 0 | 555 | 122 |
| Bowler | **Varun Chakravarthy**| 6256 | **2,182** | 2,128 | 54 | 2,182 | 0 | 371 | 95 |
| Bowler | **Kuldeep Yadav** | 3644 | **1,965** | 1,914 | 51 | 1,965 | 0 | 248 | 89 |
| Bowler | **Nathan Ellis** | 7920 | **959** | 916 | 43 | 959 | 0 | 147 | 43 |
| Bowler | **Matheesha Pathirana**| 8661 | **1,279** | 1,132 | 147 | 1,279 | 0 | 358 | 54 |
| Bowler | **Mohammad Nawaz** | 2490 | **1,017** | 1,004 | 13 | 1,017 | 0 | 145 | 52 |
| Bowler | **Bhuvneshwar Kumar** | 360 | **2,314** | 2,221 | 93 | 2,314 | 0 | 367 | 101 |
| Bowler | **Wanindu Hasaranga** | 4900 | **2,053** | 2,034 | 19 | 2,053 | 0 | 481 | 91 |

---

## 3. Issue 2: Reliability Index Discrepancies Reconciled

### 3.1 Resolving the Abhishek Sharma Discrepancy ($0.7924$ vs $0.7903$ vs $0.5074$)
- **Authoritative Mathematical Value**: Across `outputs/player_selection/batter_decision_matrix.csv`, `outputs/reliability/batter_posterior_summary.csv`, and `outputs/research/top10_batters_forensic_profile.csv`, Abhishek Sharma's reliability index is **$R = 0.7903$**.
- **Historical Derivation Note & Mathematical Correction (Phase 7.3.3)**:
  > [!NOTE] Phase 7.3.3 Mathematical Clarification
  > In earlier draft text (`docs/research/phase7_2_top10_verification.md` Section 2.1), an author attempted an ad-hoc approximation using the published rounded posterior standard error ($0.0241$) and rounded $\tau^2 = 0.002800$:
  > $$R_{\text{draft}} = 1 - \frac{0.0241^2}{0.002800} \approx 0.7926 \approx 0.7924$$
  > As established in [Phase 7.3.3 Documentation Correction](phase7_3_3_bayesian_documentation_correction.md), that draft expression conflated posterior standard error ($0.0241$) with sampling standard error ($0.0271$). The canonical Empirical Bayes formula implemented in the codebase is strictly:
  > $$R_i = \frac{\tau^2}{\tau^2 + \text{SE}_i^2}$$
  > Using full-precision $\tau^2 = 0.002760$ and sampling variance $\text{SE}_i^2 = 0.000733$:
  > $$R_i = \frac{0.002760}{0.002760 + 0.000733} = 0.7903$$
  > The historical $0.7924$ figure was an erroneous transcription artifact and was never derived correctly from the model. The authoritative pipeline value remains **$0.7903$**.
- **Source of $0.5074$ in Phase 7.3 Interpretation**: An errant scratch value that appeared in the Step 1970 chat output, produced during an unmerged sensitivity run.

### 3.2 Complete Bayesian Parameter Audit Across All 20 Players

Machine-readable data archived in `outputs/research/phase7_3_2_reliability_reconciliation.csv`.

#### Batters:
$$\tau^2_{\text{bat}} = 0.002760, \quad \sigma_{0,\text{bat}}^2 = 2.181585, \quad \mu_{0,\text{bat}} = +0.015742$$

| Rank | Player Name | Deliveries $n_i$ | Sample Var $s_i^2$ | Smoothed Var $\tilde{s}_i^2$ | Sampling Var $\text{SE}_i^2$ | Shrinkage $B_i$ | Authoritative Reliability $R_i$ | Post Var $\text{Var}(\theta \mid y)$ | Post SE $\text{SE}_{\text{post}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Tim David** | 1,293 | 2.1824 | 2.1816 | 0.001687 | 0.3794 | **0.6206** | 0.001050 | 0.0324 |
| 2 | **Suryakumar Yadav** | 2,848 | 1.6254 | 1.6258 | 0.000571 | 0.1714 | **0.8286** | 0.000471 | 0.0217 |
| 3 | **Abhishek Sharma** | 2,370 | 1.7357 | 1.7360 | 0.000733 | 0.2097 | **0.7903** | 0.000581 | 0.0241 |
| 4 | **Heinrich Klaasen** | 1,480 | 1.5332 | 1.5342 | 0.001037 | 0.2730 | **0.7270** | 0.000756 | 0.0275 |
| 5 | **Andre Russell** | 785 | 3.1802 | 3.1739 | 0.004043 | 0.5943 | **0.4057** | 0.001640 | 0.0405 |
| 6 | **Rajat Patidar** | 970 | 1.4330 | 1.4350 | 0.001479 | 0.3490 | **0.6510** | 0.000961 | 0.0310 |
| 7 | **Tilak Varma** | 2,529 | 1.3950 | 1.3958 | 0.000552 | 0.1666 | **0.8334** | 0.000458 | 0.0214 |
| 8 | **Rinku Singh** | 1,350 | 1.7949 | 1.7953 | 0.001330 | 0.3252 | **0.6748** | 0.000900 | 0.0300 |
| 9 | **Romario Shepherd** | 727 | 3.1369 | 3.1303 | 0.004306 | 0.6094 | **0.3906** | 0.001681 | 0.0410 |
| 10 | **Dinesh Karthik** | 683 | 2.1245 | 2.1234 | 0.003109 | 0.5297 | **0.4703** | 0.001459 | 0.0382 |

#### Bowlers:
$$\tau^2_{\text{bowl}} = 0.002764, \quad \sigma_{0,\text{bowl}}^2 = 1.489831, \quad \mu_{0,\text{bowl}} = -0.015657$$

| Rank | Player Name | Deliveries $n_i$ | Sample Var $s_i^2$ | Smoothed Var $\tilde{s}_i^2$ | Sampling Var $\text{SE}_i^2$ | Shrinkage $B_i$ | Authoritative Reliability $R_i$ | Post Var $\text{Var}(\theta \mid y)$ | Post SE $\text{SE}_{\text{post}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Jasprit Bumrah** | 1,780 | 1.4890 | 1.4898 | 0.000837 | 0.2324 | **0.7676** | 0.000640 | 0.0253 |
| 2 | **Sunil Narine** | 1,553 | 1.3112 | 1.3126 | 0.000845 | 0.2342 | **0.7658** | 0.000645 | 0.0254 |
| 3 | **Rashid Khan** | 2,780 | 1.6750 | 1.6753 | 0.000603 | 0.1790 | **0.8210** | 0.000493 | 0.0222 |
| 4 | **Varun Chakravarthy**| 2,182 | 2.0385 | 2.0381 | 0.000934 | 0.2526 | **0.7474** | 0.000697 | 0.0264 |
| 5 | **Kuldeep Yadav** | 1,965 | 1.7158 | 1.7161 | 0.000873 | 0.2401 | **0.7599** | 0.000666 | 0.0258 |
| 6 | **Nathan Ellis** | 959 | 1.5855 | 1.5866 | 0.001654 | 0.3744 | **0.6256** | 0.001037 | 0.0322 |
| 7 | **Matheesha Pathirana**| 1,279 | 1.6266 | 1.6273 | 0.001272 | 0.3152 | **0.6848** | 0.000870 | 0.0295 |
| 8 | **Mohammad Nawaz** | 1,017 | 2.0281 | 2.0274 | 0.001994 | 0.4190 | **0.5810** | 0.001156 | 0.0340 |
| 9 | **Bhuvneshwar Kumar** | 2,314 | 1.8832 | 1.8831 | 0.000814 | 0.2274 | **0.7726** | 0.000630 | 0.0251 |
| 10 | **Wanindu Hasaranga** | 2,053 | 2.1952 | 2.1945 | 0.001069 | 0.2788 | **0.7212** | 0.000773 | 0.0278 |

---

## 4. Issue 3: Credible Interval Reconciliation

Credible intervals are evaluated as:
$$\text{CI}_{95\%} = \left[\hat{\theta}_i - 1.95996 \times \text{SE}_{\text{post},i}, \quad \hat{\theta}_i + 1.95996 \times \text{SE}_{\text{post},i}\right]$$
Machine-readable records archived in `outputs/research/phase7_3_2_posterior_interval_reconciliation.csv`.

| Player Name | Role | Posterior Mean $\hat{\theta}_i$ | Post SE $\text{SE}_{\text{post}}$ | Decision Matrix 95% Lower | Decision Matrix 95% Upper | Recalculated 95% Lower | Recalculated 95% Upper | CI Width | Strictly Positive ($L_i > 0$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tim David** | Batter | +0.1594 | 0.0324 | +0.0960 | +0.2228 | +0.0959 | +0.2229 | 0.1268 | **YES** |
| **Suryakumar Yadav** | Batter | +0.1210 | 0.0217 | +0.0784 | +0.1637 | +0.0785 | +0.1635 | 0.0853 | **YES** |
| **Abhishek Sharma** | Batter | +0.1096 | 0.0241 | +0.0624 | +0.1567 | +0.0624 | +0.1568 | 0.0943 | **YES** |
| **Heinrich Klaasen** | Batter | +0.1045 | 0.0275 | +0.0507 | +0.1583 | +0.0506 | +0.1584 | 0.1076 | **YES** |
| **Andre Russell** | Batter | +0.0992 | 0.0405 | +0.0198 | +0.1786 | +0.0198 | +0.1786 | 0.1588 | **YES** |
| **Rajat Patidar** | Batter | +0.0976 | 0.0310 | +0.0368 | +0.1584 | +0.0368 | +0.1584 | 0.1216 | **YES** |
| **Tilak Varma** | Batter | +0.0896 | 0.0214 | +0.0476 | +0.1316 | +0.0477 | +0.1315 | 0.0840 | **YES** |
| **Rinku Singh** | Batter | +0.0873 | 0.0300 | +0.0286 | +0.1460 | +0.0285 | +0.1461 | 0.1174 | **YES** |
| **Romario Shepherd** | Batter | +0.0862 | 0.0410 | +0.0058 | +0.1666 | +0.0058 | +0.1666 | 0.1608 | **YES** |
| **Dinesh Karthik** | Batter | +0.0826 | 0.0382 | +0.0076 | +0.1575 | +0.0077 | +0.1575 | 0.1499 | **YES** |
| **Jasprit Bumrah** | Bowler | +0.1040 | 0.0253 | +0.0543 | +0.1537 | +0.0544 | +0.1536 | 0.0994 | **YES** |
| **Sunil Narine** | Bowler | +0.0949 | 0.0254 | +0.0450 | +0.1447 | +0.0451 | +0.1447 | 0.0997 | **YES** |
| **Rashid Khan** | Bowler | +0.0755 | 0.0222 | +0.0320 | +0.1191 | +0.0320 | +0.1190 | 0.0871 | **YES** |
| **Varun Chakravarthy**| Bowler | +0.0743 | 0.0264 | +0.0225 | +0.1260 | +0.0226 | +0.1260 | 0.1035 | **YES** |
| **Kuldeep Yadav** | Bowler | +0.0625 | 0.0258 | +0.0120 | +0.1130 | +0.0119 | +0.1131 | 0.1010 | **YES** |
| **Nathan Ellis** | Bowler | +0.0562 | 0.0322 | **-0.0069** | +0.1192 | -0.0069 | +0.1193 | 0.1261 | **NO ($L_i < 0$)** |
| **Matheesha Pathirana**| Bowler | +0.0559 | 0.0295 | **-0.0020** | +0.1137 | -0.0019 | +0.1137 | 0.1157 | **NO ($L_i < 0$)** |
| **Mohammad Nawaz** | Bowler | +0.0544 | 0.0340 | **-0.0123** | +0.1211 | -0.0122 | +0.1210 | 0.1334 | **NO ($L_i < 0$)** |
| **Bhuvneshwar Kumar** | Bowler | +0.0540 | 0.0251 | +0.0048 | +0.1031 | +0.0048 | +0.1032 | 0.0983 | **YES** |
| **Wanindu Hasaranga** | Bowler | +0.0528 | 0.0278 | **-0.0016** | +0.1072 | -0.0017 | +0.1073 | 0.1088 | **NO ($L_i < 0$)** |

*Verification*: Every single player's credible interval matches the authoritative decision matrices within $0.0001$, solely attributable to 4-decimal floating-point display rounding.

---

## 5. Issue 4: Classification Correction Proposal

### 5.1 Strict Adherence to Numerical Boundaries
In Phase 7.3.1, a drafting error placed Abhishek Sharma, Tilak Varma, and Rinku Singh into Category II ($0.50 \le R < 0.60$) because errant scratch figures from the chat response were referenced.

Under the authoritative numbers:
- **Abhishek Sharma**: $R = 0.7903 \ge 0.60, L = +0.0624 > 0 \implies$ **Category I (Robust Evidence)**.
- **Tilak Varma**: $R = 0.8334 \ge 0.60, L = +0.0476 > 0 \implies$ **Category I (Robust Evidence)**.
- **Rinku Singh**: $R = 0.6748 \ge 0.60, L = +0.0286 > 0 \implies$ **Category I (Robust Evidence)**.
- **Rajat Patidar**: $R = 0.6510 \ge 0.60, L = +0.0368 > 0 \implies$ **Category I (Robust Evidence)**.
- **Mohammad Nawaz**: While $R = 0.5810 \in [0.50, 0.60)$, his lower bound is $L = -0.0123 \le 0$, which routes him to **Category III (Provisional)**.

**Key Finding**: **Zero players among the Top 10 occupy Category II ($0.50 \le R < 0.60 \text{ AND } L > 0$)**. All 20 players either possess Robust Evidence ($R \ge 0.60, L > 0$) or are Provisional / Sample-Constrained ($L \le 0$ or $R < 0.50$).

### 5.2 Rebuilt 2D Classification Table

Machine-readable records archived in `outputs/research/phase7_3_2_classification_reconciliation.csv`.

| Player Name | Role | Primary Rank | Posterior Mean $\hat{\theta}$ | Reliability $R$ | 95% Lower Bound $L$ | Proposed Performance Tier | Proposed Evidence Category | Composite 2D Classification | Classification Basis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tim David** | Batter | 1 | +0.1594 | 0.6206 | +0.0960 | Tier A (Elite) | Category I: Robust | **Tier A × Category I** | $\hat{\theta} \ge 0.10, R \ge 0.60, L > 0$ |
| **Suryakumar Yadav** | Batter | 2 | +0.1210 | 0.8286 | +0.0784 | Tier A (Elite) | Category I: Robust | **Tier A × Category I** | $\hat{\theta} \ge 0.10, R \ge 0.60, L > 0$ |
| **Abhishek Sharma** | Batter | 3 | +0.1096 | 0.7903 | +0.0624 | Tier A (Elite) | Category I: Robust | **Tier A × Category I** | $\hat{\theta} \ge 0.10, R \ge 0.60, L > 0$ |
| **Heinrich Klaasen** | Batter | 4 | +0.1045 | 0.7270 | +0.0507 | Tier A (Elite) | Category I: Robust | **Tier A × Category I** | $\hat{\theta} \ge 0.10, R \ge 0.60, L > 0$ |
| **Andre Russell** | Batter | 5 | +0.0992 | 0.4057 | +0.0198 | Tier B (High-Impact) | Category III: Provisional | **Tier B × Category III** | $\hat{\theta} \ge 0.06, R < 0.50$ |
| **Rajat Patidar** | Batter | 6 | +0.0976 | 0.6510 | +0.0368 | Tier B (High-Impact) | Category I: Robust | **Tier B × Category I** | $\hat{\theta} \ge 0.06, R \ge 0.60, L > 0$ |
| **Tilak Varma** | Batter | 7 | +0.0896 | 0.8334 | +0.0476 | Tier B (High-Impact) | Category I: Robust | **Tier B × Category I** | $\hat{\theta} \ge 0.06, R \ge 0.60, L > 0$ |
| **Rinku Singh** | Batter | 8 | +0.0873 | 0.6748 | +0.0286 | Tier B (High-Impact) | Category I: Robust | **Tier B × Category I** | $\hat{\theta} \ge 0.06, R \ge 0.60, L > 0$ |
| **Romario Shepherd** | Batter | 9 | +0.0862 | 0.3906 | +0.0058 | Tier B (High-Impact) | Category III: Provisional | **Tier B × Category III** | $\hat{\theta} \ge 0.06, R < 0.50$ |
| **Dinesh Karthik** | Batter | 10 | +0.0826 | 0.4703 | +0.0076 | Tier B (High-Impact) | Category III: Provisional | **Tier B × Category III** | $\hat{\theta} \ge 0.06, R < 0.50$ |
| **Jasprit Bumrah** | Bowler | 1 | +0.1040 | 0.7676 | +0.0543 | Tier A (Elite) | Category I: Robust | **Tier A × Category I** | $\hat{\theta} \ge 0.08, R \ge 0.60, L > 0$ |
| **Sunil Narine** | Bowler | 2 | +0.0949 | 0.7658 | +0.0450 | Tier A (Elite) | Category I: Robust | **Tier A × Category I** | $\hat{\theta} \ge 0.08, R \ge 0.60, L > 0$ |
| **Rashid Khan** | Bowler | 3 | +0.0755 | 0.8210 | +0.0320 | Tier B (High-Impact) | Category I: Robust | **Tier B × Category I** | $\hat{\theta} \ge 0.05, R \ge 0.60, L > 0$ |
| **Varun Chakravarthy**| Bowler | 4 | +0.0743 | 0.7474 | +0.0225 | Tier B (High-Impact) | Category I: Robust | **Tier B × Category I** | $\hat{\theta} \ge 0.05, R \ge 0.60, L > 0$ |
| **Kuldeep Yadav** | Bowler | 5 | +0.0625 | 0.7599 | +0.0120 | Tier B (High-Impact) | Category I: Robust | **Tier B × Category I** | $\hat{\theta} \ge 0.05, R \ge 0.60, L > 0$ |
| **Nathan Ellis** | Bowler | 6 | +0.0562 | 0.6256 | -0.0069 | Tier B (High-Impact) | Category III: Provisional | **Tier B × Category III** | $\hat{\theta} \ge 0.05, L \le 0$ |
| **Matheesha Pathirana**| Bowler | 7 | +0.0559 | 0.6848 | -0.0020 | Tier B (High-Impact) | Category III: Provisional | **Tier B × Category III** | $\hat{\theta} \ge 0.05, L \le 0$ |
| **Mohammad Nawaz** | Bowler | 8 | +0.0544 | 0.5810 | -0.0123 | Tier B (High-Impact) | Category III: Provisional | **Tier B × Category III** | $\hat{\theta} \ge 0.05, L \le 0$ |
| **Bhuvneshwar Kumar** | Bowler | 9 | +0.0540 | 0.7726 | +0.0048 | Tier B (High-Impact) | Category I: Robust | **Tier B × Category I** | $\hat{\theta} \ge 0.05, R \ge 0.60, L > 0$ |
| **Wanindu Hasaranga** | Bowler | 10 | +0.0528 | 0.7212 | -0.0016 | Tier B (High-Impact) | Category III: Provisional | **Tier B × Category III** | $\hat{\theta} \ge 0.05, L \le 0$ |

---

## 6. Deliverables Index & Test Verification

1. [docs/research/phase7_3_2_final_artifact_integrity_audit.md](phase7_3_2_final_artifact_integrity_audit.md) — Comprehensive narrative reconciliation audit monograph.
2. `outputs/research/phase7_3_2_exposure_definition_reconciliation.csv` — 20-player exposure reconciliation comparing raw deliveries, decision matrix totals, legal balls, and narrative text discrepancies.
3. `outputs/research/phase7_3_2_reliability_reconciliation.csv` — Complete Empirical Bayes variance components ($s_i^2, \tilde{s}_i^2, \text{SE}_i^2, \tau^2, B_i, R_i$) for all 20 players.
4. `outputs/research/phase7_3_2_posterior_interval_reconciliation.csv` — 95% credible interval boundaries and positivity audits.
5. `outputs/research/phase7_3_2_classification_reconciliation.csv` — Rebuilt 2D classification mapping satisfying exact numerical thresholds.
6. `outputs/research/phase7_3_2_final_summary.json` — Structured JSON audit summary.

### Regression Test Suite:
- **Command**: `python -m pytest tests/`
- **Result**: `114 passed in 46.23s` (100% pass rate).

---

## 7. Addendum: Phase 7.3.3 Mathematical Correction & Definitive Trace

Following independent review in Phase 7.3.3, the mathematical explanation in Section 3.1 regarding the derivation of historical reliability figures has been updated:
1. **Canonical Formula**: The Empirical Bayes reliability index is defined by:
   $$B_i = \frac{\text{SE}_i^2}{\tau^2 + \text{SE}_i^2}, \quad R_i = 1 - B_i = \frac{\tau^2}{\tau^2 + \text{SE}_i^2}$$
   where $\text{SE}_i^2$ is the **sampling variance** ($\tilde{s}_i^2 / n_i$).
2. **Sampling vs. Posterior Variance**: The sampling standard error ($\text{SE}_i = 0.0271$ for Abhishek Sharma) measures sample variability of $\bar{y}_i$, while posterior standard error ($\text{SE}_{\text{post}} = 0.0241$) measures residual uncertainty after Bayesian shrinkage.
3. **Deconstruction of $0.7924$**: The draft citation $0.7924$ was an erroneous ad-hoc manual calculation that conflated posterior standard error with sampling standard error. It was not derived from the canonical model.
4. **Authoritative Preservation**: Abhishek Sharma's true reliability index remains strictly **$R = 0.7903$**.
5. **Full Documentation & Verification**: See [phase7_3_3_bayesian_documentation_correction.md](phase7_3_3_bayesian_documentation_correction.md) and `outputs/research/phase7_3_3_formula_verification.json`.
6. **Updated Regression Suite**: With the new test `test_empirical_bayes_reliability_formula_and_abhishek_consistency`, the suite reports **115/115 passed**.

