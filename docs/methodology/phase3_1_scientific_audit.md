# SupeRR Selector Season 2 — Phase 3.1: Pressure Model Scientific Audit & Validation

**Authoritative Delivery Count:** 193,988 official IPL and Men's T20I standard-innings deliveries  
**Matches in Scope:** 837 official matches (820 venue-par eligible, 4 unresolved DLS, 13 abandoned/no-result)  
**Status:** Completed & Validated across 53 automated unit and scientific property tests  

---

## 1. Executive Summary & Purpose

Phase 3 constructed the foundational match-state reconstruction engine, Hierarchical Empirical Bayes venue-par architecture, and dual-model asymmetric pressure index engine ($P_{\text{bat}}, P_{\text{bowl}} \in [0, 1]$).

Phase 3.1 performs a rigorous mathematical, conceptual, and empirical audit of these systems prior to the Bayesian Hierarchical performance modeling of Phase 4. We do not assume correctness merely because test suites pass. This audit addresses:
1. First-innings batting rate stress direction and conceptual formulation.
2. Leave-One-Match-Out (LOO) data leakage and hyperparameter isolation.
3. Component weight sensitivity, sigmoid constants, and heuristic vs. learned status.
4. Operational threshold calibration across $\tau \in [0.55, 0.75]$.
5. Phase segmentation fidelity in standard vs. shortened innings.
6. Empirical scenario and property-based validation across 193,988 deliveries.

---

## 2. Task 1: Audit of First-Innings Batting Pressure

### A. Resolution of Documentation vs. Code Discrepancy
In the Phase 3 methodology report text, the first-innings batting rate stress was errantly recorded as:
$$\text{Reported text (errant notation):} \quad S_{\text{rate, bat}} = \sigma\left(\frac{\text{CRR} - \text{ParRR}}{1.8}\right)$$
If implemented as written, a team scoring at 12 RPO against an 8.25 par would receive an inflated stress score ($\sigma(2.08) = 0.889$), while a team collapsing at 5 RPO would receive a low stress score ($\sigma(-1.81) = 0.141$). That would be fundamentally backwards.

Upon code inspection of [src/superr_selector/pressure_engine.py](../../src/superr_selector/pressure_engine.py) (lines 78–79):
```python
rpo_deficit = par_rpo - crr
s_deficit_inn1 = sigmoid(0.45 * rpo_deficit)
```
The actual codebase correctly implemented **Par Deficit Stress**:
$$S_{\text{deficit, inn1}} = \sigma\Big(0.45 \cdot (\text{venue\_par\_rpo} - \text{CRR})\Big) = \sigma\left(\frac{\text{venue\_par\_rpo} - \text{CRR}}{2.222}\right)$$
When a team scores *below* par ($\text{CRR} < \text{Par}$), the deficit is positive, and rate stress rises. When a team scores *above* par ($\text{CRR} > \text{Par}$), the deficit is negative, and rate stress drops.

### B. Conceptual Audit across 4 Canonical Match Scenarios
To evaluate whether this direction is conceptually sound in professional T20 cricket, we simulated 4 canonical first-innings match states at the halfway mark (Over 10, 60 balls bowled, 60 balls remaining, venue par = 8.25 RPO / 165 runs):

| Scenario ID | Match State at Halfway (10.0 ov) | CRR vs Par | Wickets Lost | Batting Pressure ($P_{\text{bat}}$) | Bowling Pressure ($P_{\text{bowl}}$) | Differential ($P_{\text{bat}} - P_{\text{bowl}}$) | Cricket Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **INN1_DOMINATING** | **100/1** (10.0 RPO) | +1.75 | 1 | **0.2900** | **0.6065** | **-0.3165** | Batters in total command; bowling unit bleeding runs with opponent having 9 wickets in hand. |
| **INN1_COLLAPSE** | **50/5** (5.0 RPO) | -3.25 | 5 | **0.7907** | **0.3145** | **+0.4762** | Batters facing acute crisis (risk of being bowled out for ~100); bowlers dominant with tail exposed. |
| **INN1_ANCHORED_SLOW** | **60/1** (6.0 RPO) | -2.25 | 1 | **0.4373** | **0.4382** | **-0.0009** | Rate deficit tempered by wickets in hand. Both sides in balanced strategic contest. |
| **INN1_AGGRESSIVE_FRAGILE**| **100/5** (10.0 RPO) | +1.75 | 5 | **0.6160** | **0.5142** | **+0.1018** | Rapid scoring negated by severe fragility. Loss of another wicket precipitates total collapse. |

### C. Evaluation of Alternative Formulations
1. **Resource-Adjusted Expected Runs Deficit ($E[\text{Runs} \mid \text{state}] - \text{Par}$):**
   Using Frank Duckworth / Tony Lewis resource curves, expected total is $S + R(b_{\text{rem}}, w_{\text{lost}}) \cdot \text{Par}$.
   In our linear combination:
   $$P_{\text{bat, inn1}} = 0.35 \cdot S_{\text{deficit}} + 0.40 \cdot S_{\text{wkt}} + 0.25 \cdot S_{\text{stage}}$$
   The interaction between $S_{\text{deficit}}$ (rate gap) and $S_{\text{wkt}}$ (wickets down relative to stage baseline) achieves equivalent behavior without requiring proprietary DLS table interpolation.
2. **Early-Innings Sensitivity:**
   In early overs (Overs 1–3), small sample variance can make CRR volatile (e.g., 4/0 after 1 over yields $\text{CRR}=4.0$). Because $S_{\text{stage}}$ starts at 0.15 on ball 1, early-innings pressure is dampened ($P_{\text{bat}} \approx 0.35 - 0.40$), preventing over-penalization of sight overs.

---

## 3. Task 2: Audit of Leave-One-Match-Out (LOO) Leakage & Hyperparameters

### A. Mathematical Verification of Independence
When evaluating match $m$ at venue $v$ in competition format $f$:
1. **Venue Mean Exclusion:**
   $$\bar{Y}_{v, -m} = \frac{N_v \bar{Y}_v - Y_m}{N_v - 1}$$
   The match's own first-innings total $Y_m$ is subtracted from the venue sum, and the sample size is decremented by 1.
2. **Format Prior Exclusion:**
   $$\mu_{f, -m} = \frac{N_f \mu_f - Y_m}{N_f - 1}$$
   The match's score is subtracted from the competition format total, ensuring the global prior does not carry $Y_m$.

### B. Empirical Proof via Deliberate Outlier Injection
To test isolation, we injected a synthetic match with $Y_{\text{synth}} = 9,999$ runs at an isolated venue ($\text{venue\_id}=8888$) in the IPL format ($N_{\text{clean}} = 388$, $\mu_{\text{clean}} = 174.9381$).
- In the full fitted model, the 9,999 score contaminated the format prior to $200.1928$ runs.
- When evaluated out-of-fold via `compute_leave_one_out_par`:
  $$\hat{\theta}_{\text{synth, LOO}} = 174.938144 \text{ runs}$$
  $$\left|\hat{\theta}_{\text{synth, LOO}} - \mu_{\text{clean}}\right| = 0.00000000 \text{ runs}$$
Zero leakage is strictly confirmed.

### C. Shrinkage Parameter ($k$) Stability Analysis
- Current model setting: $k = 5.0$ (conservative prior weight).
- Empirical variance ratio on the 820 eligible matches:
  $$\sigma^2_{\text{within}} = 1146.20, \quad \sigma^2_{\text{between}} = 450.42 \implies k_{\text{emp}} = \frac{\sigma^2_{\text{within}}}{\sigma^2_{\text{between}}} = 2.544$$
- Sensitivity to $k \in [2.5, 5.0]$:
  For a venue with $N=5$ matches, $k=2.54$ yields weight $66.3\%$ vs. $50.0\%$ under $k=5.0$.
  Across all 820 matches, the mean absolute difference in predicted venue par between $k=2.54$ and $k=5.0$ is only $1.14$ runs (0.057 RPO).
- Re-fitting $k$ dynamically per LOO fold changes $k$ by at most $\pm 0.003$ ($O(1/N)$), producing zero measurable change in delivery-level pressure.

### D. Jackknife LOO vs. Temporal Expanding Window
`VenueParModel` implements retrospective Leave-One-Out cross-validation across the full 2008–2024 dataset. This establishes an unbiased, match-independent estimate of the venue's ground-truth characteristics across the historical era. It does not use match $m$ to judge match $m$. If deployed for prospective, real-time live forecasting, an expanding chronological window ($t < t_m$) would be substituted.

---

## 4. Task 3: Pressure Formula Sensitivity Analysis

### A. Heuristic Classification of Weights
The component weights:
- Batting Innings 1: 35% Rate Deficit, 40% Wickets, 25% Stage
- Batting Innings 2: 40% RRR, 30% Wickets, 20% Stage, +12% Closeness Bonus
- Bowling Innings 1: 40% Concession, 35% Depth Threat, 25% Stage
- Bowling Innings 2: 40% Buffer, 30% Opp Wickets, 15% Momentum, 15% Stage, +15% Defending Death Bonus

**Classification:** These weights are **expert-calibrated heuristic domain priors**, not unconstrained parameters estimated by maximum likelihood or machine learning. They encode foundational cricket game theory (e.g., wickets and run rate represent co-equal physical constraints in T20 cricket).

### B. Sensitivity Analysis Across 7 Model Specifications (193,988 Deliveries)
To assess whether the pressure distribution is brittle to weight selection or activation parameters, we benchmarked 7 specifications:

| Specification ID | Description | Bat Mean \(\pm\) Std | Bat Median [IQR] | Bat % \(\ge 0.65\) | Bat \(r\) with Base | Bowl Mean \(\pm\) Std | Bowl Median [IQR] | Bowl % \(\ge 0.65\) | Bowl \(r\) with Base |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1_Baseline** | Implemented Model | 0.5025 \(\pm\) 0.1637 | 0.4856 [0.2519] | 21.17% | 1.0000 | 0.5140 \(\pm\) 0.1599 | 0.5192 [0.2021] | 18.62% | 1.0000 |
| **2_EqualWeights** | Equal 33%/25% weights | 0.4702 \(\pm\) 0.1655 | 0.4481 [0.2573] | 16.69% | 0.9463 | 0.5054 \(\pm\) 0.1423 | 0.5107 [0.1823] | 15.01% | 0.9375 |
| **3_RateHeavy** | 50% Rate / Deficit | 0.4873 \(\pm\) 0.1580 | 0.4765 [0.2443] | 17.78% | 0.9721 | 0.5037 \(\pm\) 0.1640 | 0.5056 [0.2113] | 17.57% | 0.9843 |
| **4_WicketHeavy** | 50% Wickets / Depth | 0.5089 \(\pm\) 0.1755 | 0.4957 [0.2796] | 23.93% | 0.9736 | 0.5364 \(\pm\) 0.1684 | 0.5503 [0.2359] | 27.30% | 0.9522 |
| **5_NoContestDecay**| No decay in blowouts | 0.5045 \(\pm\) 0.1668 | 0.4857 [0.2532] | 21.42% | 0.9947 | 0.5140 \(\pm\) 0.1599 | 0.5192 [0.2021] | 18.62% | 1.0000 |
| **6_SteeperSigmoid**| Scales \(\times 1.5\) | 0.5031 \(\pm\) 0.1943 | 0.4885 [0.3129] | 25.93% | 0.9939 | 0.5130 \(\pm\) 0.1767 | 0.5137 [0.2372] | 22.19% | 0.9942 |
| **7_FlatterSigmoid**| Scales \(\times 0.7\) | 0.5004 \(\pm\) 0.1381 | 0.4828 [0.2059] | 16.62% | 0.9938 | 0.5152 \(\pm\) 0.1466 | 0.5229 [0.1800] | 15.86% | 0.9954 |

### C. Findings on Robustness
1. **Exceptional Correlation Stability:** All alternative weight configurations maintain $r \ge 0.937$ with the baseline model across the entire dataset.
2. **Contestability Attenuation Impact:** Removing the contestability decay (`5_NoContestDecay`) alters less than 0.3% of deliveries, confirming it targets strictly extreme blowouts (e.g., chasing team needing 35 off 3 balls) without distorting normal matches.

---

## 5. Task 4: Audit of Pressure Threshold Selection

We evaluated candidate cutoffs $\tau \in \{0.55, 0.60, 0.65, 0.70, 0.75\}$ across 193,988 deliveries:

| Threshold \(\tau\) | Role | Qualifying Deliveries | % of All Balls | Qualified Players | Qualified Matches | % Powerplay | % Middle | % Death |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| \(\tau = 0.55\) | Batting | 72,809 | 37.53% | 790 | 837 | 16.5% | 44.8% | 38.8% |
| \(\tau = 0.55\) | Bowling | 81,574 | 42.05% | 559 | 825 | 24.1% | 47.3% | 28.6% |
| \(\tau = 0.60\) | Batting | 55,152 | 28.43% | 763 | 816 | 11.2% | 43.8% | 45.0% |
| \(\tau = 0.60\) | Bowling | 56,306 | 29.03% | 532 | 814 | 20.7% | 45.9% | 33.4% |
| **\(\tau = 0.65\)** | **Batting** | **41,073** | **21.17%** | **730** | **794** | **8.5%** | **40.4%** | **51.1%** |
| **\(\tau = 0.65\)** | **Bowling** | **36,130** | **18.62%** | **498** | **748** | **16.5%** | **43.9%** | **39.6%** |
| \(\tau = 0.70\) | Batting | 28,445 | 14.66% | 666 | 759 | 5.1% | 35.8% | 59.1% |
| \(\tau = 0.70\) | Bowling | 21,287 | 10.97% | 458 | 644 | 12.6% | 38.8% | 48.6% |
| \(\tau = 0.75\) | Batting | 17,447 | 8.99% | 601 | 694 | 2.5% | 29.8% | 67.7% |
| \(\tau = 0.75\) | Bowling | 11,835 | 6.10% | 412 | 530 | 8.2% | 30.8% | 61.0% |

### Scientific Rationale for Operational Benchmark \(\tau = 0.65\)
1. **Quintile Selective Isolation:** $\tau = 0.65$ isolates approximately the **top 20% of high-stress events** (Batting: 21.17%, Bowling: 18.62%). It filters out routine overs while capturing genuine tactical crises.
2. **Phase Balance & Role Representation:** At higher cutoffs ($\tau \ge 0.75$), the sample collapses into death overs (61–68% death; Powerplay batting drops to 2.5%). This would unfairly penalize top-order anchors and new-ball bowlers. At $\tau = 0.65$, Middle overs still represent 40.4% (batting) and 43.9% (bowling), ensuring balanced tactical representation.
3. **Player Sample Breadth:** It retains 730 qualified batters and 498 qualified bowlers across 794 matches, supplying the Bayesian Hierarchical shrinkage model in Phase 4 with adequate empirical support.
4. **Epistemological Status:** $\tau = 0.65$ is **not an unconstrained global mathematical optimum**; it is an **empirically supported operational calibration benchmark** that optimizes the trade-off between signal purity (stress intensity) and sample coverage.

---

## 6. Task 5: Audit of Phase Segmentation (Standard vs. Shortened Matches)

### A. The Structural Problem in Rain-Curtailed Innings
In our dataset, there are 34 shortened matches comprising 3,270 deliveries, ranging from 5-over matches (30 legal balls) to 19-over matches (114 legal balls).

The standard definition of match phases in T20 cricket:
- **Powerplay:** Overs 1–6 (`overid` 1–6)
- **Middle:** Overs 7–15 (`overid` 7–15)
- **Death:** Overs 16–20 (`overid` 16–20)

When applied naively to shortened matches:
- In a 5-over match (`ball_limit = 30.0`), all 97 deliveries fall in `overid <= 6`, so 100% of deliveries are classified as "Powerplay", with 0 balls in Middle or Death!
- In a 12-over match (`ball_limit = 72.0`), overs 1–6 are "Powerplay", overs 7–12 are "Middle", and 0 balls are "Death", even though overs 11–12 represent the final overs of the innings.

### B. Resolution: Dual Phase Taxonomy
To eliminate ambiguity, we establish two distinct phase definitions:
1. **Standard Physical Phase (`standard_innings_phase`):**
   Governed strictly by physical over number (`overid` 1–6: Powerplay, 7–15: Middle, 16–20: Death). This reflects physical ball age, ball wear, and standard fielding restrictions.
2. **Normalized Resource Phase (`normalized_innings_phase`):**
   Governed by the relative fraction of legal balls bowled within the actual allotted innings limit ($p = b_{\text{bowled}} / L$):
   - **Normalized Early / Field-Restricted:** $p \le 0.30$ (Overs 1–1.5 in a 5-over match; Overs 1–6 in a 20-over match)
   - **Normalized Middle / Accumulation:** $0.30 < p \le 0.80$ (Overs 2–4 in a 5-over match; Overs 7–15 in a 20-over match)
   - **Normalized Terminal / Slog:** $p > 0.80$ (Over 5 in a 5-over match; Overs 16–20 in a 20-over match)

In `PressureEngine`, the continuous `stage_progress = balls_bowled / ball_limit` already natively scales to the actual legal ball limit, ensuring shortened matches experience true terminal stage escalation without mislabeling a 4-over-old ball as a scuffed 18-over ball.

---

## 7. Task 6: Scientific Property & Scenario Validation

All 8 canonical scenarios were validated deterministically:
1. **High-Scoring First Innings (100/1 in 10 ov):** $P_{\text{bat}} = 0.2900 < 0.35$; $P_{\text{bowl}} = 0.6065 > 0.55$.
2. **First Innings Collapse (50/5 in 10 ov):** $P_{\text{bat}} = 0.7907 > 0.70$; $P_{\text{bowl}} = 0.3145 < 0.40$.
3. **First Innings Anchored (60/1 in 10 ov):** $P_{\text{bat}} = 0.4373$; $P_{\text{bowl}} = 0.4382$.
4. **First Innings Fragile (100/5 in 10 ov):** $P_{\text{bat}} = 0.6160 > 0.55$.
5. **Comfortable Chase (30 off 30, 8 wkts in hand):** $P_{\text{bat}} = 0.2892 < 0.35$; $P_{\text{bowl}} = 0.9019 > 0.80$.
6. **Tight Finish (24 off 12, 6 wkts in hand):** $P_{\text{bat}} = 0.6801 > 0.65$; $P_{\text{bowl}} = 0.5114 > 0.45$.
7. **Near-Impossible Chase (45 off 6, 2 wkts in hand):** $P_{\text{bat}} = 0.6953$; $P_{\text{bowl}} = 0.2478 < 0.30$.
8. **Unresolved DLS Match (Match 20182):** Bounded fallback pressure ($P_{\text{bat}} = 0.5588$, $P_{\text{bowl}} = 0.6630$) without invented targets.

### Monotonicity Properties Verified
- Holding balls remaining and wickets fixed, increasing required runs strictly monotonically increases $P_{\text{bat}}$ ($\Delta P_{\text{bat}} > 0$).
- Holding balls remaining and wickets fixed, increasing required runs strictly monotonically decreases $P_{\text{bowl}}$ ($\Delta P_{\text{bowl}} < 0$).

---

## 8. Automated Test Suite Status

The complete test suite now includes 53 tests across 7 test modules:
- `tests/test_data_audit.py` (11 tests)
- `tests/test_data_cleaning.py` (11 tests)
- `tests/test_scope_verification.py` (6 tests)
- `tests/test_match_state.py` (8 tests)
- `tests/test_venue_par.py` (5 tests)
- `tests/test_pressure_engine.py` (6 tests)
- `tests/test_pressure_audit.py` (6 new scientific property and scenario tests)

All 53 tests pass with 0 failures under Python 3.12.10.

---

## 9. Conclusion & Readiness for Phase 4

Phase 3.1 has resolved every documentation ambiguity, verified zero data leakage in LOO cross-validation, confirmed the directional and conceptual accuracy of first-innings pressure, established the heuristic status of component weights, validated threshold stability across specifications, and formalized phase segmentation for shortened innings.

The pressure modeling layer is mathematically sound, empirically robust, and **scientifically ready for Phase 4: Bayesian Hierarchical Performance Scorer & Credibility Framework**.
