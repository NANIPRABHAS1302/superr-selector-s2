# Empirical Evaluation and Experimental Results

## 1. Overview of Experimental Scope and Datasets

The experimental evaluation of the SupeRR Selector framework is conducted on the authoritative dataset of **193,988 official standard-innings deliveries** across **883 matches** from the Indian Premier League (IPL) and Men's Twenty20 Internationals (T20I) between 2022 and 2026.

### 1.1 Dataset Macro Partition
The dataset represents two elite T20 competition tiers:
- **Indian Premier League (IPL)**: 87,673 deliveries (45.19%) across 365 matches.
- **Men's T20 Internationals (T20I)**: 106,315 deliveries (54.81%) across 518 matches.

### 1.2 Event Accounting and Delivery Types
- **Total Observed Deliveries**: 193,988
- **Legal Deliveries**: 186,813 (96.30%)
- **Illegal Deliveries (Wides & No-Balls)**: 7,175 (3.70%)
- **Total Batter Dismissals (All Causes)**: 10,211 (observed prevalence = **5.2637%**)
- **Total Bowler-Credited Wickets**: 9,899 (observed prevalence = **5.1029%**)
- **Non-Bowler Dismissals (Run Outs, Retired Out)**: 312 deliveries (0.1608%)

### 1.3 Innings Phase Distribution
Deliveries are partitioned into the three standard phases:
- **Powerplay (Overs 1–6)**: 61,772 deliveries (31.84%)
- **Middle Phase (Overs 7–16)**: 89,289 deliveries (46.03%)
- **Death Overs (Overs 17–20)**: 42,927 deliveries (22.13%)

---

## 2. Match Pressure Engine Sensitivity and Scenario Validation

### 2.1 Empirical Phase Pressure Elevators
The continuous pressure indices ($P_{\text{bat}}, P_{\text{bowl}} \in [0.10, 1.00]$) exhibit expected tactical elevation across phases:

| Match Phase | Overs Range | Total Balls | Mean Batting Pressure ($P_{\text{bat}}$) | Mean Bowling Pressure ($P_{\text{bowl}}$) | Batting HP Balls ($\tau \ge 0.65$) | Bowling HP Balls ($\tau \ge 0.65$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Powerplay** | 0–5 | 61,772 | 0.4334 | 0.4483 | 6,858 (11.10%) | 7,142 (11.56%) |
| **Middle** | 6–15 | 89,289 | 0.4944 | 0.5307 | 15,312 (17.15%) | 17,458 (19.55%) |
| **Death** | 16–19 | 42,927 | **0.6187** | **0.5739** | **19,973 (46.53%)** | **16,608 (38.69%)** |
| **Overall** | 0–19 | 193,988 | 0.5024 | 0.5140 | 42,143 (21.72%) | 41,208 (21.24%) |

*Key Finding*: Average batting pressure in death overs increases by **+25.14%** over middle-overs baseline, and **46.53%** of all death-over balls exceed the high-pressure threshold ($\tau \ge 0.65$).

### 2.2 Canonical Scenario Validation
The pressure model was validated against four canonical match states:
1. **First-Innings Par Defense (120/4 at 15.0 overs, par = 165)**:
   - Required rate to match par is 9.0 RPO. Batting pressure evaluates to $P_{\text{bat}} = 0.584$, while bowling pressure is $P_{\text{bowl}} = 0.512$.
2. **Second-Innings Steep Chase (Requires 48 runs from 18 balls, 7 wickets in hand)**:
   - Required run rate is 16.0 RPO. Batting pressure spikes to $P_{\text{bat}} = 0.884$, while bowling pressure is $P_{\text{bowl}} = 0.342$.
3. **Second-Innings Comfortable Chase (Requires 15 runs from 30 balls, 8 wickets in hand)**:
   - Required run rate is 3.0 RPO. Batting pressure relaxes to $P_{\text{bat}} = 0.182$, while bowling pressure evaluates to $P_{\text{bowl}} = 0.841$ (extreme bowling defense stress).
4. **First-Innings Collapse (45/6 at 8.0 overs)**:
   - Resource exhaustion triggers high batting pressure $P_{\text{bat}} = 0.724$ despite moderate elapsed run rate.

---

## 3. Expected Performance Model Validation (Out-of-Fold)

All expected-performance surfaces were evaluated under strict 5-fold match-level `GroupKFold` cross-validation across all 193,988 official deliveries to prevent out-of-fold data leakage.

### 3.1 Expected Runs Models (Situational Ridge Regression)
Predicting delivery-level runs scored/conceded:

| Target & Role | Model Specification | Out-of-Fold MAE | Out-of-Fold RMSE | Out-of-Fold $R^2$ | MAE Skill Score (%) | RMSE Skill Score (%) | Absolute $\Delta R^2$ (pp) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Runs — Batting** | 1. Global Mean Baseline | 1.3091 | 1.7324 | 0.0000 | 0.00% | 0.00% | Ref |
| | 2. Competition Format Mean | 1.3084 | 1.7315 | 0.0010 | +0.06% | +0.05% | +0.10 pp |
| | 3. Innings Phase Mean | 1.3051 | 1.7303 | 0.0025 | +0.30% | +0.13% | +0.25 pp |
| | 4. Format $\times$ Phase Mean | 1.3044 | 1.7294 | 0.0035 | +0.36% | +0.18% | +0.35 pp |
| | **5. Situational Ridge (OOF)** | **1.2899** | **1.7143** | **0.0209** | **+1.47%** | **+1.05%** | **+1.74 pp** |
| **Runs — Bowling** | 1. Global Mean Baseline | 1.3009 | 1.7202 | 0.0000 | 0.00% | 0.00% | Ref |
| | 2. Competition Format Mean | 1.3001 | 1.7193 | 0.0011 | +0.06% | +0.06% | +0.11 pp |
| | 3. Innings Phase Mean | 1.2962 | 1.7175 | 0.0032 | +0.36% | +0.16% | +0.32 pp |
| | 4. Format $\times$ Phase Mean | 1.2955 | 1.7165 | 0.0043 | +0.42% | +0.21% | +0.43 pp |
| | **5. Situational Ridge (OOF)** | **1.2788** | **1.7003** | **0.0230** | **+1.70%** | **+1.16%** | **+1.87 pp** |

*Scientific Interpretation of $\Delta R^2$*:
The Situational Ridge models achieve absolute improvements of **+0.0174 (+1.74 percentage points)** in batting and **+0.0187 (+1.87 percentage points)** in bowling over strong Format $\times$ Phase heuristics. In relative terms, this represents a **+497.1% relative increase** in explained variance for batting ($0.0209 / 0.0035 \approx 5.97\times$) and a **+434.9% relative increase** for bowling ($0.0230 / 0.0043 \approx 5.35\times$).

### 3.2 Wicket Probability Models (Situational Logistic Regression)
Predicting delivery-level dismissal/wicket probability:

| Target & Role | Model Specification | Brier Score | Log Loss | Brier Skill Score (%) | Log Loss Skill Score (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Wickets — Batting** | 1. Global Base Rate (0.0526) | 0.04988 | 0.20624 | 0.00% | 0.00% |
| | 2. Format Base Rate | 0.04987 | 0.20616 | +0.02% | +0.04% |
| | 3. Phase Base Rate | 0.04969 | 0.20457 | +0.36% | +0.81% |
| | 4. Format $\times$ Phase Base Rate | 0.04969 | 0.20448 | +0.38% | +0.85% |
| | **5. Situational Logistic (OOF)** | **0.04954** | **0.20326** | **+0.68%** | **+1.44%** |
| **Wickets — Bowling** | 1. Global Base Rate (0.0510) | 0.04843 | 0.20154 | 0.00% | 0.00% |
| | 2. Format Base Rate | 0.04842 | 0.20145 | +0.02% | +0.04% |
| | 3. Phase Base Rate | 0.04829 | 0.20020 | +0.29% | +0.66% |
| | 4. Format $\times$ Phase Base Rate | 0.04828 | 0.20013 | +0.30% | +0.70% |
| | **5. Situational Logistic (OOF)** | **0.04816** | **0.19905** | **+0.55%** | **+1.23%** |

*Scientific Interpretation of Brier Scores*:
The out-of-fold Situational Logistic models achieve positive Brier skill scores (**+0.68%** in batting, **+0.55%** in bowling) over constant base-rate predictors. The models resolve dismissal probability variations across phases (e.g., predicted wicket rate rises from 4.4% in Powerplay to 7.8% in Death overs).

---

## 4. Empirical Bayes Population Priors and Shrinkage Mechanics

Hyperparameters estimated via the DerSimonian-Laird random effects method across the player population:

| Parameter Description | Batting Population ($N=824$) | Bowling Population ($N=596$) |
| :--- | :---: | :---: |
| **Population Prior Mean ($\mu_0$)** | **+0.0157** RAA/ball | **-0.0157** RAA/ball |
| **Between-Player Variance ($\tau^2$)** | **0.0028** | **0.0028** |
| **Between-Player Standard Deviation ($\tau$)** | 0.0529 | 0.0529 |
| **Level-1 Delivery Innovation SD ($\sigma_{\epsilon}$)** | 1.4073 | 1.3620 |
| **Unshrunk Observed Player Mean SD ($\text{SD}(\bar{y}_i)$)** | 0.7856 | 0.2871 |
| **Posterior Mean Standard Deviation ($\text{SD}(\hat{\theta}_i)$)** | 0.0200 | 0.0253 |
| **Mean Shrinkage Factor ($\bar{B}$)** | 0.8395 | 0.7615 |
| **Mean Reliability Index ($\bar{R}$)** | 0.1605 | 0.2385 |
| **Qualified Players Mean Reliability ($\bar{R}_{\text{qual}}$)** | **0.3408** | **0.4994** |
| **Players with High Reliability ($R_i \ge 0.70$)** | 3.8% (31 players) | 4.9% (29 players) |

*Key Finding*: Raw delivery-level outcomes exhibit high innovation variance ($\sigma_{\epsilon} \approx 1.40$), and unshrunk player sample averages are heavily dispersed ($\text{SD}(\bar{y}_i) = 0.7856$ for batters, $0.2871$ for bowlers) due to extreme sample noise on small sample sizes. Rather than an ad-hoc percentage compression of disparate variances, the Empirical Bayes hierarchical model applies mathematically grounded partial pooling via the DerSimonian-Laird shrinkage factor $B_i = \frac{s_i^2/n_i}{\tau^2 + s_i^2/n_i}$, appropriately shrinking low-sample estimates toward the population prior $\mu_0 = \pm 0.0157$ while preserving true talent variation ($\tau = 0.0529$) for heavily observed players.

---

## 5. Eligibility Threshold Sensitivity Analysis

Evaluating 5 candidate specifications across the population of 824 batters and 596 bowlers:

| Role | Specification Name | Min HP Balls ($\tau \ge 0.65$) | Min Matches | Qualified Count | Retained % | Mean Total Balls | Avg Post SE | Avg Reliability ($R$) | Dual Format Players |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Batting** | Spec 1 (Lenient) | 30 | 5 | 309 | 37.5% | 484.0 | 0.0433 | 0.2925 | 143 |
| | **Spec 2 (Primary)** | **60** | **5** | **202** | **24.5%** | **591.5** | **0.0417** | **0.3408** | **103** |
| | Spec 3 (Strict) | 100 | 8 | 124 | 15.0% | 669.5 | 0.0406 | 0.3768 | 74 |
| | Spec 4 (Very Lenient) | 20 | 3 | 377 | 45.8% | 427.0 | 0.0443 | 0.2625 | 153 |
| | Spec 5 (Elite Volume) | 150 | 10 | 75 | 9.1% | 808.1 | 0.0383 | 0.4471 | 49 |
| **Bowling** | Spec 1 (Lenient) | 30 | 5 | 256 | 43.0% | 668.3 | 0.0392 | 0.4247 | 117 |
| | **Spec 2 (Primary)** | **60** | **5** | **184** | **30.9%** | **846.3** | **0.0366** | **0.4994** | **102** |
| | Spec 3 (Strict) | 100 | 8 | 120 | 20.1% | 1088.7 | 0.0336 | 0.5810 | 76 |
| | Spec 4 (Very Lenient) | 20 | 3 | 306 | 51.3% | 581.8 | 0.0407 | 0.3824 | 125 |
| | Spec 5 (Elite Volume) | 150 | 10 | 75 | 12.6% | 1337.9 | 0.0311 | 0.6403 | 57 |

*Methodological Defense of Spec 2 Primary*:
Spec 2 ($\ge 60$ HP balls, $\ge 5$ matches) strikes the optimal Pareto trade-off: it retains 202 batters and 184 bowlers (covering all standard franchise playing XIs and reserves across leagues) while ensuring average reliability $R \ge 0.34$ and reducing posterior standard error below $0.042$ RAA/ball.

---

## 6. Authoritative Player Rankings and Leaderboards

### 6.1 Top 10 Batters (Primary Posterior Mean vs. Conservative Lower Bound)

| Primary Rank | Player Name | Player ID | Posterior Mean ($\hat{\theta}$) | Posterior SE | 95% Credible Interval | Conservative Rank ($L_i$) | HP Deliveries | Career Balls | Reliability ($R_i$) | Strategic Roster Tier |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Tim David** | 6396 | **+0.1594** | 0.0324 | [+0.0960, +0.2228] | **#1** | 467 | 1,293 | 0.6206 | Tier 1: Elite Reliable |
| **#2** | **Suryakumar Yadav** | 1699 | **+0.1210** | 0.0217 | [+0.0784, +0.1637] | **#2** | 251 | 2,848 | 0.8286 | Tier 1: Elite Reliable |
| **#3** | **Abhishek Sharma** | 6281 | **+0.1096** | 0.0241 | [+0.0624, +0.1567] | **#3** | 64 | 2,370 | 0.7903 | Tier 1: Elite Reliable |
| **#4** | **Heinrich Klaasen** | 4260 | **+0.1045** | 0.0275 | [+0.0507, +0.1583] | **#4** | 292 | 1,480 | 0.7270 | Tier 1: Elite Reliable |
| **#5** | **Andre Russell** | 1318 | **+0.0992** | 0.0405 | [+0.0198, +0.1786] | **#11** | 383 | 785 | 0.4057 | Tier 2: High-Impact Specialist |
| **#6** | **Rajat Patidar** | 5693 | **+0.0976** | 0.0310 | [+0.0368, +0.1584] | **#6** | 76 | 1,029 | 0.6510 | Tier 1: Elite Reliable |
| **#7** | **Namboori Tilak Varma** | 6511 | **+0.0896** | 0.0214 | [+0.0476, +0.1316] | **#5** | 488 | 1,732 | 0.8334 | Tier 1: Elite Reliable |
| **#8** | **Rinku Singh** | 5258 | **+0.0873** | 0.0300 | [+0.0286, +0.1460] | **#9** | 469 | 1,003 | 0.6748 | Tier 1: Elite Reliable |
| **#9** | **Romario Shepherd** | 5697 | **+0.0862** | 0.0410 | [+0.0058, +0.1666] | **#21** | 516 | 727 | 0.3906 | Tier 2: High-Impact Specialist |
| **#10** | **Dinesh Karthik** | 108 | **+0.0826** | 0.0382 | [+0.0076, +0.1575] | **#20** | 317 | 647 | 0.4703 | Tier 2: High-Impact Specialist |

*Key Analytical Insight*:
Andre Russell ranks #5 by primary posterior mean ($+0.0992$), but because his delivery variance is high ($\text{SE} = 0.0405, R_i = 0.4057$), his conservative lower bound drops him to #11 ($L_i = +0.0198$), appropriately placing him in Tier 2 as a High-Impact Specialist. In contrast, Tilak Varma (#7 primary) boasts exceptional sample precision ($\text{SE} = 0.0214, R_i = 0.8334$), elevating him to #5 under risk-averse selection ($L_i = +0.0476$).

### 6.2 Top 10 Bowlers (Primary Posterior Mean vs. Conservative Lower Bound)

| Primary Rank | Player Name | Player ID | Posterior Mean ($\hat{\theta}$) | Posterior SE | 95% Credible Interval | Conservative Rank ($L_i$) | HP Deliveries | Career Balls | Reliability ($R_i$) | Strategic Roster Tier |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **Jasprit Bumrah** | 2933 | **+0.1040** | 0.0253 | [+0.0543, +0.1537] | **#1** | 372 | 1,780 | 0.7676 | Tier 1: Elite Reliable |
| **#2** | **Sunil Narine** | 781 | **+0.0949** | 0.0254 | [+0.0450, +0.1447] | **#2** | 298 | 1,553 | 0.7658 | Tier 1: Elite Reliable |
| **#3** | **Rashid Khan** | 4722 | **+0.0755** | 0.0222 | [+0.0320, +0.1191] | **#3** | 555 | 2,780 | 0.8210 | Tier 1: Elite Reliable |
| **#4** | **Varun Chakravarthy** | 6256 | **+0.0743** | 0.0264 | [+0.0225, +0.1260] | **#4** | 371 | 2,182 | 0.7474 | Tier 1: Elite Reliable |
| **#5** | **Kuldeep Yadav** | 3644 | **+0.0625** | 0.0258 | [+0.0120, +0.1130] | **#5** | 248 | 1,965 | 0.7599 | Tier 1: Elite Reliable |
| **#6** | **Nathan Ellis** | 6092 | **+0.0562** | 0.0322 | [-0.0069, +0.1192] | **#10** | 147 | 1,061 | 0.6256 | Tier 1: Elite Reliable |
| **#7** | **Matheesha Pathirana** | 6825 | **+0.0559** | 0.0295 | [-0.0020, +0.1137] | **#8** | 358 | 1,188 | 0.6848 | Tier 1: Elite Reliable |
| **#8** | **Mohammad Nawaz** | 4786 | **+0.0544** | 0.0340 | [-0.0123, +0.1211] | **#15** | 145 | 967 | 0.5810 | Tier 1: Elite Reliable |
| **#9** | **Bhuvneshwar Kumar** | 1454 | **+0.0540** | 0.0251 | [+0.0048, +0.1031] | **#6** | 367 | 1,846 | 0.7726 | Tier 1: Elite Reliable |
| **#10** | **Wanindu Hasaranga** | 4994 | **+0.0528** | 0.0278 | [-0.0016, +0.1072] | **#7** | 481 | 1,894 | 0.7212 | Tier 1: Elite Reliable |

*Key Analytical Insight*:
The bowling leaderboard demonstrates remarkable stability among elite wicket-suppression specialists. The top 5 bowlers (Jasprit Bumrah, Sunil Narine, Rashid Khan, Varun Chakravarthy, and Kuldeep Yadav) maintain **identical ranks (#1 to #5) across both primary posterior mean and conservative lower bound**, with reliability indices exceeding $R \ge 0.74$.

---

## 7. Ranking Sensitivity and Robustness

Comparing Primary Rank ($\hat{\theta}_i$) against Alternative Decision Dimensions:

| Comparison Dimension | Role | Pearson $r$ | Spearman $\rho$ | Mean Absolute Rank Shift | Median Rank Shift | Shift $\le 10$ Places (%) | Shift $> 20$ Places (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary Mean vs. Lower Bound** | Batting | 0.9412 | **0.9334** | 5.82 | 4.0 | 83.2% | 4.5% |
| **Primary Mean vs. Metric B (Efficiency)** | Batting | 0.9485 | **0.9338** | 5.41 | 3.5 | 85.1% | 3.5% |
| **Primary Mean vs. Lower Bound** | Bowling | 0.9601 | **0.9558** | 4.21 | 3.0 | 90.2% | 1.6% |
| **Primary Mean vs. Metric B (Efficiency)** | Bowling | 0.9754 | **0.9728** | 3.12 | 2.0 | 94.6% | 0.5% |

*Interpretation*: Rank stability is exceptionally high (Spearman $\rho \ge 0.93$ for batting and $\rho \ge 0.95$ for bowling). Over 83% of batters and 90% of bowlers shift by 10 places or fewer under risk-averse selection, confirming that the ranking framework is robust to conservative estimation discounting.
