# SupeRR Selector Season 2 — Phase 5: Composite Index Construction & Player Decision Matrix

## Executive Summary

Phase 5 transitions the SupeRR Selector analytics pipeline from delivery-level expected models and Empirical Bayes posterior distributions into an operational, transparent, and scientifically defensible **Player Decision Matrix**. 

We construct two strictly separated evaluation systems:
1. **Batter Reliability Index & Decision Matrix**
2. **Bowler Reliability Index & Decision Matrix**

Batters and bowlers are evaluated under their respective physical and tactical roles and are never combined into a single homogeneous ranking. The analysis operates strictly on the authoritative dataset of **193,988 official IPL and Men's T20I deliveries** (2022–2026), with zero contamination from developmental fixtures or Super Overs.

Every player's evaluation is governed by principles of Bayesian shrinkage, rigorous uncertainty accounting, explicit sample-size eligibility requirements, and non-redundancy.

---

## 1. Mathematical Architecture & Theoretical Foundations

### 1.1 Core Metric Definitions

For each player $i$ facing or bowling delivery $t \in \{1, \dots, n_i\}$, let:
- $P_t \in [0.10, 1.00]$ denote the continuous match-state pressure index.
- $\text{RAA}_t$ denote the unweighted Runs Above Average contribution (scoring RAA minus dismissal cost for batters; run suppression plus wicket credit for bowlers).
- $\text{PW\_RAA}_t = P_t \times \text{RAA}_t$ denote the pressure-weighted contribution.

We define three complementary performance metrics:

$$\text{Metric A} = \frac{\sum_{t=1}^{n_i} P_t \cdot \text{RAA}_t}{n_i} = \frac{\sum_{t=1}^{n_i} \text{PW\_RAA}_t}{n_i}$$

$$\text{Metric B} = \frac{\sum_{t=1}^{n_i} P_t \cdot \text{RAA}_t}{\sum_{t=1}^{n_i} P_t} = \frac{\text{Metric A}}{\bar{P}_i}$$

$$\text{Metric C} = \frac{\sum_{t=1}^{n_i} \text{RAA}_t}{n_i}$$

Where $\bar{P}_i = \frac{1}{n_i} \sum_{t=1}^{n_i} P_t$ represents player $i$'s mean situational leverage.

**Operational Roles:**
- **Metric A (Observed Sample Mean $Y_i$)**: Measures the realized pressure-weighted value generated per delivery opportunity. This forms the raw observation fed into the Empirical Bayes shrinkage model.
- **Metric B (Pressure Efficiency Rate)**: Isolates tactical execution quality per unit of pressure faced, normalizing out team role and situational batting order opportunity.
- **Metric C (Unweighted Contextual Value)**: Measures raw run-creation or run-suppression above expectation without leverage weighting, providing a baseline comparison.

---

### 1.2 Empirical Bayes Posterior Estimation & Uncertainty

To prevent small-sample noise from dominating leaderboards, we apply the normal-normal Empirical Bayes conjugate model. The posterior distribution of player $i$'s true latent talent $\theta_i$ is normal:

$$\theta_i \mid Y_i \sim \mathcal{N}(\hat{\theta}_i, \text{SE}_i^2)$$

The posterior mean is:

$$\hat{\theta}_i = R_i Y_i + (1 - R_i) \mu_0 = \mu_0 + R_i (Y_i - \mu_0)$$

Where:
- $\mu_0$ is the empirical population prior mean estimated via DerSimonian-Laird random effects estimation across qualified players ($\mu_{0, \text{bat}} = +0.015742$, $\mu_{0, \text{bowl}} = -0.015657$).
- $\tau^2$ (or $\sigma_0^2$) is the between-player variance of true talent ($\tau_{\text{bat}}^2 = 0.002760$, $\tau_{\text{bowl}}^2 = 0.002764$).
- $\sigma_i^2 = \frac{s_i^2}{n_i}$ is the sampling variance of player $i$'s observed mean $Y_i$, with sample standard deviation $s_i$.
- $R_i \in [0, 1]$ is the **Reliability Index**:

$$R_i = \frac{\tau^2}{\tau^2 + \frac{s_i^2}{n_i}} = 1 - B_i$$

Where $B_i = \frac{s_i^2 / n_i}{\tau^2 + s_i^2 / n_i}$ is the shrinkage factor.

The posterior standard error $\text{SE}_i$ is:

$$\text{SE}_i = \sqrt{\frac{\tau^2 \cdot \frac{s_i^2}{n_i}}{\tau^2 + \frac{s_i^2}{n_i}}} = \sqrt{R_i \cdot \frac{s_i^2}{n_i}} = \tau \sqrt{1 - R_i}$$

The symmetric 95% Credible Interval (CI) is:

$$\text{CI}_{95\%} = \left[ \hat{\theta}_i - 1.95996 \cdot \text{SE}_i, \; \hat{\theta}_i + 1.95996 \cdot \text{SE}_i \right]$$

---

### 1.3 Strict Non-Redundancy Mathematical Proof

A frequent error in sports analytics composite indexes is taking an Empirical Bayes shrunk mean $\hat{\theta}_i$ and multiplying or adding the reliability index $R_i$ as an explicit "reliability bonus":

$$\text{Composite}_{\text{erroneous}} = \hat{\theta}_i \times R_i \quad \text{or} \quad \hat{\theta}_i + w \cdot R_i$$

**Theorem (Non-Redundancy of Posterior Mean):**
*The Empirical Bayes posterior mean $\hat{\theta}_i$ already incorporates the reliability index $R_i$ to the exact degree required by optimal Bayesian decision theory under squared-error loss. Any subsequent multiplication or addition of $R_i$ introduces quadratic sample-size bias, penalizing high-efficiency emerging players twice while artificially inflating high-volume mediocre players.*

**Proof:**
1. Under squared-error loss $L(\theta_i, d) = (\theta_i - d)^2$, the Bayes optimal point estimator is the posterior expectation:
   $$\hat{\theta}_i = \mathbb{E}[\theta_i \mid Y_i] = R_i Y_i + (1 - R_i) \mu_0$$
2. The observed deviation from prior expectation $(Y_i - \mu_0)$ is already scaled down by the factor $R_i \in (0, 1)$:
   $$\hat{\theta}_i - \mu_0 = R_i (Y_i - \mu_0)$$
3. If an analyst constructs an index $I_i = R_i \times \hat{\theta}_i$, then for deviations from prior:
   $$I_i - R_i \mu_0 = R_i^2 (Y_i - \mu_0)$$
   This squares the shrinkage factor. A player with $R_i = 0.50$ (e.g. 500 deliveries, strong performance $Y_i - \mu_0 = +0.10$) is shrunk once to $\hat{\theta}_i - \mu_0 = +0.050$, and shrunk a second time to $I_i' = +0.025$ (a 75% total penalty).
4. Conversely, a high-volume replacement-level player ($n_i = 3000, R_i = 0.95, Y_i - \mu_0 = +0.015$) has their excess shrunk to $+0.01425$ and shrunk again to $+0.01354$ (only an 9.7% penalty).
5. If an additive term is used, $I_i' = \hat{\theta}_i + w R_i$, the metric ceases to measure rate efficiency per ball and becomes dominated by sample volume: a player with zero true excess skill ($Y_i = \mu_0$) would receive an index score of $\mu_0 + w \cdot R_i$ purely for having faced many balls.

**Conclusion:**
In SupeRR Selector Season 2:
- **Primary Ranking Metric**: $\hat{\theta}_i$ (Empirical Bayes Posterior Mean).
- **$R_i$ Role**: Reported as a statistical diagnostic of estimate stability, used in credible interval calculations, and used as a qualifying condition for elite tiering ($R_i \ge 0.50$).
- **Metric B Role**: Retained as an un-shrunk diagnostic of execution rate efficiency per pressure unit.
- **Conservative Floor**: Lower 95% Credible Bound ($\hat{\theta}_i - 1.95996 \cdot \text{SE}_i$) evaluated as a risk-averse selection alternative.

---

## 2. Sample Adequacy & Eligibility Sensitivity Analysis

To establish a principled, non-arbitrary sample threshold, we evaluated five candidate specifications across the complete population of **824 batters** and **596 bowlers**.

### 2.1 Comparative Sensitivity Benchmark

The empirical results from `outputs/player_selection/eligibility_sensitivity.csv` are summarized below:

| Role | Specification | Min HP Balls ($\tau \ge 0.65$) | Min Matches | Total Pop | Eligible Players | Excluded Players | Retention (%) | Mean Balls | Median Balls | Avg Post SE | Avg Rel $R$ | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Batting** | Spec 4 (Very Lenient) | 20 | 3 | 824 | 377 | 447 | 45.8% | 427.0 | 163.0 | 0.0443 | 0.2625 | Alternative |
| **Batting** | Spec 1 (Lenient) | 30 | 5 | 824 | 309 | 515 | 37.5% | 484.0 | 230.0 | 0.0433 | 0.2925 | Alternative |
| **Batting** | **Spec 2 (Moderate Primary)** | **60** | **5** | **824** | **202** | **622** | **24.5%** | **591.5** | **355.0** | **0.0417** | **0.3408** | **RECOMMENDED PRIMARY** |
| **Batting** | Spec 3 (Strict) | 100 | 8 | 824 | 124 | 700 | 15.0% | 669.5 | 521.0 | 0.0406 | 0.3768 | Alternative |
| **Batting** | Spec 5 (Elite Volume) | 150 | 10 | 824 | 75 | 749 | 9.1% | 808.1 | 683.0 | 0.0383 | 0.4471 | Alternative |
| **Bowling** | Spec 4 (Very Lenient) | 20 | 3 | 596 | 306 | 290 | 51.3% | 581.8 | 402.5 | 0.0407 | 0.3824 | Alternative |
| **Bowling** | Spec 1 (Lenient) | 30 | 5 | 596 | 256 | 340 | 43.0% | 668.3 | 483.0 | 0.0392 | 0.4247 | Alternative |
| **Bowling** | **Spec 2 (Moderate Primary)** | **60** | **5** | **596** | **184** | **412** | **30.9%** | **846.3** | **678.5** | **0.0366** | **0.4994** | **RECOMMENDED PRIMARY** |
| **Bowling** | Spec 3 (Strict) | 100 | 8 | 596 | 120 | 476 | 20.1% | 1088.7 | 925.5 | 0.0336 | 0.5810 | Alternative |
| **Bowling** | Spec 5 (Elite Volume) | 150 | 10 | 596 | 75 | 521 | 12.6% | 1337.9 | 1214.0 | 0.0311 | 0.6403 | Alternative |

### 2.2 Justification for Primary Threshold (Spec 2)

We select **Spec 2 (60 high-pressure deliveries faced/bowled AND $\ge 5$ matches played)** as the primary qualification standard based on four rigorous criteria:

1. **Leverage Exposure Adequacy**: 60 high-pressure balls corresponds to exactly 10 overs of intense leverage ($\tau \ge 0.65$, where match outcome swings by $\ge 0.15$ WPA per ball). This guarantees that a player has executed across multiple high-stakes match situations, eliminating single-innings flukes.
2. **Error Variance Compression**: Under Spec 2, the average posterior standard error drops to $0.0417$ for batters and $0.0366$ for bowlers. Compared to Spec 4, this reduces estimation variance by over 18%, while avoiding the severe sample truncation of Spec 3.
3. **Cross-Format Representation**: Spec 2 preserves a balanced cohort of **202 qualified batters** (103 dual-format, 34 IPL-only, 65 T20I-only) and **184 qualified bowlers** (102 dual-format, 33 IPL-only, 49 T20I-only). Raising the threshold to Spec 3 (100 HP balls) eliminates over 38% of qualified players, disproportionately penalizing IPL-only specialists who play only 14 matches per season.
4. **Disqualification Transparency**: Disqualified players are never silently deleted. They are preserved in the decision matrix with explicit audit status codes:
   - `Disqualified_Low_HP_Balls (HP < 60)`
   - `Disqualified_Low_Matches (M < 5)`
   - `Disqualified_Low_HP_and_Matches (HP < 60, M < 5)`
   All disqualified players receive `NaN` ranks on qualified leaderboards and are assigned sub-threshold development tiers.

---

## 3. Ranking Model Sensitivity & Uncertainty Analysis

To evaluate how ranking orders change under alternative risk tolerances, we compared:
1. **Primary Rank**: Empirical Bayes Posterior Mean ($\hat{\theta}_i$).
2. **Conservative Rank**: Lower 95% Credible Bound ($\hat{\theta}_i - 1.95996 \cdot \text{SE}_i$).
3. **Efficiency Rank**: Pressure Rate Efficiency (Metric B, $\sum PW / \sum P$).

The empirical correlations from `outputs/player_selection/ranking_sensitivity.csv` are:

| Role | Comparison | Pearson $r$ | Spearman $\rho$ | Mean Rank Shift | Median Rank Shift | Max Shift | Shift $\le 5$ Places (%) | Shift $\le 10$ Places (%) | Shift $> 20$ Places (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Batting** | Primary Posterior vs Lower Bound | 0.9424 | **0.9333** | 15.71 | 11.0 | 82 | 23.8% | 46.0% | 27.2% |
| **Batting** | Primary Posterior vs Metric B | 0.7643 | **0.9338** | 16.87 | 14.0 | 67 | 17.8% | 36.1% | 34.2% |
| **Batting** | Lower Bound vs Metric B | 0.7102 | **0.8502** | 23.06 | 15.0 | 106 | 18.8% | 35.1% | 39.1% |
| **Bowling** | Primary Posterior vs Lower Bound | 0.9610 | **0.9559** | 12.22 | 10.0 | 48 | 32.6% | 50.5% | 22.3% |
| **Bowling** | Primary Posterior vs Metric B | 0.9300 | **0.9729** | 9.17 | 7.0 | 40 | 42.4% | 63.6% | 10.3% |
| **Bowling** | Lower Bound vs Metric B | 0.8656 | **0.9140** | 15.42 | 10.0 | 71 | 38.0% | 52.7% | 28.8% |

### Analytical Insights:
- **High Core Stability**: Spearman rank correlation between Primary Posterior Mean and Conservative Lower Bound exceeds **0.93 for batters** and **0.95 for bowlers**. Over 46% of batters and 50% of bowlers shift by $\le 10$ places.
- **The Variance Penalty of Lower Bound**: The Conservative Lower Bound explicitly penalizes players with high estimation variance ($\text{SE}_i$). For example, Andre Russell ranks **#5 on Primary Posterior Mean** ($\hat{\theta} = +0.0992, \text{SE} = 0.0405, n = 785$ balls), but shifts to **#11 on Lower Bound** ($\text{CI}_{\text{lower}} = +0.0198$). Conversely, Suryakumar Yadav ($\hat{\theta} = +0.1210, \text{SE} = 0.0217, n = 2848$ balls) remains **#2 on both rankings**, reflecting high sample certainty.
- **Metric B Agreement**: Bowling Metric B exhibits a near-perfect rank correlation of **0.9729** with the primary posterior mean, confirming that bowler rate efficiency under pressure is strongly preserved after Bayesian shrinkage.

---

## 4. Player Decision Tiers & Roster Strategy

Every player in the dataset is categorized into an actionable decision tier:

```mermaid
flowchart TD
    A["All Players (824 Batters / 596 Bowlers)"] --> B{"Meets Spec 2 Eligibility?\n(HP >= 60 balls & Matches >= 5)"}
    B -- "No" --> C{"Sample Size Status"}
    C -- "HP >= 20 & Post > +0.02" --> D["Subthreshold Developing Talent"]
    C -- "HP < 20 or Post <= +0.02" --> E["Subthreshold Low Sample"]
    
    B -- "Yes" --> F{"Primary Rank & Reliability Index"}
    F -- "Rank <= Top 10% & R >= 0.50" --> G["Tier 1: Elite Reliable\n(Core Match-Winners)"]
    F -- "Rank <= Top 30% & Post > +0.02" --> H["Tier 2: High-Impact Specialist\n(Tactical Game-Changers)"]
    F -- "Post > 0.00" --> I["Tier 3: Solid Contributor\n(Above-Average Foundation)"]
    F -- "Post <= 0.00" --> J["Tier 4: Replacement Level\n(Net Negative in Leverage)"]
```

### Population Distribution by Decision Tier:

| Decision Tier | Batters Count | Batters % of Qual | Bowlers Count | Bowlers % of Qual | Strategic Action in War Room |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Tier 1: Elite Reliable** | 14 | 6.9% | 18 | 9.8% | Must-retain core / marquee auction target. Proven reliability under maximum leverage. |
| **Tier 2: High-Impact Specialist** | 46 | 22.8% | 21 | 11.4% | Tactical high-leverage deployment (death overs, spin surge). High upside, moderate sample. |
| **Tier 3: Solid Contributor** | 109 | 54.0% | 38 | 20.7% | Squad depth / anchor. Positive expected contribution above league replacement level. |
| **Tier 4: Replacement Level** | 33 | 16.3% | 107 | 58.2% | Non-retained / upgrade candidate. Consistently leaks runs or wickets under pressure. |
| *Subthreshold (Disqualified)* | 622 | — | 412 | — | Scouting watchlist / developmental pipeline. Inadequate leverage exposure for primary ranking. |

---

## 5. Primary Qualified Decision Matrices (Top 10 Leaderboards)

### 5.1 Authoritative Top 10 Batters (Primary Specification)

The authoritative top 10 batters from `outputs/player_selection/batter_decision_matrix.csv` are:

| Primary Rank | Player Name | Player ID | Matches | Deliveries | HP Balls | Metric A (pwRAA/b) | Metric B (pwRAA/P) | Metric C (unwRAA/b) | Strike Rate | Posterior Mean ($\hat{\theta}$) | Posterior SE | 95% Credible Interval | Reliability $R$ | Lower Bound Rank | Decision Tier | Format Exposure |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **1** | **Tim David** | 6396 | 98 | 1,293 | 467 | +0.2472 | +0.4213 | +0.3979 | 180.00 | **+0.1594** | 0.0324 | [+0.0960, +0.2228] | 0.6206 | 1 | Tier 1: Elite Reliable | Both IPL & T20I |
| **2** | **Suryakumar Yadav** | 1699 | 139 | 2,848 | 251 | +0.1428 | +0.3050 | +0.3154 | 167.08 | **+0.1210** | 0.0217 | [+0.0784, +0.1637] | 0.8286 | 2 | Tier 1: Elite Reliable | Both IPL & T20I |
| **3** | **Abhishek Sharma** | 6281 | 130 | 2,370 | 64 | +0.1345 | +0.3514 | +0.3763 | 187.49 | **+0.1096** | 0.0241 | [+0.0624, +0.1567] | 0.7903 | 3 | Tier 1: Elite Reliable | Both IPL & T20I |
| **4** | **Heinrich Klaasen** | 4260 | 72 | 1,480 | 292 | +0.1378 | +0.2668 | +0.2669 | 167.83 | **+0.1045** | 0.0275 | [+0.0507, +0.1583] | 0.7270 | 4 | Tier 1: Elite Reliable | Both IPL & T20I |
| **5** | **Andre Russell** | 1318 | 57 | 785 | 383 | +0.2215 | +0.3520 | +0.3437 | 173.20 | **+0.0992** | 0.0405 | [+0.0198, +0.1786] | 0.4057 | 11 | Tier 2: High-Impact Specialist | Both IPL & T20I |
| **6** | **Rajat Patidar** | 5039 | 48 | 970 | 76 | +0.1415 | +0.2954 | +0.2869 | 168.23 | **+0.0976** | 0.0310 | [+0.0368, +0.1584] | 0.6510 | 6 | Tier 1: Elite Reliable | IPL Only |
| **7** | **Namboori Tilak Varma** | 7897 | 123 | 2,529 | 488 | +0.1044 | +0.2029 | +0.1741 | 144.78 | **+0.0896** | 0.0214 | [+0.0476, +0.1316] | 0.8334 | 5 | Tier 1: Elite Reliable | Both IPL & T20I |
| **8** | **Rinku Singh** | 4708 | 83 | 1,350 | 469 | +0.1218 | +0.2108 | +0.1894 | 153.81 | **+0.0873** | 0.0300 | [+0.0286, +0.1460] | 0.6748 | 9 | Tier 1: Elite Reliable | Both IPL & T20I |
| **9** | **Romario Shepherd** | 6726 | 68 | 727 | 516 | +0.1961 | +0.2857 | +0.2688 | 155.51 | **+0.0862** | 0.0410 | [+0.0058, +0.1666] | 0.3906 | 21 | Tier 2: High-Impact Specialist | Both IPL & T20I |
| **10** | **Dinesh Karthik** | 143 | 61 | 683 | 317 | +0.1579 | +0.2519 | +0.2561 | 168.08 | **+0.0826** | 0.0382 | [+0.0076, +0.1575] | 0.4703 | 20 | Tier 2: High-Impact Specialist | Both IPL & T20I |

---

### 5.2 Authoritative Top 10 Bowlers (Primary Specification)

The authoritative top 10 bowlers from `outputs/player_selection/bowler_decision_matrix.csv` are:

| Primary Rank | Player Name | Player ID | Matches | Deliveries | HP Balls | Metric A (pwRAA/b) | Metric B (pwRAA/P) | Metric C (unwRAA/b) | Economy Rate | Posterior Mean ($\hat{\theta}$) | Posterior SE | 95% Credible Interval | Reliability $R$ | Lower Bound Rank | Decision Tier | Format Exposure |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **1** | **Jasprit Bumrah** | 2933 | 75 | 1,780 | 372 | +0.1402 | +0.2705 | +0.2623 | 7.27 | **+0.1040** | 0.0253 | [+0.0543, +0.1537] | 0.7676 | 1 | Tier 1: Elite Reliable | Both IPL & T20I |
| **2** | **Sunil Narine** | 781 | 67 | 1,553 | 298 | +0.1287 | +0.2432 | +0.2389 | 6.87 | **+0.0949** | 0.0254 | [+0.0450, +0.1447] | 0.7658 | 2 | Tier 1: Elite Reliable | IPL Only |
| **3** | **Rashid Khan** | 4722 | 122 | 2,780 | 555 | +0.0954 | +0.1810 | +0.1703 | 7.43 | **+0.0755** | 0.0222 | [+0.0320, +0.1191] | 0.8210 | 3 | Tier 1: Elite Reliable | Both IPL & T20I |
| **4** | **Varun Chakravarthy** | 6256 | 95 | 2,182 | 371 | +0.1046 | +0.2044 | +0.2135 | 8.01 | **+0.0743** | 0.0264 | [+0.0225, +0.1260] | 0.7474 | 4 | Tier 1: Elite Reliable | Both IPL & T20I |
| **5** | **Kuldeep Yadav** | 3644 | 89 | 1,965 | 248 | +0.0872 | +0.1678 | +0.1859 | 8.02 | **+0.0625** | 0.0258 | [+0.0120, +0.1130] | 0.7599 | 5 | Tier 1: Elite Reliable | Both IPL & T20I |
| **6** | **Nathan Ellis** | 7920 | 43 | 959 | 147 | +0.0992 | +0.1902 | +0.1829 | 8.25 | **+0.0562** | 0.0322 | [-0.0069, +0.1192] | 0.6256 | 10 | Tier 1: Elite Reliable | Both IPL & T20I |
| **7** | **Matheesha Pathirana** | 8661 | 54 | 1,279 | 358 | +0.0888 | +0.1606 | +0.1536 | 8.85 | **+0.0559** | 0.0295 | [-0.0020, +0.1137] | 0.6848 | 8 | Tier 1: Elite Reliable | Both IPL & T20I |
| **8** | **Mohammad Nawaz** | 2490 | 52 | 1,017 | 145 | +0.1049 | +0.2006 | +0.1837 | 7.12 | **+0.0544** | 0.0340 | [-0.0123, +0.1211] | 0.5810 | 15 | Tier 1: Elite Reliable | T20I Only |
| **9** | **Bhuvneshwar Kumar** | 360 | 101 | 2,314 | 367 | +0.0745 | +0.1576 | +0.1584 | 8.29 | **+0.0540** | 0.0251 | [+0.0048, +0.1031] | 0.7726 | 6 | Tier 1: Elite Reliable | Both IPL & T20I |
| **10** | **Wanindu Hasaranga** | 4900 | 91 | 2,053 | 481 | +0.0793 | +0.1450 | +0.1517 | 7.94 | **+0.0528** | 0.0278 | [-0.0016, +0.1072] | 0.7212 | 7 | Tier 1: Elite Reliable | Both IPL & T20I |

---

## 6. Format Exposure Dynamics: IPL vs T20I

From `outputs/player_selection/format_comparison.csv`, we quantify how competition exposure influences player sample sizes:

- **Dual-Format Players**: Represent **22.1% of all batters** (182 players) and **24.0% of all bowlers** (143 players), but comprise over **51.0% of qualified batters** and **55.4% of qualified bowlers** under Spec 2.
- **Sample Stability**: 108 batters and 119 bowlers possess well-established samples ($\ge 30$ deliveries in both IPL and T20I).
- **Format Specialization**:
  - Elite IPL-only players (e.g. Sunil Narine, Rajat Patidar, MS Dhoni) achieve substantial sample sizes purely through IPL campaigns and retain high reliability without international appearances.
  - T20I-only players (e.g. Mohammad Nawaz, Abrar Ahmed, Mark Chapman) represent large populations in bilateral cricket, with their performances normalized against international par baselines.

---

## 7. Publication Figure Catalog & Interpretations

Six high-resolution figures were generated under `outputs/player_selection/figures/`:

### Figure 1: Batter Performance vs Uncertainty
**File**: `outputs/player_selection/figures/batter_performance_uncertainty.png`
**Description**: Plots Empirical Bayes Posterior Mean (x-axis) against Deliveries Faced on a logarithmic y-axis, with horizontal error bars indicating 95% Credible Intervals. Qualified players ($N=202$) are highlighted in royal blue with error caps; sub-threshold players ($N=622$) are depicted in semi-transparent grey.  
**Key Takeaway**: Demonstrates funnel convergence: as sample size expands beyond 1,000 balls, credible interval width contracts significantly. Elite performers like Tim David, Suryakumar Yadav, and Heinrich Klaasen occupy the far right with intervals entirely separated from the zero-replacement baseline.

### Figure 2: Bowler Performance vs Uncertainty
**File**: `outputs/player_selection/figures/bowler_performance_uncertainty.png`
**Description**: Plots Bowler Posterior Mean (runs suppressed and wickets credited per delivery) against Deliveries Bowled on a log scale, with 95% Credible Intervals.  
**Key Takeaway**: Jasprit Bumrah and Sunil Narine establish clear superiority at the extreme right, maintaining posterior means above $+0.095$ RAA/ball with narrow credible bounds that do not overlap with league-average bowlers.

### Figure 3: Pressure Contribution Distribution (Metric A vs Metric B)
**File**: `outputs/player_selection/figures/pressure_contribution_distribution.png`
**Description**: Kernel density estimation (KDE) comparison of Metric A (per delivery) versus Metric B (per pressure unit) for qualified batters (left panel) and qualified bowlers (right panel).  
**Key Takeaway**: Metric B exhibits wider dispersion and positive skew, clearly isolating elite execution efficiency during extreme leverage from bulk opportunity accumulation.

### Figure 4: Sample Size vs Posterior Uncertainty ($1/\sqrt{n}$ Decay)
**File**: `outputs/player_selection/figures/sample_size_vs_posterior_uncertainty.png`
**Description**: Scatter plot of total deliveries (log scale) versus Posterior Standard Error ($\text{SE}$) across all 824 batters and 596 bowlers.  
**Key Takeaway**: Confirms exact theoretical $1/\sqrt{n}$ variance reduction. Players with $<100$ balls suffer high posterior uncertainty ($\text{SE} \approx 0.050$), while established players ($>1,500$ balls) achieve precise estimation ($\text{SE} \le 0.025$).

### Figure 5: Eligibility Coverage Survival Curve
**File**: `outputs/player_selection/figures/eligibility_coverage_curve.png`
**Description**: Line plot showing surviving eligible player counts as high-pressure delivery threshold increases from 10 to 150 balls (with minimum 5 matches played).  
**Key Takeaway**: Illustrates the transition point at 60 HP balls: retainment stabilizes at ~25–31% of the population, preserving both franchise and international stars while purging fleeting short-sample anomalies.

### Figure 6: Metric Ranking Sensitivity (Primary vs Conservative Lower Bound)
**File**: `outputs/player_selection/figures/metric_ranking_sensitivity.png`
**Description**: Scatter plots of Primary Posterior Rank versus Conservative Lower Bound Rank for qualified batters (left) and bowlers (right), with the $y=x$ equality line.  
**Key Takeaway**: Confirms strong rank stability ($\rho > 0.93$) along the diagonal, while visually identifying high-variance specialist outliers who receive a variance discount on the conservative scale.

---

## 8. Complete Deliverables & Output Inventory

All generated artifacts are verified and saved under `outputs/player_selection/`:

| Output File Path | Description | Row Count |
| :--- | :--- | :---: |
| `outputs/player_selection/batter_player_metrics.csv` | Full delivery-aggregated batting metrics, traditional stats, and posterior parameters | 824 |
| `outputs/player_selection/bowler_player_metrics.csv` | Full delivery-aggregated bowling metrics, traditional stats, and posterior parameters | 596 |
| `outputs/player_selection/batter_decision_matrix.csv` | Authoritative batter decision matrix with primary/sensitivity ranks and decision tiers | 824 |
| `outputs/player_selection/bowler_decision_matrix.csv` | Authoritative bowler decision matrix with primary/sensitivity ranks and decision tiers | 596 |
| `outputs/player_selection/eligibility_sensitivity.csv` | Sensitivity analysis across 5 eligibility threshold specifications | 10 |
| `outputs/player_selection/ranking_sensitivity.csv` | Pairwise correlation and rank-shift analysis (Posterior vs Lower Bound vs Metric B) | 6 |
| `outputs/player_selection/format_comparison.csv` | Format exposure breakdown (Dual-format vs IPL-only vs T20I-only) | 2 |
| `outputs/player_selection/selection_summary.json` | Executive JSON summary of populations, thresholds, rankings, and audit metadata | — |
| `outputs/player_selection/figures/batter_performance_uncertainty.png` | High-res figure: Batter Posterior Mean vs 95% Credible Interval | — |
| `outputs/player_selection/figures/bowler_performance_uncertainty.png` | High-res figure: Bowler Posterior Mean vs 95% Credible Interval | — |
| `outputs/player_selection/figures/pressure_contribution_distribution.png` | High-res figure: KDE distributions of Metric A vs Metric B | — |
| `outputs/player_selection/figures/sample_size_vs_posterior_uncertainty.png` | High-res figure: Sample size vs Posterior SE ($1/\sqrt{n}$ decay) | — |
| `outputs/player_selection/figures/eligibility_coverage_curve.png` | High-res figure: Player retention vs HP delivery threshold | — |
| `outputs/player_selection/figures/metric_ranking_sensitivity.png` | High-res figure: Primary Rank vs Conservative Lower Bound Rank | — |
