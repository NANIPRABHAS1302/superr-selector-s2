# Research Gap, Analytical Objectives, and Scientific Contributions

## 1. Context and Problem Statement

Twenty20 (T20) cricket has evolved into a multi-billion-dollar global sports enterprise characterized by ultra-short match durations (typically 120 legal deliveries per innings), high-frequency decision making, and razor-thin victory margins. Professional franchises in competitions such as the Indian Premier League (IPL) and national teams competing in Men's T20 Internationals (T20I) invest millions of dollars in player acquisitions through auctions and recruitment drafts.

Despite the sophistication of financial operations, player evaluation and scouting in elite cricket continue to rely predominantly on uncontextualized descriptive statistics:
- **Batters**: Total runs, batting average ($\text{Runs}/\text{Dismissals}$), and strike rate ($100 \times \text{Runs}/\text{Balls}$).
- **Bowlers**: Total wickets, bowling average ($\text{Runs}/\text{Wickets}$), and economy rate ($6 \times \text{Runs}/\text{Balls}$).

These metrics exhibit severe mathematical and conceptual pathologies:
1. **Context Insensitivity**: A single scored in the 2nd over of an unpressured chase is treated identically to a single scored off the final ball requiring one run to win.
2. **Pitch and Venue Confounding**: Batting strike rates achieved on high-scoring batting paradises (e.g., Bengaluru, where par exceeds 9.5 RPO) are conflated with strike rates on low-scoring spin tracks (e.g., Lucknow, where par is ~7.0 RPO).
3. **Asymmetric Risk-Reward Neglect**: Traditional averages fail to price the dynamic cost of losing a wicket relative to the resources remaining in the innings.
4. **Small-Sample Distortion**: Emerging or transient players with 10–20 high-leverage deliveries frequently post extreme point estimates, creating distorted rankings that mislead recruitment analysts.
5. **Absence of Uncertainty Quantification**: Conventional ranking tables provide single-number point estimates without confidence or credible intervals, making it impossible for decision-makers to distinguish between established, high-volume reliability and noisy, short-sample luck.

---

## 2. Identified Research Gaps

A systematic review of sports analytics literature identifies five foundational gaps:

### Research Gap 1: Continuous Asymmetric Leverage vs. Arbitrary Discrete Phase Binning
Prior cricket analytics literature typically partitions T20 innings into static discrete segments: Powerplay (overs 1–6), Middle (overs 7–16), and Death (overs 17–20). While tactically useful, discrete binning fails to capture instantaneous continuous leverage. A team at 140/2 in the 15th over faces vastly different pressure dynamics than a team at 60/6 in the 15th over. Furthermore, batting and bowling leverage behave asymmetrically: a bowler defending a low total experiences high stress from the opening ball, whereas the chasing batting side experiences minimal run-rate stress until required rates accelerate. Existing literature lacks a continuous, asymmetric mathematical formulation of match pressure tailored for both roles.

### Research Gap 2: Out-of-Fold Leakage Safeguards in Cricket Expected Models
While expected-performance models (Runs Above Average) are widely utilized in baseball (WAR) and soccer (VAEP), their application to ball-by-ball cricket often suffers from methodologically flawed cross-validation. In cricket, deliveries within the same match share identical pitch conditions, boundary dimensions, weather, and ball wear. Random delivery-level train-test splits lead to severe data leakage, inflating reported model skill. A leak-free framework requiring match-level `GroupKFold` partitioning is necessary to evaluate true out-of-sample expected performance.

### Research Gap 3: Integration of Continuous Leverage into Delivery-Level Runs Above Average
Traditional Runs Above Average (RAA) methods compute the difference between actual runs and expected runs ($\text{Runs} - \hat{R}$). However, in limited-overs cricket, the value of scoring runs or preventing boundaries is fundamentally magnified under high leverage. A delivery-level framework must mathematically integrate continuous pressure weights while preserving the non-zero-sum dynamics of scoring runs versus resource dismissal costs.

### Research Gap 4: Empirical Bayes Partial Pooling with Honest Prior Estimation
Sports analytics rankings frequently oscillate between un-shrunk sample means (which over-rank small-sample players) and arbitrary penalization formulas (which introduce ad-hoc subjective biases). While Empirical Bayes methods (Efron & Morris, 1975) offer a mathematically optimal compromise by shrinking noisy individual rates toward a population prior, cricket analytics studies rarely estimate role-specific empirical priors and between-player variance ($\tau^2$) using method-of-moments estimators (DerSimonian & Laird, 1986). Furthermore, prior literature has occasionally simplified shrinkage to $R_i Y_i$, failing to properly incorporate non-zero empirical prior means ($\mu_0$).

### Research Gap 5: Uncertainty-Aware Decision Support and Roster Stratification
Existing cricket rating systems publish single point-estimate leaderboards. In professional scouting and squad construction, franchise managers require **uncertainty-aware decision matrices**. A decision matrix must provide:
- Dual-track separation (strictly evaluating batters and bowlers independently).
- Risk-averse ranking alternatives (e.g., conservative lower 95% credible bounds).
- Rigorous eligibility sensitivity benchmarks across varying stringency thresholds.
- Actionable roster tiers (Core Targets, Specialists, Depth, Subthreshold).

---

## 3. Primary Research Objectives

To address these gaps, the **SupeRR Selector** project establishes the following specific research objectives:

1. **Reconstruct Complete Match Context Without Data Leakage**:
   Reconstruct ball-by-ball match states across 193,988 official IPL and Men's T20I standard-innings deliveries (2022–2026), incorporating Empirical Bayes venue-par baselines with Leave-One-Out (LOO) match isolation to eliminate self-scoring bias.
2. **Formulate a Continuous Asymmetric Dual Pressure Engine**:
   Develop continuous sigmoid pressure indices $P_{\text{bat}}, P_{\text{bowl}} \in [0.10, 1.00]$ modeling required run-rate stress, chasing acceleration, and resource depletion without relying on arbitrary step functions.
3. **Train Strictly Out-of-Fold Expected Performance Surfaces**:
   Implement 5-fold match-level `GroupKFold` cross-validation to train situational Ridge regression (for runs) and Logistic classification (for wickets), establishing leak-free baseline comparisons against naive format-by-phase heuristics.
4. **Formulate Non-Zero-Sum Contextual Runs Above Average**:
   Establish delivery-level contextual valuations integrating scoring RAA, run suppression RAA, and dynamic resource-based dismissal costs derived from remaining scoring potentials.
5. **Implement Empirical Bayes Partial Pooling with Credible Intervals**:
   Apply Normal-Normal conjugate hierarchical shrinkage using DerSimonian-Laird random effects estimation to derive individual posterior distributions $(\hat{\theta}_i, \text{SE}_i)$, shrinking noisy rates toward empirical priors ($\mu_0 = +0.0157$ for batters, $\mu_0 = -0.0157$ for bowlers).
6. **Construct an Uncertainty-Aware Player Decision Matrix**:
   Establish an authoritative primary qualification standard (Spec 2: $\ge 60$ cumulative HP balls, $\ge 5$ matches), evaluate sensitivity across 5 specifications, and produce separate, transparent decision tiers for batters and bowlers.
7. **Deploy and Audit an Interactive War Room Decision-Support System**:
   Build an open-source, interactive analytics dashboard and conduct rigorous independent scientific consistency audits to ensure perfect alignment between mathematical code, data artifacts, and user presentation.

---

## 4. Key Scientific Contributions

This research makes six direct contributions to quantitative sports analytics and cricket science:

1. **Methodological Rigor in Cricket Data Cleaning**:
   Demonstrates an end-to-end canonical data auditing pipeline that resolves player identity collisions without homonym corruption, accounts for DLS revised overs, separates legal from illegal deliveries, and isolates 193,988 official standard-innings balls with zero developmental or Super Over contamination.
2. **Continuous Dual Pressure Formulation**:
   Provides an open, reproducible mathematical formulation of continuous match pressure that differentiates first-innings par-setting stress from second-innings target chasing, validated against canonical match scenarios.
3. **Leak-Free Expected Model Baseline Benchmarking**:
   Establishes that situational expected-performance models achieve modest but statistically genuine predictive improvements (+1.74 pp $R^2$ in batting, +1.87 pp $R^2$ in bowling) over strong format-by-phase baselines, transparently documenting the intrinsic stochastic limits of ball-by-ball cricket modeling.
4. **Non-Zero Empirical Bayes Formulation**:
   Corrects prevalent literature simplifications by implementing full Normal-Normal Empirical Bayes partial pooling with role-specific non-zero prior means and between-player variance, proving that the Reliability Index $R_i$ is a precision diagnostic that must never be added as an independent performance bonus.
5. **Multi-Threshold Eligibility Sensitivity Analysis**:
   Provides the first comprehensive sensitivity benchmark evaluating player survival curves, posterior uncertainty decay, and rank stability across five discrete sample-size specifications ranging from conservative (150 HP balls) to inclusive (20 HP balls).
6. **Dual-Track Decision Matrix and War Room Interface**:
   Delivers a fully realized decision-support platform separating player evaluation into Primary Posterior Mean, Conservative Lower 95% Bound, and Rate Efficiency (Metric B), operationalized through 4 strategic roster tiers and verified by 114 automated unit and consistency tests.
