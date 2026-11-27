# Bayesian Hierarchical Reliability Framework Methodology

**Module:** `src/superr_selector/bayesian_reliability.py`  
**Dataset Scope:** 193,988 official standard-innings deliveries across 837 matches (2022–2026)  
**Outputs Generated:**
- `outputs/reliability/batter_posterior_summary.csv` (824 players)
- `outputs/reliability/bowler_posterior_summary.csv` (596 players)
- `outputs/reliability/eligibility_coverage.csv`
- `outputs/reliability/pressure_weight_sensitivity.csv`
- `outputs/reliability/model_validation.csv`

---

## 1. The Small-Sample Dilemma in Cricket Analytics

In limited-overs cricket, relying purely on raw averages produces extreme distortions:
- A tail-end batter who hits one 6 on their only delivery averages $+4.5$ contextual runs per ball.
- An established top-order player facing 800 high-pressure deliveries averages $+0.15$ contextual runs per ball.

Ranking by raw observed average ($\bar{y}_i$) erroneously crowns the 1-ball wonder over the proven veteran. Conversely, requiring an arbitrary hard cutoff (e.g., must face 200 balls) discards dozens of promising middle-order finishers.

The **Empirical Bayes Hierarchical Framework** resolves this dilemma through **partial pooling (shrinkage)**:
- Players with large sample sizes retain their observed performance ($B_i \to 0$).
- Players with small sample sizes are shrunk heavily toward the tournament population prior ($B_i \to 1$).
- No arbitrary constant (e.g., $k=20$) is hardcoded; hyperparameters are estimated directly from data.

---

## 2. Mathematical Formulation: Normal-Normal Hierarchical Model

For player $i \in \{1, \dots, K\}$ with sample size $n_i$:
$$\bar{y}_i \mid \theta_i, \sigma_i^2 \sim \mathcal{N}\left(\theta_i, \, \sigma_i^2\right)$$
$$\theta_i \sim \mathcal{N}\left(\mu_0, \, \tau^2\right)$$

Where:
- $\bar{y}_i$: Player $i$'s observed sample mean contextual contribution per ball.
- $\theta_i$: Player $i$'s true latent talent per ball.
- $\sigma_i^2$: Sampling variance of the mean $\bar{y}_i$.
- $\mu_0$: Population prior mean talent across all professional players in the league.
- $\tau^2$: Between-player variance (the true spread of player talent in the population).

---

## 3. Empirical Bayes Hyperparameter Estimation

Hyperparameters $(\mu_0, \tau^2, \sigma_0^2)$ are estimated empirically from players with sufficient sample size ($n_i \ge 20$):

### A. Pooled Within-Player Variance ($\sigma_0^2$) & Variance Smoothing
For players with small samples ($n_i < 10$), observed sample variance $s_i^2$ is noisy. We apply Empirical Bayes variance smoothing toward the population pooled variance $\sigma_0^2$:
$$\sigma_0^2 = \frac{\sum_{i: n_i \ge 20} (n_i - 1) s_i^2}{\sum_{i: n_i \ge 20} (n_i - 1)}$$
$$\tilde{s}_i^2 = \frac{n_i - 1}{n_i + 3} s_i^2 + \frac{4}{n_i + 3} \sigma_0^2$$
$$\sigma_i^2 = \frac{\tilde{s}_i^2}{n_i}$$
For a player with $n_i = 1$, $\tilde{s}_i^2 = \sigma_0^2$, yielding sampling variance $\sigma_i^2 = \sigma_0^2 / 1.0$.

### B. Between-Player Variance ($\tau^2$) via DerSimonian-Laird Estimator
Let $w_i = 1 / \sigma_i^2$ and fixed-effects mean $\bar{y}_{\text{FE}} = \sum w_i \bar{y}_i / \sum w_i$:
$$Q = \sum_{i=1}^K w_i \left(\bar{y}_i - \bar{y}_{\text{FE}}\right)^2$$
$$\tau^2 = \max\left(0.0005, \, \frac{Q - (K - 1)}{\sum w_i - \frac{\sum w_i^2}{\sum w_i}}\right)$$

### C. Estimated League Hyperparameters (2022–2026 Data)
| Metric | Batting Contextual Value | Bowling Contextual Value |
| :--- | :---: | :---: |
| **Population Prior Mean ($\mu_0$)** | **-0.0027** runs/ball | **-0.0158** runs/ball |
| **Between-Player Variance ($\tau^2$)** | **0.0026** | **0.0028** |
| **Pooled Within-Player Variance ($\sigma_0^2$)**| **1.9500** | **1.8539** |
| **Qualified Players Evaluated** | 594 players | 521 players |

---

## 4. Posterior Inference & Reliability Metrics

For every player $i$:
1. **Shrinkage Factor ($B_i \in [0, 1]$):**
   $$B_i = \frac{\sigma_i^2}{\sigma_i^2 + \tau^2}$$
2. **Reliability Index ($R_i \in [0, 1]$):**
   $$R_i = 1 - B_i = \frac{\tau^2}{\sigma_i^2 + \tau^2}$$
   - $R_i$ represents the proportion of observed performance attributable to genuine skill vs. noise.
3. **Posterior Mean ($\hat{\theta}_i$):**
   $$\hat{\theta}_i = (1 - B_i) \bar{y}_i + B_i \mu_0 = R_i \bar{y}_i + (1 - R_i) \mu_0$$
4. **Posterior Standard Error ($\text{SE}_{\text{post}, i}$):**
   $$\text{SE}_{\text{post}, i} = \sqrt{\frac{\sigma_i^2 \tau^2}{\sigma_i^2 + \tau^2}} = \sqrt{(1 - B_i) \sigma_i^2}$$
5. **95% Posterior Credible Intervals:**
   $$\text{CI}_{95\%, i} = \left[\hat{\theta}_i - 1.96 \cdot \text{SE}_{\text{post}, i}, \; \hat{\theta}_i + 1.96 \cdot \text{SE}_{\text{post}, i}\right]$$
6. **Effective Sample Size ($n_{\text{eff}, i}$):**
   $$n_{\text{eff}, i} = n_i \cdot R_i$$

---

## 5. Sensitivity Across Pressure Weighting Schemes

From `outputs/reliability/pressure_weight_sensitivity.csv`:

| Role | Weighting Scheme | Prior Mean ($\mu_0$) | Between $\tau^2$ | Within $\sigma_0^2$ | Mean Reliability $R$ | Pearson $r$ with Continuous | Spearman $\rho$ with Continuous |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Batting** | **1_Unweighted_RAA** | -0.0249 | 0.0113 | 7.1181 | 0.1800 | **0.9762** | **0.9596** |
| **Batting** | **2_Continuous_Pressure** | -0.0027 | 0.0026 | 1.9500 | 0.1545 | **1.0000** | **1.0000** |
| **Batting** | **3_High_Pressure_Only ($\tau \ge 0.65$)** | +0.0082 | 0.0005 | 1.4366 | 0.1174 | **0.5224** | **0.5785** |
| **Bowling** | **1_Unweighted_RAA** | -0.0328 | 0.0094 | 7.1013 | 0.2255 | **0.9689** | **0.9506** |
| **Bowling** | **2_Continuous_Pressure** | -0.0158 | 0.0028 | 1.8539 | 0.2191 | **1.0000** | **1.0000** |
| **Bowling** | **3_High_Pressure_Only ($\tau \ge 0.65$)** | -0.0040 | 0.0005 | 0.9801 | 0.1529 | **0.5548** | **0.4886** |

### Key Scientific Findings:
1. **Continuous Pressure Weighting vs. Unweighted RAA:** Very strong correlation ($r \approx 0.97$), indicating that top performers generally maintain quality, but continuous weighting amplifies those who deliver specifically in high-stress leverage moments.
2. **Hard Truncation Discontinuity:** Truncating strictly to $\tau \ge 0.65$ drops 79% of all deliveries, reducing sample sizes and lowering rank correlation to $\rho \approx 0.58$. Continuous weighting ($w = P$) is mathematically superior because it preserves the full sample while smoothly weighting by situation difficulty.

---

## 6. Player Eligibility Analysis

From `outputs/reliability/eligibility_coverage.csv`:

| Role | Minimum Criteria | Surviving Players | % of All Players | Analytical Viability |
| :--- | :--- | :---: | :---: | :--- |
| **Batting** | $\ge 30$ Total Balls, $\ge 5$ Matches | **448** | 54.4% | Broad talent pool; ideal for tournament-wide benchmarking. |
| **Batting** | $\ge 60$ Total Balls, $\ge 5$ Matches | **383** | 46.5% | Core rotation players. |
| **Batting** | $\ge 30$ High-Pressure Balls ($\tau \ge 0.65$), $\ge 5$ Matches | **309** | 37.5% | Recommended high-pressure specialist pool. |
| **Batting** | $\ge 60$ High-Pressure Balls ($\tau \ge 0.65$), $\ge 5$ Matches | **202** | 24.5% | Elite regular pressure-tested batters. |
| **Bowling** | $\ge 30$ Total Balls, $\ge 5$ Matches | **473** | 79.4% | Broad bowling unit coverage. |
| **Bowling** | $\ge 60$ Total Balls, $\ge 5$ Matches | **444** | 74.5% | Regular attack bowlers. |
| **Bowling** | $\ge 30$ High-Pressure Balls ($\tau \ge 0.65$), $\ge 5$ Matches | **333** | 55.9% | Recommended high-pressure bowling specialist pool. |
| **Bowling** | $\ge 60$ High-Pressure Balls ($\tau \ge 0.65$), $\ge 5$ Matches | **211** | 35.4% | Elite death and powerplay specialist bowlers. |

---

## 7. Zero Final Rankings Declaration

In strict compliance with project governance:
- **No final player rankings have been compiled or published in Phase 4.**
- Posterior distributions provide unbiased, shrunk contextual rates ($\hat{\theta}_i$) and uncertainty metrics ($\text{SE}_{\text{post}, i}, R_i$).
- Final multi-criteria evaluation, composite index synthesis, and Top 10 rankings are reserved exclusively for Phase 5.
