# Comprehensive Mathematical Formulation of the SupeRR Selector Framework

## 1. Notation and Match-State Definitions

Let $\mathcal{D} = \{d_1, d_2, \dots, d_N\}$ denote the set of all $N = 193,988$ verified official limited-overs deliveries occurring across $M = 883$ matches during 2022–2026. Each delivery $d_t$ is indexed by match $m \in \{1, \dots, M\}$, innings $k \in \{1, 2\}$, over $o \in \{0, \dots, 19\}$, and ball within over $b \in \{1, \dots, 6+\}$.

At the instant immediately preceding delivery $d_t$, the reconstructed match state vector is defined as:
$$\mathbf{S}_t = \left( k_t, \; S_t, \; W_t, \; B_t, \; \text{RRR}_t, \; \Phi_t, \; \hat{\lambda}_{\text{venue}, m} \right)$$
where:
- $k_t \in \{1, 2\}$ denotes the innings index.
- $S_t \in \mathbb{N}_0$ is the cumulative innings score prior to delivery $d_t$.
- $W_t \in \{0, \dots, 9\}$ is the cumulative wickets lost by the batting team prior to delivery $d_t$; wickets in hand is $w_t = 10 - W_t \in \{1, \dots, 10\}$.
- $B_t \in \{1, \dots, 120\}$ is the count of legal deliveries remaining in the scheduled innings.
- $\text{RRR}_t$ is the required run rate per over (for second innings chases, $k_t = 2$); for first innings ($k_t = 1$), $\text{RRR}_t = \text{NaN}$.
- $\Phi_t \in \{\text{Powerplay}, \text{Middle}, \text{Death}\}$ is the canonical match phase partition:
  $$\Phi_t = \begin{cases} \text{Powerplay} & \text{if } o_t \in [0, 5] \\ \text{Middle} & \text{if } o_t \in [6, 15] \\ \text{Death} & \text{if } o_t \in [16, 19] \end{cases}$$
- $\hat{\lambda}_{\text{venue}, m}$ is the Empirical Bayes venue-par scoring rate (runs per over).

---

## 2. Venue-Par Estimation and Leave-One-Out Safeguards

To remove venue-scoring bias without introducing self-scoring leakage, the expected scoring rate for venue $v$ in match $m$ is estimated using a hierarchical Empirical Bayes shrinkage estimator with **Leave-One-Out (LOO) match-level isolation**:

$$\bar{Y}_{v, -m} = \frac{\sum_{j \in \mathcal{M}_v \setminus \{m\}} \text{Runs}_j}{\sum_{j \in \mathcal{M}_v \setminus \{m\}} (\text{Balls}_j / 6)}$$
where $\mathcal{M}_v$ is the set of all matches played at venue $v$. The LOO venue rate is shrunk toward the global competition format prior mean $\mu_{\text{format}}$:

$$\hat{\lambda}_{\text{venue}, m} = \omega_{v, -m} \bar{Y}_{v, -m} + (1 - \omega_{v, -m}) \mu_{\text{format}}$$
where the shrinkage weight $\omega_{v, -m} \in [0, 1]$ is:
$$\omega_{v, -m} = \frac{N_{v, -m}}{N_{v, -m} + K_{\text{venue}}}$$
with format priors $\mu_{\text{IPL}} = 8.35$ RPO, $\mu_{\text{T20I}} = 7.72$ RPO, and shrinkage constant $K_{\text{venue}} = 1,200$ deliveries. By construction:
$$\frac{\partial \hat{\lambda}_{\text{venue}, m}}{\partial (\text{Runs}_{m, t})} = 0$$
guaranteeing zero self-scoring contamination.

---

## 3. Dual Continuous Asymmetric Pressure Engine

Unlike discrete step functions, SupeRR Selector models continuous psychological and situational leverage via continuous sigmoid mappings bounded in $[0.10, 1.00]$.

### 3.1 First-Innings Required Rate Stress ($P_{\text{rate}}$)
In the first innings ($k_t = 1$), teams set a target relative to venue par. The benchmark required rate $\text{BRR}_t$ is the rate necessary to achieve venue par plus a standard-deviation buffer ($\hat{\lambda}_{\text{venue}} + \sigma_{\text{venue}}$):
$$\text{BRR}_t = \max\left(6.0, \; \frac{(\hat{\lambda}_{\text{venue}} / 6) \cdot 120 - S_t}{B_t / 6}\right)$$
Rate stress is scaled via a logistic sigmoid centered at venue par:
$$P_{\text{rate}, t} = \frac{1}{1 + \exp\left( - \gamma_{\text{rate}} \cdot (\text{BRR}_t - \hat{\lambda}_{\text{venue}}) \right)}$$
where scaling parameter $\gamma_{\text{rate}} = 0.35$.

### 3.2 Second-Innings Chase Pressure ($P_{\text{chase}}$)
In the second innings ($k_t = 2$), the target $T$ is fixed. With required runs $R_{\text{req}, t} = T - S_t$, the instantaneous required run rate is:
$$\text{RRR}_t = \frac{R_{\text{req}, t}}{B_t / 6}$$
Chase pressure combines rate stress with ball-decay acceleration:
$$P_{\text{chase}, t} = \frac{1}{1 + \exp\left( - \gamma_{\text{chase}} \cdot (\text{RRR}_t - \hat{\lambda}_{\text{venue}}) \right)} \cdot \left( 1 + \alpha_{\text{decay}} \cdot \frac{120 - B_t}{120} \right)$$
truncated smoothly to $[0.10, 1.00]$, with $\gamma_{\text{chase}} = 0.40$ and $\alpha_{\text{decay}} = 0.25$.

### 3.3 Resource Depletion Multiplier ($P_{\text{res}}$)
The exhaustion of batting resources magnifies pressure:
$$P_{\text{res}, t} = 1 - \left( \frac{w_t}{10} \right)^{\alpha_{\text{wkt}}} \cdot \left( \frac{B_t}{120} \right)^{\alpha_{\text{balls}}}$$
with $\alpha_{\text{wkt}} = 0.60$ and $\alpha_{\text{balls}} = 0.40$.

### 3.4 Batting vs. Bowling Pressure Indices
Batting and bowling pressures are synthesized asymmetrically:
$$P_{\text{bat}, t} = 0.10 + 0.90 \cdot \left[ \beta_1 P_{\text{rate/chase}, t} + (1 - \beta_1) P_{\text{res}, t} \right]$$
$$P_{\text{bowl}, t} = 0.10 + 0.90 \cdot \left[ \beta_2 (1 - P_{\text{rate/chase}, t}) + (1 - \beta_2) P_{\text{res}, t} \right]$$
where $\beta_1 = 0.65$ and $\beta_2 = 0.55$. High pressure is formally defined by the indicator:
$$\mathbb{I}_{\text{HP}, t} = \mathbb{I}(P_t \ge 0.65)$$

---

## 4. Expected Performance Surfaces and Out-of-Fold Estimation

Expected runs and expected wicket probabilities are generated using models trained with **5-fold match-level `GroupKFold` cross-validation**, where match IDs serve as group boundaries:
$$\mathcal{M} = \mathcal{M}^{(1)} \cup \mathcal{M}^{(2)} \cup \dots \cup \mathcal{M}^{(5)}, \quad \mathcal{M}^{(j)} \cap \mathcal{M}^{(k)} = \emptyset \quad \forall j \neq k$$

For delivery $d_t \in \mathcal{M}^{(k)}$, predictions are generated exclusively by models trained on $\mathcal{M} \setminus \mathcal{M}^{(k)}$.

### 4.1 Expected Runs Models (Ridge Regression)
Expected runs $\hat{R}_t$ are modeled via regularized Ridge regression:
$$\hat{R}_{\text{bat}, t} = \mathbf{X}_t \hat{\boldsymbol{\beta}}_{\text{bat}}^{(-k)}, \quad \hat{R}_{\text{bowl}, t} = \mathbf{X}_t \hat{\boldsymbol{\beta}}_{\text{bowl}}^{(-k)}$$
where feature vector $\mathbf{X}_t$ incorporates:
$$\mathbf{X}_t = \left[ 1, \; B_t, \; w_t, \; \hat{\lambda}_{\text{venue}}, \; \text{CRR}_t, \; P_t, \; \mathbb{I}_{\text{IPL}}, \; \mathbb{I}_{\text{Powerplay}}, \; \mathbb{I}_{\text{Death}}, \; \text{Runs}_{18b}, \; \text{Wkts}_{18b} \right]$$

### 4.2 Expected Wicket Probability (Logistic Regression)
The conditional probability of a dismissal $\hat{p}_t = \mathbb{P}(\text{Dismissal}_t = 1 \mid \mathbf{X}_t)$ is modeled via logistic regression:
$$\hat{p}_{\text{bat}, t} = \sigma\left(\mathbf{X}_t \hat{\boldsymbol{\gamma}}_{\text{bat}}^{(-k)}\right), \quad \hat{p}_{\text{bowl}, t} = \sigma\left(\mathbf{X}_t \hat{\boldsymbol{\gamma}}_{\text{bowl}}^{(-k)}\right)$$
where $\sigma(z) = \frac{1}{1 + \exp(-z)}$.

---

## 5. Dynamic Wicket Valuation and Contextual Runs Above Average (RAA)

### 5.1 Dynamic Resource-Based Dismissal Cost
The marginal value of a wicket is derived from the expected remaining runs surface $\mathcal{R}(B_t, w_t)$, estimated as the expected total additional runs scored in the innings given $B_t$ balls remaining and $w_t$ wickets in hand.

When a dismissal occurs, wickets in hand drops from $w_t$ to $w_t - 1$, and balls remaining drops to $B_t - 1$. The dynamic resource dismissal cost is:
$$\Delta W_t = \mathcal{R}(B_t, w_t) - \mathcal{R}(B_t - 1, w_t - 1)$$
bounded strictly in $[1.50, 8.50]$ runs. In the early overs with wickets in hand, $\Delta W_t \approx 6.5 - 7.5$ runs; in the final over with few balls remaining, $\Delta W_t \approx 1.5 - 2.5$ runs.

### 5.2 Delivery-Level Contextual RAA
For a delivery $d_t$, let $Y_{\text{runs}, t}$ be the actual runs scored off the bat, and $I_{\text{dismissed}, t} \in \{0, 1\}$ be the indicator that the striker was dismissed.

**Batting Contextual Value**:
$$\text{RAA}_{\text{bat}, t} = \underbrace{(Y_{\text{runs}, t} - \hat{R}_{\text{bat}, t})}_{\text{Scoring RAA}} - \underbrace{\left( I_{\text{dismissed}, t} - \hat{p}_{\text{bat}, t} \right) \cdot \Delta W_t}_{\text{Dismissal Cost RAA}}$$

**Bowling Contextual Value**:
Let $Y_{\text{conceded}, t}$ be the total runs conceded off the bowler's delivery, and $I_{\text{wkt}, t} \in \{0, 1\}$ be the indicator of a bowler-credited wicket (bowled, caught, lbw, stumped, hit wicket; excluding run outs):
$$\text{RAA}_{\text{bowl}, t} = \underbrace{(\hat{R}_{\text{bowl}, t} - Y_{\text{conceded}, t})}_{\text{Run Suppression RAA}} + \underbrace{\left( I_{\text{wkt}, t} - \hat{p}_{\text{bowl}, t} \right) \cdot \Delta W_t}_{\text{Wicket Generation RAA}}$$

Notice that bowling RAA is signed positively: positive values reflect above-average run suppression and wicket generation.

### 5.3 Continuous Pressure Weighting
Every delivery's contextual value is weighted continuously by instantaneous match pressure:
$$\text{pwRAA}_t = P_t \times \text{RAA}_t$$

---

## 6. Player-Level Aggregation and Candidate Metrics

For player $i$, let $\mathcal{D}_i = \{t \in \mathcal{D} \mid \text{Player}_t = i\}$ be the set of deliveries faced or bowled, with total deliveries $N_i = |\mathcal{D}_i|$.

The subset of high-pressure deliveries is:
$$\mathcal{D}_{i, \text{HP}} = \{t \in \mathcal{D}_i \mid P_t \ge 0.65\}, \quad n_i = |\mathcal{D}_{i, \text{HP}}|$$

### 6.1 Metric A: Pressure-Weighted Contribution Per Ball
Metric A evaluates total pressure-weighted RAA averaged over high-pressure deliveries:
$$Y_i = \text{Metric A}_i = \frac{1}{n_i} \sum_{t \in \mathcal{D}_{i, \text{HP}}} \text{pwRAA}_{i, t}$$
$Y_i$ is expressed in **runs above average per ball under high pressure**.

### 6.2 Metric B: Rate Efficiency Per Unit Pressure
Metric B normalizes pressure-weighted RAA by the cumulative pressure units experienced:
$$\text{Metric B}_i = \frac{\sum_{t \in \mathcal{D}_{i, \text{HP}}} \text{pwRAA}_{i, t}}{\sum_{t \in \mathcal{D}_{i, \text{HP}}} P_{i, t}}$$
$\text{Metric B}_i$ isolates execution efficiency per unit of pressure faced, completely independent of sample volume.

### 6.3 Metric C: Unweighted Situational RAA Per Ball
$$\text{Metric C}_i = \frac{1}{n_i} \sum_{t \in \mathcal{D}_{i, \text{HP}}} \text{RAA}_{i, t}$$

### 6.4 Non-Redundancy and Relationship Between Metric A and Metric B
Let $\bar{P}_i = \frac{1}{n_i} \sum_{t \in \mathcal{D}_{i, \text{HP}}} P_{i, t}$ be the mean pressure exposure for player $i$. Then:
$$\text{Metric A}_i = \text{Metric B}_i \times \bar{P}_i$$
**Mathematical Consequence**: Metric A and Metric B are mathematically related via mean pressure exposure $\bar{P}_i \in [0.65, 1.00]$. They represent complementary perspectives: Metric A captures net volume-adjusted impact per delivery, while Metric B captures pure rate efficiency. **They must never be combined multiplicatively or additively as independent performance bonuses**, as doing so artificially squares the pressure weight ($\sim P^2$).

---

## 7. Empirical Bayes Hierarchical Reliability Model

To prevent short-sample noise from corrupting player rankings, individual observed rates $Y_i$ are pooled via a two-level Normal-Normal hierarchical conjugate model:

$$Y_i \mid \theta_i, \sigma_i^2 \sim \mathcal{N}\left( \theta_i, \; \frac{s_i^2}{n_i} \right)$$
$$\theta_i \sim \mathcal{N}(\mu_0, \; \tau^2)$$
where:
- $\theta_i$ is the true latent talent parameter of player $i$.
- $s_i^2 = \frac{1}{n_i - 1} \sum_{t \in \mathcal{D}_{i, \text{HP}}} (\text{pwRAA}_{i, t} - Y_i)^2$ is the sample variance of high-pressure deliveries for player $i$.
- $\mu_0$ is the empirical population prior mean.
- $\tau^2$ is the between-player variance.

### 7.1 Empirical Prior Hyperparameters
Prior parameters are estimated via the DerSimonian-Laird (1986) random-effects method of moments across qualified players:
- **Batting Prior**: $\mu_{0, \text{bat}} = \mathbf{+0.0157}$ RAA/ball, $\tau_{\text{bat}}^2 = \mathbf{0.0028}$ ($\tau_{\text{bat}} = 0.0529$).
- **Bowling Prior**: $\mu_{0, \text{bowl}} = \mathbf{-0.0157}$ RAA/ball, $\tau_{\text{bowl}}^2 = \mathbf{0.0028}$ ($\tau_{\text{bowl}} = 0.0529$).

### 7.2 The Reliability Index ($R_i$) and Shrinkage Factor ($B_i$)
The individual sampling variance of the sample mean is:
$$v_i = \frac{s_i^2}{n_i}$$
The **Reliability Index** $R_i \in [0, 1]$ represents the signal-to-noise ratio (the proportion of total variance attributable to true talent):
$$R_i = \frac{\tau^2}{\tau^2 + v_i} = \frac{\tau^2}{\tau^2 + \frac{s_i^2}{n_i}}$$
The **Shrinkage Factor** is the complementary weight:
$$B_i = 1 - R_i = \frac{v_i}{\tau^2 + v_i} = \frac{\frac{s_i^2}{n_i}}{\tau^2 + \frac{s_i^2}{n_i}}$$

**CRITICAL PRINCIPLE**: The Reliability Index $R_i$ is a **statistical precision diagnostic**, NOT the probability that a player will succeed in future matches.

### 7.3 Empirical Bayes Posterior Mean ($\hat{\theta}_i$)
The conditional posterior expectation of $\theta_i$ is:
$$\hat{\theta}_i = \mathbb{E}[\theta_i \mid Y_i] = R_i Y_i + (1 - R_i) \mu_0 = \mu_0 + R_i (Y_i - \mu_0)$$

**Note on Formula Rigor**: Many informal sports analytics articles erroneously write $\hat{\theta}_i = R_i Y_i$. That formulation assumes $\mu_0 = 0$. When $\mu_0 \neq 0$ (such as our empirical priors $\mu_0 = \pm 0.0157$), omitting $(1 - R_i)\mu_0$ introduces systematic negative bias for batters and positive bias for bowlers.

### 7.4 Posterior Standard Error and Credible Intervals
The posterior variance under the conjugate Gaussian model is:
$$\text{Var}(\theta_i \mid Y_i) = \frac{1}{\frac{1}{\tau^2} + \frac{1}{v_i}} = \frac{1}{\frac{1}{\tau^2} + \frac{n_i}{s_i^2}} = \tau^2 (1 - R_i)$$
The **Posterior Standard Error** is:
$$\text{SE}_i = \tau \sqrt{1 - R_i} = \sqrt{\frac{\tau^2 \frac{s_i^2}{n_i}}{\tau^2 + \frac{s_i^2}{n_i}}}$$
As sample size expands ($n_i \to \infty$), $v_i \to 0 \implies R_i \to 1 \implies \text{SE}_i \to 0$ following the theoretical $1/\sqrt{n_i}$ decay rate.

The **95% Conditional Posterior Credible Interval** is:
$$\text{CI}_{95\%, i} = \left[ \hat{\theta}_i - z_{0.975} \cdot \text{SE}_i, \; \hat{\theta}_i + z_{0.975} \cdot \text{SE}_i \right]$$
where $z_{0.975} \approx 1.95996$.

The **Conservative Lower Bound** is:
$$L_i = \hat{\theta}_i - 1.95996 \cdot \text{SE}_i$$
$L_i$ provides a risk-averse selection criterion: there is a $97.5\%$ posterior probability that player $i$'s true talent exceeds $L_i$.

---

## 8. Multi-Criteria Decision Matrix and Tier Stratification

### 8.1 Primary Qualification Standard (Spec 2)
A player qualifies for primary ranking if and only if they satisfy:
$$\text{Qualified}_i \iff \left( n_i \ge 60 \right) \land \left( M_i \ge 5 \right)$$
where $M_i$ is distinct career official matches played. Disqualified players receive:
$$\text{Rank}_{\text{primary}, i} = \text{NaN}, \quad \text{Rank}_{\text{conservative}, i} = \text{NaN}$$

### 8.2 Roster Decision Tiers
Qualified players are segmented into strategic tiers based on performance and reliability:

1. **Tier 1: Core Selection Target (Elite Reliable)**:
   $$\text{Qualified}_i \land (\text{Rank}_{\text{primary}, i} \le \text{Top 10\%}) \land (R_i \ge 0.50)$$
2. **Tier 2: High-Impact Specialist**:
   $$\text{Qualified}_i \land (\text{Rank}_{\text{primary}, i} \le \text{Top 30\%}) \land (\hat{\theta}_i > +0.02) \land (R_i < 0.50)$$
3. **Tier 3: Solid Contributor (Squad Depth)**:
   $$\text{Qualified}_i \land (\hat{\theta}_i > 0.00)$$
4. **Tier 4: Replacement Level**:
   $$\text{Qualified}_i \land (\hat{\theta}_i \le 0.00)$$
5. **Subthreshold (Developing / Low Sample)**:
   $$\neg \text{Qualified}_i \quad (n_i < 60 \lor M_i < 5)$$
