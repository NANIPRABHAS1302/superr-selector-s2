# SupeRR Selector Season 2 — Dual-Model Pressure Index Engine Methodology

**Document Version:** 1.0.0  
**Phase:** Phase 3 — Pressure Index Engine & Venue-Par Architecture  
**Module:** `src/superr_selector/pressure_engine.py`  
**Test Suite:** `tests/test_pressure_engine.py`  
**Primary Datasets:** 
- `data/processed/batting_pressure_features.csv` (193,988 rows, 13 columns)
- `data/processed/bowling_pressure_features.csv` (193,988 rows, 13 columns)
**Validation Tables:**
- `outputs/pressure/pressure_distribution.csv`
- `outputs/pressure/pressure_validation.csv`
**Figures:**
- `outputs/figures/pressure_distributions.png`
- `outputs/figures/pressure_by_phase.png`
- `outputs/figures/pressure_vs_rrr.png`
**Generated Date:** 2026-11-18  

---

## 1. Executive Summary & Core Philosophy

The primary objective of Phase 3 is to construct a **research-grade, non-performance-based Pressure Index Engine** that accurately measures situational difficulty on every delivery.

### Foundational Principles
1. **Pressure Describes the Situation, Not the Player:**
   A delivery is high pressure because of the state of the game (e.g. needing 14 runs off the final over with 4 wickets in hand), irrespective of whether the batter hits a six or the bowler bowls a dot. Performance metrics belong strictly in Phase 4.
2. **Strict Asymmetry Between Roles:**
   Batting pressure ($P_{\text{bat}}$) and Bowling pressure ($P_{\text{bowl}}$) are fundamentally different physical experiences. Needing 12 runs off 18 balls with 8 wickets in hand is a relaxed, controlled chase for the batter ($P_{\text{bat}} \approx 0.38$), but a near-impossible, desperate defense for the bowler ($P_{\text{bowl}} \approx 0.72$). Copying the same formula for both roles is analytically invalid.
3. **No Arbitrary Multipliers or Team Bonuses:**
   All components are bounded functions derived from physical cricket constraints (resource depletion, balls remaining, run rates, and contestability). No player reputations or arbitrary team tiers distort the calculations.
4. **Game Theory & Contestability:**
   Pressure peaks during *tight, competitive, knife-edge contests*. When a match enters blowout territory (e.g. 70 runs needed off 12 balls), the match is effectively decided; batting pressure does not rise to infinity, and bowling pressure drops to near-zero.

---

## 2. Batting Pressure Model ($P_{\text{bat}} \in [0, 1]$)

The batting pressure model reflects the difficulty faced by the striker and non-striker in achieving the required scoring rate while preserving their finite wicket resources.

### A. Innings 2 Formulation (Chasing a Target)

In Innings 2, batting pressure is synthesized from four physical dimensions:

$$P_{\text{bat, inn2}} = \min\Big(1.0, \, 0.40 \cdot S_{\text{rrr}} + 0.30 \cdot S_{\text{wkt}} + 0.20 \cdot S_{\text{stage}} + L_{\text{bat}}\Big)$$

#### 1. Required Run Rate Stress ($S_{\text{rrr}}$)
Evaluates the steepness of the chase relative to the venue's empirical expected scoring pace:
$$r = \frac{\text{RRR}}{\text{venue\_par\_rpo}}$$
$$S_{\text{rrr, raw}} = \sigma\Big(2.40 \cdot (r - 1.15)\Big) = \frac{1}{1 + e^{-2.40 \cdot (r - 1.15)}}$$
- **Contestability / Hopeless Decay:** When the required rate exceeds 24.0 RPO with $\le 30$ balls remaining, the match transitions from a high-pressure contest into an insurmountable blowout:
  $$D = \begin{cases} \max\big(0.55, \, 1.0 - 0.03 \cdot (\text{RRR} - 24.0)\big) & \text{if } \text{balls\_rem} \le 30 \text{ and } \text{RRR} > 24.0 \\ 1.0 & \text{otherwise} \end{cases}$$
  $$S_{\text{rrr}} = S_{\text{rrr, raw}} \cdot D$$

#### 2. Wicket Depletion Stress ($S_{\text{wkt}}$)
Measures the vulnerability of the batting lineup based on cumulative dismissals and recent fall of wickets:
$$\text{progress} = \frac{\text{legal\_balls\_bowled\_before}}{\text{actual\_legal\_ball\_limit}}$$
$$E[W_{\text{lost}}] = 6.0 \cdot \text{progress}$$
$$\Delta_W = \text{wickets\_before} - E[W_{\text{lost}}]$$
$$S_{\text{wkt}} = \sigma\Big(0.80 \cdot \Delta_W + 0.60 \cdot \text{recent\_wkts\_18b}\Big)$$
- Spikes when wickets are lost in rapid succession (`recent_wkts_18b >= 2`) or when the batting team is 7+ wickets down.

#### 3. Match Stage Escalation ($S_{\text{stage}}$)
Reflects diminishing recovery time as the innings progresses:
$$S_{\text{stage}} = 0.15 + 0.85 \cdot (\text{progress})^{1.30}$$
- Smoothly scales from 0.15 on ball 1 to 1.00 at ball 120.

#### 4. Closeness / Match Leverage Bonus ($L_{\text{bat}}$)
Rewards deliveries in contested finishes where outcome probability is actively hanging in the balance:
$$L_{\text{bat}} = \begin{cases} 0.12 & \text{if } \text{balls\_rem} \le 36 \text{ and } 7.5 \le \text{RRR} \le 16.5 \text{ and } W_{\text{hand}} \ge 3 \\ 0.0 & \text{otherwise} \end{cases}$$

---

### B. Innings 1 Formulation (Setting a Target)

In Innings 1, batters have no target, but must set a competitive total against the venue par benchmark:

$$P_{\text{bat, inn1}} = \min\Big(1.0, \, 0.35 \cdot S_{\text{deficit}} + 0.40 \cdot S_{\text{wkt, inn1}} + 0.25 \cdot S_{\text{stage}}\Big)$$

1. **Par Deficit Stress ($S_{\text{deficit}}$):** Compares current run rate to venue par RPO:
   $$S_{\text{deficit}} = \sigma\Big(0.45 \cdot (\text{venue\_par\_rpo} - \text{CRR})\Big)$$
   - Scoring above par (e.g. 10.5 RPO vs 8.2 par) produces low deficit stress ($S_{\text{deficit}} \approx 0.26$).
   - Scoring below par (e.g. 5.5 RPO vs 8.5 par) produces high deficit stress ($S_{\text{deficit}} \approx 0.79$).
2. **Wicket Depletion Stress ($S_{\text{wkt, inn1}}$):** Early loss of top-order wickets severely constrains middle-order aggression:
   $$S_{\text{wkt, inn1}} = \sigma\Big(0.90 \cdot \Delta_W + 0.65 \cdot \text{recent\_wkts\_18b}\Big)$$

---

## 3. Bowling Pressure Model ($P_{\text{bowl}} \in [0, 1]$)

The bowling pressure model reflects the defensive difficulty experienced by the bowler and fielding captain.

### A. Innings 2 Formulation (Defending a Target)

$$P_{\text{bowl, inn2}} = \min\Big(1.0, \, 0.40 \cdot S_{\text{buffer}} + 0.30 \cdot S_{\text{opp\_wkts}} + 0.15 \cdot S_{\text{momentum}} + 0.15 \cdot S_{\text{stage}} + L_{\text{bowl}}\Big)$$

#### 1. Defensive Run Buffer Stress ($S_{\text{buffer}}$)
The bowler's margin for error is governed by allowable runs per ball remaining:
$$\text{buffer\_rpb} = \frac{\text{required\_runs\_before}}{\max(1, \text{legal\_balls\_remaining\_before})}$$
$$S_{\text{buffer}} = \sigma\Big(2.20 \cdot (1.55 - \text{buffer\_rpb})\Big)$$
- When the batting team needs $\le 1.0$ run per ball ($\le 6.0$ RPO), the bowler has virtually zero margin for error ($S_{\text{buffer}} \ge 0.77$).
- When the batting team needs $\ge 2.5$ runs per ball ($\ge 15.0$ RPO), the bowler has a massive cushion ($S_{\text{buffer}} \le 0.11$).

#### 2. Opposition Wickets in Hand Stress ($S_{\text{opp\_wkts}}$)
A bowler defending a total against top-order batters with full batting depth faces far greater difficulty than bowling to tailenders:
$$S_{\text{opp\_wkts}} = \left(\frac{W_{\text{hand}}}{10.0}\right)^{0.85}$$
- Opposition with 9 wickets in hand: $S_{\text{opp\_wkts}} = 0.91$.
- Opposition with 2 wickets in hand: $S_{\text{opp\_wkts}} = 0.26$.

#### 3. Concession Momentum Stress ($S_{\text{momentum}}$)
Spikes when the batting team has scored heavily in the previous 18 balls:
$$S_{\text{momentum}} = \sigma\Big(0.14 \cdot (\text{recent\_runs\_18b} - 24.0)\Big)$$

#### 4. High-Stakes Defending Leverage ($L_{\text{bowl}}$)
Defending small margins in death overs against recognized batters represents the peak of bowling pressure:
$$L_{\text{bowl}} = \begin{cases} 0.15 & \text{if } \text{balls\_rem} \le 30 \text{ and } \text{buffer\_rpb} \le 1.80 \text{ and } W_{\text{hand}} \ge 3 \\ 0.0 & \text{otherwise} \end{cases}$$

---

### B. Innings 1 Formulation (Restricting the Score)

$$P_{\text{bowl, inn1}} = \min\Big(1.0, \, 0.40 \cdot S_{\text{concession}} + 0.35 \cdot S_{\text{depth}} + 0.25 \cdot S_{\text{stage}}\Big)$$

1. **Concession vs Par Stress ($S_{\text{concession}}$):**
   $$S_{\text{concession}} = \sigma\Big(0.45 \cdot (\text{CRR} - \text{venue\_par\_rpo})\Big)$$
2. **Opposition Batting Depth Threat ($S_{\text{depth}}$):**
   If the opposition is 0 or 1 down after 10–12 overs, the bowling unit faces an explosive death overs onslaught:
   $$S_{\text{depth}} = \left(\frac{W_{\text{hand}}}{10.0}\right) \cdot (\text{progress})^{0.60}$$

---

## 4. Empirical Calibration & Validation Results

### A. Score Distribution Summary Across 193,988 Deliveries
From `outputs/pressure/pressure_distribution.csv`:

| Model / Phase | Deliveries Count | Mean | Std | Min | p10 | p25 | Median | p75 | p90 | p95 | p99 | Max |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Batting Pressure ($P_{\text{bat}}$)** | **193,988** | **0.5025** | **0.1637** | 0.1466 | 0.2990 | 0.3709 | **0.4856** | 0.6228 | 0.7407 | 0.7935 | 0.8584 | 0.9677 |
| **Bowling Pressure ($P_{\text{bowl}}$)** | **193,988** | **0.5140** | **0.1599** | 0.0421 | 0.3084 | 0.4152 | **0.5192** | 0.6173 | 0.7082 | 0.7675 | 0.9066 | 1.0000 |
| Batting (Powerplay) | 61,772 | 0.4334 | 0.1248 | 0.1500 | 0.2800 | 0.3390 | 0.4209 | 0.5208 | 0.6001 | 0.6589 | 0.7395 | 0.8926 |
| Bowling (Powerplay) | 61,772 | 0.4483 | 0.1695 | 0.0421 | 0.2010 | 0.3300 | 0.4739 | 0.5752 | 0.6476 | 0.6907 | 0.7702 | 0.9618 |
| Batting (Middle Overs) | 89,289 | 0.4944 | 0.1536 | 0.1466 | 0.2963 | 0.3716 | 0.4839 | 0.6115 | 0.7109 | 0.7581 | 0.8180 | 0.9290 |
| Bowling (Middle Overs) | 89,289 | 0.5307 | 0.1233 | 0.1601 | 0.3738 | 0.4431 | 0.5275 | 0.6161 | 0.6951 | 0.7386 | 0.8169 | 1.0000 |
| Batting (Death Overs) | 42,927 | 0.6187 | 0.1707 | 0.1817 | 0.3624 | 0.4860 | 0.6445 | 0.7611 | 0.8284 | 0.8522 | 0.8931 | 0.9677 |
| Bowling (Death Overs) | 42,927 | 0.5739 | 0.1796 | 0.1713 | 0.3386 | 0.4426 | 0.5699 | 0.6946 | 0.8186 | 0.8962 | 0.9887 | 1.0000 |

### B. Threshold Sensitivity & Match/Player Coverage
From `outputs/pressure/pressure_validation.csv`:

| Model | Threshold ($\tau$) | High-Pressure Deliveries | % Total Deliveries | Covered Matches | Covered Players | Powerplay % | Middle % | Death % |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Batting | 0.50 | 91,254 | 47.04% | 837 | 806 | 20.09% | 45.54% | 34.37% |
| Bowling | 0.50 | 106,117 | 54.70% | 827 | 567 | 25.39% | 48.76% | 25.85% |
| Batting | 0.55 | 72,828 | 37.54% | 837 | 790 | 16.50% | 44.76% | 38.74% |
| Bowling | 0.55 | 81,601 | 42.06% | 825 | 559 | 24.09% | 47.30% | 28.61% |
| Batting | 0.60 | 55,163 | 28.44% | 816 | 763 | 11.21% | 43.76% | 45.03% |
| Bowling | 0.60 | 56,321 | 29.03% | 814 | 532 | 20.75% | 45.88% | 33.37% |
| **Batting** | **0.65** | **41,085** | **21.18%** | **794** | **730** | **8.48%** | **40.40%** | **51.12%** |
| **Bowling** | **0.65** | **36,151** | **18.64%** | **748** | **498** | **16.49%** | **43.93%** | **39.58%** |
| Batting | 0.70 | 28,458 | 14.67% | 759 | 666 | 5.14% | 35.80% | 59.05% |
| Bowling | 0.70 | 21,298 | 10.98% | 644 | 458 | 12.64% | 38.75% | 48.61% |
| Batting | 0.75 | 17,454 | 9.00% | 694 | 601 | 2.50% | 29.84% | 67.66% |
| Bowling | 0.75 | 11,844 | 6.11% | 530 | 412 | 8.16% | 30.83% | 61.01% |
| Batting | 0.80 | 8,753 | 4.51% | 564 | 508 | 0.37% | 18.66% | 80.98% |
| Bowling | 0.80 | 6,566 | 3.38% | 450 | 346 | 4.31% | 20.80% | 74.89% |

### C. Rationale for the Recommended Threshold ($\tau = 0.65$)
1. **Statistical Optimality:**
   - At $\tau = 0.65$, exactly **21.18% of batting deliveries** and **18.64% of bowling deliveries** qualify as high pressure. This isolates the top quintile of tense match situations while retaining large, robust sample sizes (41,085 batting balls and 36,151 bowling balls).
2. **Broad Player & Match Coverage:**
   - Covers **794 matches** and **730 distinct batters** in batting, and **748 matches** and **498 distinct bowlers** in bowling. This prevents player ratings from being distorted by ultra-small sample sizes.
3. **Balanced Phase Distribution:**
   - Death overs represent ~51% of high-pressure batting and ~40% of high-pressure bowling, while middle overs contribute ~40–44% and powerplay contributes ~8–16%. Crucially, high pressure is **not artificially confined only to the death overs**.

---

## 5. Diagnostic Visualizations

The calibration properties are visualized in the publication-grade figures in `outputs/figures/`:
1. `outputs/figures/pressure_distributions.png`: Dual KDE density curves showing that $P_{\text{bat}}$ (blue) and $P_{\text{bowl}}$ (red) are smooth, unimodal distributions centered at 0.50 with well-behaved tails.
2. `outputs/figures/pressure_by_phase.png`: Boxplots confirming that while median pressure rises from Powerplay (0.42–0.47) to Middle (0.48–0.53) to Death (0.57–0.64), the interquartile ranges overlap, correctly allowing blowout death overs to stay below 0.35.
3. `outputs/figures/pressure_vs_rrr.png`: Dual heatmaps validating the fundamental asymmetry: as RRR rises, batting pressure escalates from 0.30 to 0.88, whereas bowling pressure drops from 0.82 to 0.31.
