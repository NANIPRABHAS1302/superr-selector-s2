# Contextual Value & Runs Above Average (RAA) Methodology

**Module:** `src/superr_selector/contextual_value.py`  
**Dataset Scope:** 193,988 official standard-innings deliveries across 837 matches (2022–2026)  
**Processed Outputs:**
- `data/processed/batting_contextual_value.csv`
- `data/processed/bowling_contextual_value.csv`

---

## 1. Principles of Contextual Contribution (RAA)

The core principle of contextual valuation in cricket is:
$$\text{Contribution} = \text{Actual Outcome} - \text{Expected Outcome}$$

A player is rewarded for producing more runs or taking more wickets than an average player would in that exact match situation, and penalized for producing fewer runs or conceding more wickets.

---

## 2. Dynamic Resource-Based Wicket Valuation ($V_{\text{wkt}}$)

A critical flaw in legacy cricket analytics is assigning arbitrary fixed run values to wickets (e.g., claiming a wicket is universally worth 20 runs).

In T20 cricket, the value of a wicket depends entirely on the remaining balls and remaining wickets:
- Losing a top-order wicket in the 2nd over with 9 wickets in hand carries a modest cost (~10–14 runs) because ample batting depth remains.
- Losing a 4th or 5th wicket in the 8th over threatens an all-out collapse, carrying a massive cost (~18–24 runs).
- Losing a wicket in the 20th over with 2 balls remaining carries a tiny cost (~1.5–3 runs), because the team cannot run out of balls.

### Mathematical Formulation
Let $\hat{R}(b_{\text{rem}}, W_{\text{hand}})$ represent the expected total remaining runs scored from match state $(b_{\text{rem}}, W_{\text{hand}})$, fitted empirically on 98,441 deliveries from completed first innings ($R^2 = 0.8235$).

The marginal resource value of a wicket is the expected runs lost when $W_{\text{hand}}$ drops by 1:
$$V_{\text{wkt}}(b_{\text{rem}}, W_{\text{hand}}) = \hat{R}(b_{\text{rem}}, W_{\text{hand}}) - \hat{R}(b_{\text{rem}}, W_{\text{hand}} - 1)$$

Bounded by physical cricket constraints:
$$V_{\text{wkt}} \in [1.50, \, 24.0] \text{ runs}$$

### Empirical Wicket Value Surface
| Balls Remaining | Full Wickets (9–10) | Stable (7–8) | Fragile (4–6) | Tail (0–3) |
| :---: | :---: | :---: | :---: | :---: |
| **Powerplay (Overs 1–6)** | 12.7 runs | 15.3 runs | 19.2 runs | 23.0 runs |
| **Middle (Overs 7–15)** | 6.5 runs | 10.4 runs | 14.3 runs | 18.5 runs |
| **Death (Overs 16–20)** | 2.5 runs | 4.2 runs | 6.5 runs | 8.8 runs |

Zero arbitrary constants are used; values derive directly from empirical run expectancy surfaces.

---

## 3. Batting Contextual Contribution

For a batter on strike on delivery $t$:
1. **Scoring Component:**
   $$\text{Scoring\_RAA}_t = \text{actual\_batter\_runs}_t - \hat{r}_{\text{bat}, t}$$
2. **Dismissal Cost:**
   $$\text{Dismissal\_Cost}_t = (\text{is\_striker\_dismissed}_t - \hat{p}_{\text{out}, t}) \times V_{\text{wkt}}(S_t)$$
   - If not dismissed: the batter earns a small survival bonus equal to $\hat{p}_{\text{out}, t} \times V_{\text{wkt}}(S_t)$.
   - If dismissed: the batter is penalized by $(1 - \hat{p}_{\text{out}, t}) \times V_{\text{wkt}}(S_t)$.
3. **Total Unweighted Batting RAA:**
   $$\text{RAA}_{\text{bat}, t} = \text{Scoring\_RAA}_t - \text{Dismissal\_Cost}_t$$
4. **Continuous Pressure-Weighted Value:**
   $$\text{C\_Val}_{\text{bat}, t} = P_{\text{bat}, t} \times \text{RAA}_{\text{bat}, t}$$
5. **Thresholded High-Pressure Value ($\tau = 0.65$):**
   $$\text{HP\_Val}_{\text{bat}, t} = \begin{cases} \text{RAA}_{\text{bat}, t} & \text{if } P_{\text{bat}, t} \ge 0.65 \\ 0 & \text{otherwise} \end{cases}$$

---

## 4. Bowling Contextual Contribution

For a bowler on delivery $t$:
1. **Run Suppression Component:**
   $$\text{Suppression\_RAA}_t = \hat{r}_{\text{bowl}, t} - \text{actual\_conceded}_t$$
   Where $\text{actual\_conceded}_t = \text{batter\_runs}_t + \text{wides}_t + \text{noballs}_t$ (byes and leg-byes are excluded from bowler conceded runs).
2. **Wicket Gain Component:**
   $$\text{Wicket\_Gain}_t = (\text{is\_bowler\_wicket}_t - \hat{p}_{\text{wkt}, t}) \times V_{\text{wkt}}(S_t)$$
   - Bowler wickets strictly include bowled, caught, lbw, stumped, and hit wicket.
   - Run-outs and retired hurt/out are strictly excluded ($\text{is\_bowler\_wicket} = 0$).
3. **Total Unweighted Bowling RAA:**
   $$\text{RAA}_{\text{bowl}, t} = \text{Suppression\_RAA}_t + \text{Wicket\_Gain}_t$$
4. **Continuous Pressure-Weighted Value:**
   $$\text{C\_Val}_{\text{bowl}, t} = P_{\text{bowl}, t} \times \text{RAA}_{\text{bowl}, t}$$

---

## 5. Non-Zero-Sum Demonstration

Batting RAA and Bowling RAA are **not** identical opposites on every delivery:
1. **Fielding Extras Disconnect:** Byes and leg-byes are credited against the batting team's run deficit, but are not debited from the bowler's runs conceded.
2. **Run-Out Attribution Disconnect:** A run-out penalizes the batting side via marginal resource loss, but is not credited to the bowler as a bowling wicket.
3. **Pressure Asymmetry:** $P_{\text{bat}}$ and $P_{\text{bowl}}$ respond asymmetrically to match states, meaning pressure-weighted contributions diverge in competitive chases.

On a population level across all 193,988 deliveries:
- Mean Unweighted Batting RAA: **-0.0001**
- Mean Unweighted Bowling RAA: **+0.0001**
- Mean Pressure-Weighted Batting Value: **+0.0003**
- Mean Pressure-Weighted Bowling Value: **-0.0000**
- Both models are centered at zero relative to the tournament baseline.
