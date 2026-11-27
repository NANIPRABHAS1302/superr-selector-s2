# SupeRR Selector Season 2 — Venue-Par Architecture & Empirical Bayes Shrinkage

**Document Version:** 1.0.0  
**Phase:** Phase 3 — Pressure Index Engine & Venue-Par Architecture  
**Module:** `src/superr_selector/venue_par.py`  
**Test Suite:** `tests/test_venue_par.py`  
**Summary Dataset:** `outputs/pressure/venue_par_summary.csv` (111 format-venue pairs)  
**Figure:** `outputs/figures/venue_par_shrinkage.png`  
**Generated Date:** 2026-11-18  

---

## 1. Executive Summary & Objective

In professional Twenty20 cricket, pitch conditions, boundary dimensions, altitude, and weather induce substantial scoring variations across grounds. A target of 165 runs at the slow, spin-friendly MA Chidambaram Stadium in Chennai represents an above-par total, whereas 165 runs at the compact, high-altitude M. Chinnaswamy Stadium in Bengaluru represents a sub-par total.

However, estimating venue par purely from raw historical sample averages suffers from severe small-sample distortion:
- **Small-Sample Noise:** 45 of the 95 venues have $\le 3$ matches, and 14 venues have only a single match. A raw sample mean from $n=1$ match of 210 runs would erroneously brand that ground as a batting paradise.
- **Data Leakage:** If a match's own first-innings score is used to compute the venue par benchmark against which that same match is evaluated, circular leakage contaminates the pressure calculation.

Phase 3 implements a **Hierarchical Empirical Bayes Shrinkage Model** with strict **Leave-One-Match-Out (LOO)** estimation across the **820 verified completed matches**.

---

## 2. Hierarchical Empirical Bayes Shrinkage

### A. Mathematical Formulation
Let $y_{m, v, F}$ denote the first-innings score of match $m$ held at venue $v$ in competition format $F \in \{\text{IPL (T20)}, \text{T20I}\}$.

1. **Format-Level Empirical Priors ($\mu_F$):**
   Scoring dynamics differ significantly between the high-scoring Indian Premier League and diverse global T20 Internationals:
   $$\mu_{\text{IPL}} = 174.94 \text{ runs} \quad (8.75 \text{ RPO}), \quad \sigma^2_{\text{IPL}} = 1273.5$$
   $$\mu_{\text{T20I}} = 162.26 \text{ runs} \quad (8.11 \text{ RPO}), \quad \sigma^2_{\text{T20I}} = 1265.9$$

2. **Venue-Level Sample Statistics:**
   For venue $v$ in format $F$ with $n_{v, F}$ eligible matches:
   $$\bar{y}_{v, F} = \frac{1}{n_{v, F}} \sum_{m=1}^{n_{v, F}} y_{m, v, F}$$

3. **James-Stein / Empirical Bayes Weight ($w_{v, F}$):**
   The shrinkage factor balances the within-venue sampling variance against between-venue heterogeneity:
   $$k = \frac{\sigma^2_{\text{within}}}{\sigma^2_{\text{between}}} \approx 5.0$$
   $$w_{v, F} = \frac{n_{v, F}}{n_{v, F} + k}$$

4. **Shrunk Venue Par ($\hat{\mu}_{v, F}$):**
   $$\hat{\mu}_{v, F} = w_{v, F} \cdot \bar{y}_{v, F} + (1 - w_{v, F}) \cdot \mu_F$$
   $$\text{par\_rpo}_{v, F} = \frac{\hat{\mu}_{v, F}}{20.0}$$

### B. Shrinkage Dynamics Across Sample Sizes
- **Single-Match Venues ($n=1$):** Weight $w = \frac{1}{1 + 5} = 0.1667$. The estimate is pulled **83.3% towards the format prior**, completely buffering against anomalous blowout matches.
- **Moderate Venues ($n=5$):** Weight $w = \frac{5}{5 + 5} = 0.5000$. Exactly 50% weight to venue evidence and 50% to format prior.
- **High-Volume Grounds ($n \ge 30$):** Weight $w \ge \frac{30}{30 + 5} = 0.8571$. The venue's authentic historical characteristics dominate the expectation (>85% weight).
- **Unseen Venues ($n=0$):** Weight $w = 0.0$. Reverts cleanly to the format-level expectation.

---

## 3. Leave-One-Match-Out (LOO) Data Leakage Prevention

### The Leakage Problem
In standard machine learning and statistical modeling, evaluating an observation against a baseline computed from a dataset that includes that observation introduces optimistic bias:
- If a match features an extraordinary score of 260 runs, including that 260 in the venue mean artificially inflates the venue par, distorting the pressure calculated for the chasing team.

### LOO Algorithm
For every match $m$ at venue $v$ in format $F$:
1. The match's own first-innings runs $y_{m}$ is subtracted from the venue's running total and sample size:
   $$n_{v, -m} = n_{v} - 1, \quad \bar{y}_{v, -m} = \frac{\sum_{j \ne m} y_j}{n_{v, -m}}$$
2. The match's score is simultaneously excluded from the format prior:
   $$N_{F, -m} = N_F - 1, \quad \mu_{F, -m} = \frac{\sum_{j \ne m} y_j}{N_{F, -m}}$$
3. The out-of-fold benchmark is computed strictly on the remaining evidence:
   $$\hat{\mu}_{v, -m} = \frac{n_{v, -m}}{n_{v, -m} + k} \cdot \bar{y}_{v, -m} + \frac{k}{n_{v, -m} + k} \cdot \mu_{F, -m}$$
4. For matches that were excluded from the 820 training set (e.g. rain-shortened matches), the full 820-match model is evaluated without modification, as those matches were never in the training set.

**Zero Data Leakage:** Every delivery in `match_state_features.csv` carries an uncompromised, out-of-fold `venue_par_runs` and `venue_par_rpo`.

---

## 4. Top Grounds Benchmark Summary

Excerpts from `outputs/pressure/venue_par_summary.csv`:

| Venue ID | Format | Sample Size ($n$) | Raw Mean Runs | Format Prior | Shrinkage Weight | Shrunk Par Runs | Shrunk Par RPO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **3** | IPL (T20) | 51 | 173.37 | 174.94 | 0.9107 | **173.51** | **8.68** |
| **49** | IPL (T20) | 38 | 180.26 | 174.94 | 0.8837 | **179.65** | **8.98** |
| **1** | IPL (T20) | 32 | 163.03 | 174.94 | 0.8649 | **164.63** | **8.23** |
| **8** | IPL (T20) | 31 | 186.42 | 174.94 | 0.8611 | **184.83** | **9.24** |
| **3272** | IPL (T20) | 29 | 167.31 | 174.94 | 0.8529 | **168.33** | **8.42** |
| **7** | IPL (T20) | 28 | 179.82 | 174.94 | 0.8485 | **179.08** | **8.95** |
| **10** | IPL (T20) | 27 | 185.11 | 174.94 | 0.8438 | **183.52** | **9.18** |
| **59** | IPL (T20) | 26 | 175.81 | 174.94 | 0.8387 | **175.67** | **8.78** |
| **112** | T20I | 27 | 158.44 | 162.26 | 0.8438 | **159.04** | **7.95** |
| **42** | T20I | 24 | 167.29 | 162.26 | 0.8276 | **166.42** | **8.32** |

---

## 5. Visual Validation

The shrinkage effect is visually demonstrated in `outputs/figures/venue_par_shrinkage.png`:
- Large sample venues ($n \ge 25$) align tightly along the 45-degree diagonal.
- Small sample venues ($n \le 3$) are visibly drawn towards the respective format horizontal prior lines (174.94 for IPL, 162.26 for T20I), stabilizing expected par benchmarks across all 193,988 deliveries.
