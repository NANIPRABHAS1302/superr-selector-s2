# SupeRR Selector Season 2 — Round 1 Methodology Report
## Identifying the Most Reliable Players Under Pressure (IPL & T20I 2022–2026)

### 1. Pressure Definition
We evaluated all **200,999 deliveries across 883 matches** by formulating a continuous **Ball-by-Ball Pressure Index ($PI_i \in [0, 1]$)** combining:
1. **Wicket & Collapse Stress**: Logistic function of cumulative wickets lost vs expected wickets at ball $t$, amplified by a rolling 18-ball (3-over) wicket-cluster window.
2. **Scoring Rate & Required Rate Stress**: Venue-par-adjusted run rate deficit in Innings 1 and Required Run Rate ratio ($RRR / \text{Venue Par RPO}$) in Innings 2.
3. **Stage Leverage & Crunch Bonus**: Non-linear progression toward Death Overs ($+0.18$ bonus in live 2nd-innings finishes with $\le 36$ balls left and $8.0 \le RRR \le 16.5$; $+0.06$ for knockouts; $PI = 1.00$ for Super Overs).
4. **High-Pressure Cutoff**: The top quartile of all deliveries (**$PI_i \ge 0.65$**, $N = 50,250$ balls) defines High-Pressure situations, contrasted against each player's Normal Baseline ($PI_i < 0.65$).

### 2. Top 10 Batters Under Pressure (Unstop Rank 1 to 10)
|   rank | player_name          |   hp_matches |   hp_balls |   hp_runs |   hp_sr |   base_sr |   hp_avg |   eb_hp_w_raa_100 |   pos_impact_rate |   pri_100 |
|-------:|:---------------------|-------------:|-----------:|----------:|--------:|----------:|---------:|------------------:|------------------:|----------:|
|      1 | Ayush Badoni         |           33 |        355 |       510 | 143.662 |   140.441 |  51      |           34.4911 |          0.76     |   73.3724 |
|      2 | Hardik Pandya        |           53 |        499 |       699 | 140.08  |   142.175 |  41.1176 |           32.6442 |          0.771429 |   68.0165 |
|      3 | Andre Russell        |           41 |        433 |       734 | 169.515 |   173.333 |  33.3636 |           29.8249 |          0.724138 |   65.3153 |
|      4 | Nicholas Pooran      |           36 |        343 |       569 | 165.889 |   155.153 |  37.9333 |           37.111  |          0.681818 |   65.2193 |
|      5 | Tim David            |           54 |        527 |       886 | 168.121 |   184.835 |  35.44   |           39.0817 |          0.72973  |   64.6883 |
|      6 | Shreyas Iyer         |           27 |        264 |       404 | 153.03  |   153.154 |  40.4    |           28.8433 |          0.764706 |   63.5129 |
|      7 | Ravindra Jadeja      |           47 |        513 |       685 | 133.528 |   136.854 |  38.0556 |           25.9781 |          0.694444 |   62.1856 |
|      8 | Shashank Singh       |           27 |        284 |       438 | 154.225 |   169.203 |  43.8    |           31.7511 |          0.666667 |   61.9718 |
|      9 | Mahendra Singh Dhoni |           35 |        340 |       486 | 142.941 |   168.293 |  37.3846 |           30.2094 |          0.64     |   61.721  |
|     10 | Daryl Mitchell       |           29 |        232 |       327 | 140.948 |   146.078 |  29.7273 |           17.5492 |          0.833333 |   61.5018 |

### 3. Top 10 Bowlers Under Pressure (Unstop Rank 1 to 10)
|   rank | player_name         |   hp_matches |   hp_legal_balls |   hp_wkts |   hp_econ |   base_econ |   hp_dot_pct |   eb_hp_w_raa_24 |   pos_impact_rate |   pri_100 |
|-------:|:--------------------|-------------:|-----------------:|----------:|----------:|------------:|-------------:|-----------------:|------------------:|----------:|
|      1 | Kuldeep Yadav       |           56 |              548 |        48 |   7.16058 |     8.35871 |      39.115  |         18.5369  |          0.521739 |   75.9403 |
|      2 | Varun Chakravarthy  |           56 |              672 |        49 |   6.5625  |     8.6456  |      45.1237 |         16.5032  |          0.673077 |   75.7938 |
|      3 | Andre Russell       |           30 |              230 |        26 |   9.13043 |    11.7481  |      36.9748 |         14.485   |          0.65     |   75.223  |
|      4 | Sunil Narine        |           31 |              373 |        21 |   5.45308 |     7.31897 |      45.2128 |         15.0426  |          0.653846 |   73.7845 |
|      5 | Wanindu Hasaranga   |           52 |              525 |        47 |   7.49714 |     8.09404 |      41.651  |         14.759   |          0.609756 |   71.9117 |
|      6 | Matheesha Pathirana |           38 |              459 |        39 |   7.88235 |     9.47697 |      35.2381 |         10.417   |          0.75     |   69.8507 |
|      7 | Mustafizur Rahman   |           49 |              506 |        41 |   7.01976 |     8.14766 |      44.2125 |          9.1453  |          0.658537 |   67.7826 |
|      8 | Rashid Khan         |           80 |              813 |        61 |   7.01845 |     7.60703 |      40.6061 |         11.4486  |          0.6      |   65.8324 |
|      9 | Mohit Sharma        |           26 |              253 |        21 |   8.86957 |    10.1364  |      32.0755 |          9.69124 |          0.6      |   64.5035 |
|     10 | Jofra Archer        |           29 |              242 |        19 |   7.28926 |     9.45723 |      43.4263 |          9.81277 |          0.576923 |   64.3129 |
