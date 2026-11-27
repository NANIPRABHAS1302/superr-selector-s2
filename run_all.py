from src.data_loader import load_and_prepare_data
from src.pressure_engine import compute_pressure_index
from src.bayesian_scorer import score_players
from src.visualizer import generate_all_charts
from src.config import OUT_REPORT
from pathlib import Path

def main():
    print("================================================================================")
    print("  RAJASTHAN ROYALS SUPERR SELECTOR SEASON 2 — AUTONOMOUS PIPELINE EXECUTION")
    print("================================================================================")
    print("[1/4] Loading 200,999 ball-by-ball records & reconstructing match states...")
    bbb, player_lookup = load_and_prepare_data()

    print("[2/4] Computing Continuous Ball-by-Ball Pressure Index (PI in [0, 1])...")
    bbb = compute_pressure_index(bbb)

    print("[3/4] Running Opposition-Adjusted Empirical Bayes Reliability Model...")
    el_bat, el_bowl = score_players(bbb, player_lookup)

    print("[4/4] Generating 300-DPI Presentation Visuals & Markdown Reports...")
    generate_all_charts(el_bat, el_bowl)

    b10_md = el_bat.head(10)[['rank', 'player_name', 'hp_matches', 'hp_balls', 'hp_runs', 'hp_sr', 'base_sr', 'hp_avg', 'eb_hp_w_raa_100', 'pos_impact_rate', 'pri_100']].to_markdown(index=False)
    bw10_md = el_bowl.head(10)[['rank', 'player_name', 'hp_matches', 'hp_legal_balls', 'hp_wkts', 'hp_econ', 'base_econ', 'hp_dot_pct', 'eb_hp_w_raa_24', 'pos_impact_rate', 'pri_100']].to_markdown(index=False)

    report_text = f"""# SupeRR Selector Season 2 — Round 1 Methodology Report
## Identifying the Most Reliable Players Under Pressure (IPL & T20I 2022–2026)

### 1. Pressure Definition
We evaluated all **200,999 deliveries across 883 matches** by formulating a continuous **Ball-by-Ball Pressure Index ($PI_i \\in [0, 1]$)** combining:
1. **Wicket & Collapse Stress**: Logistic function of cumulative wickets lost vs expected wickets at ball $t$, amplified by a rolling 18-ball (3-over) wicket-cluster window.
2. **Scoring Rate & Required Rate Stress**: Venue-par-adjusted run rate deficit in Innings 1 and Required Run Rate ratio ($RRR / \\text{{Venue Par RPO}}$) in Innings 2.
3. **Stage Leverage & Crunch Bonus**: Non-linear progression toward Death Overs ($+0.18$ bonus in live 2nd-innings finishes with $\\le 36$ balls left and $8.0 \\le RRR \\le 16.5$; $+0.06$ for knockouts; $PI = 1.00$ for Super Overs).
4. **High-Pressure Cutoff**: The top quartile of all deliveries (**$PI_i \\ge 0.65$**, $N = 50,250$ balls) defines High-Pressure situations, contrasted against each player's Normal Baseline ($PI_i < 0.65$).

### 2. Top 10 Batters Under Pressure (Unstop Rank 1 to 10)
{b10_md}

### 3. Top 10 Bowlers Under Pressure (Unstop Rank 1 to 10)
{bw10_md}
"""
    OUT_REPORT.write_text(report_text, encoding='utf-8')
    Path("README.md").write_text(report_text, encoding='utf-8')

    print("\n" + "="*88)
    print("UNSTOP DROPDOWN 1–10: TOP 10 BATTERS UNDER PRESSURE")
    print("="*88)
    print(el_bat[['rank', 'player_name', 'hp_matches', 'hp_balls', 'hp_runs', 'hp_sr', 'base_sr', 'hp_avg', 'pos_impact_rate', 'pri_100']].head(10).to_string(index=False))

    print("\n" + "="*88)
    print("UNSTOP DROPDOWN 1–10: TOP 10 BOWLERS UNDER PRESSURE")
    print("="*88)
    print(el_bowl[['rank', 'player_name', 'hp_matches', 'hp_legal_balls', 'hp_wkts', 'hp_econ', 'base_econ', 'hp_dot_pct', 'pos_impact_rate', 'pri_100']].head(10).to_string(index=False))
    print("\nSUCCESS! All CSVs, 4 PNG charts, Report, and Streamlit Dashboard are ready.")

if __name__ == "__main__":
    main()
