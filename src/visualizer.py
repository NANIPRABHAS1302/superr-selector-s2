import matplotlib.pyplot as plt
import numpy as np
from src.config import OUT_FIGS

def generate_all_charts(el_bat, el_bowl):
    plt.style.use('dark_background')

    # Chart 1: Side-by-side Top 10 PRI Bar Charts
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor='#0b0e1a')
    for ax in axes:
        ax.set_facecolor('#13182b')

    b10 = el_bat.head(10).iloc[::-1]
    axes[0].barh(b10['player_name'], b10['pri_100'], color='#ff2a85', edgecolor='white', height=0.65)
    axes[0].set_title("Top 10 Most Reliable Batters Under Pressure (PRI)", fontsize=13, fontweight='bold', color='#ff2a85')
    axes[0].set_xlabel("Bayesian Pressure Reliability Index (0-100)")
    axes[0].set_xlim(50, 80)

    bw10 = el_bowl.head(10).iloc[::-1]
    axes[1].barh(bw10['player_name'], bw10['pri_100'], color='#00d2ff', edgecolor='white', height=0.65)
    axes[1].set_title("Top 10 Most Reliable Bowlers Under Pressure (PRI)", fontsize=13, fontweight='bold', color='#00d2ff')
    axes[1].set_xlabel("Bayesian Pressure Reliability Index (0-100)")
    axes[1].set_xlim(50, 80)

    plt.tight_layout()
    plt.savefig(OUT_FIGS / "01_top10_batters_and_bowlers_pri.png", dpi=300)
    plt.close()

    # Chart 2: Batting Quadrant Matrix
    fig, ax = plt.subplots(figsize=(11, 7), facecolor='#0b0e1a')
    ax.set_facecolor('#13182b')
    sub_b = el_bat.head(25)
    sc = ax.scatter(sub_b['eb_hp_w_raa_100'], sub_b['pos_impact_rate']*100, s=sub_b['hp_balls']*0.6, c=sub_b['pri_100'], cmap='plasma', alpha=0.9, edgecolors='white')
    for _, r in sub_b.head(12).iterrows():
        ax.annotate(r['player_name'], (r['eb_hp_w_raa_100'], r['pos_impact_rate']*100 + 0.8), fontsize=9, color='white', fontweight='bold')
    ax.set_title("Batting Pressure Matrix: Bayesian Value Added vs. Match Consistency", fontsize=13, fontweight='bold', color='#ff2a85')
    ax.set_xlabel("Empirical Bayes High-Pressure RAA per 100 Balls")
    ax.set_ylabel("Positive High-Pressure Match Impact Rate (%)")
    plt.colorbar(sc, ax=ax, label="PRI Score")
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "02_batting_quadrant_matrix.png", dpi=300)
    plt.close()

    # Chart 3: Bowling Quadrant Matrix
    fig, ax = plt.subplots(figsize=(11, 7), facecolor='#0b0e1a')
    ax.set_facecolor('#13182b')
    sub_bw = el_bowl.head(25)
    sc2 = ax.scatter(sub_bw['eb_hp_w_raa_24'], sub_bw['pos_impact_rate']*100, s=sub_bw['hp_legal_balls']*0.5, c=sub_bw['pri_100'], cmap='viridis', alpha=0.9, edgecolors='white')
    for _, r in sub_bw.head(12).iterrows():
        ax.annotate(r['player_name'], (r['eb_hp_w_raa_24'], r['pos_impact_rate']*100 + 0.8), fontsize=9, color='white', fontweight='bold')
    ax.set_title("Bowling Pressure Matrix: Bayesian Value Added vs. Spell Consistency", fontsize=13, fontweight='bold', color='#00d2ff')
    ax.set_xlabel("Empirical Bayes High-Pressure RAA per 24 Balls (4 Overs)")
    ax.set_ylabel("Positive High-Pressure Spell Impact Rate (%)")
    plt.colorbar(sc2, ax=ax, label="PRI Score")
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "03_bowling_quadrant_matrix.png", dpi=300)
    plt.close()

    # Chart 4: Clutch Lift Comparison (Normal vs High Pressure Economy for Top 10 Bowlers)
    fig, ax = plt.subplots(figsize=(11, 6), facecolor='#0b0e1a')
    ax.set_facecolor('#13182b')
    y_pos = np.arange(len(bw10))
    ax.hlines(y=y_pos, xmin=bw10['hp_econ'], xmax=bw10['base_econ'], color='white', alpha=0.6, linewidth=2)
    ax.scatter(bw10['base_econ'], y_pos, color='#ffaa00', s=90, label='Normal Baseline Economy', zorder=3)
    ax.scatter(bw10['hp_econ'], y_pos, color='#00d2ff', s=90, label='High-Pressure Economy (PI >= 0.65)', zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bw10['player_name'])
    ax.set_xlabel("Economy Rate (Runs per Over — Lower is Better)")
    ax.set_title("Top 10 Bowlers: High-Pressure Economy Suppression vs. Normal Baseline", fontsize=13, fontweight='bold', color='#00d2ff')
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "04_clutch_lift_comparison.png", dpi=300)
    plt.close()
