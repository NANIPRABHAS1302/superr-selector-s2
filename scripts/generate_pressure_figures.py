"""Generate high-quality diagnostic and calibration figures for Phase 3 Pressure Engine.

Outputs:
1. outputs/figures/pressure_distributions.png: Batting vs Bowling pressure density distributions.
2. outputs/figures/pressure_by_phase.png: Pressure boxplots across match phases (Powerplay, Middle, Death).
3. outputs/figures/pressure_vs_rrr.png: Heatmap / surface of pressure vs RRR and wickets in hand.
4. outputs/figures/venue_par_shrinkage.png: Empirical Bayes shrinkage of venue par by sample size.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FIGURES_DIR = Path("outputs/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Set clean aesthetic styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 11


def plot_pressure_distributions(bat_p: pd.Series, bowl_p: pd.Series) -> None:
    """Plot overlay KDE distributions of Batting and Bowling Pressure."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)

    sns.kdeplot(bat_p, ax=ax, label="Batting Pressure ($P_{bat}$)", color="#1f77b4", linewidth=2.5, fill=True, alpha=0.25)
    sns.kdeplot(bowl_p, ax=ax, label="Bowling Pressure ($P_{bowl}$)", color="#d62728", linewidth=2.5, fill=True, alpha=0.25)

    ax.axvline(0.65, color="black", linestyle="--", linewidth=1.5, label="High Pressure Reference (0.65)")
    ax.axvline(bat_p.median(), color="#1f77b4", linestyle=":", linewidth=1.2, label=f"Batting Median ({bat_p.median():.2f})")
    ax.axvline(bowl_p.median(), color="#d62728", linestyle=":", linewidth=1.2, label=f"Bowling Median ({bowl_p.median():.2f})")

    ax.set_title("Distribution of Reconstructed Pressure Indices (Official IPL + T20I)", pad=12, fontweight="bold")
    ax.set_xlabel("Pressure Index [0, 1]")
    ax.set_ylabel("Density")
    ax.set_xlim(0.0, 1.0)
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()

    out_p = FIGURES_DIR / "pressure_distributions.png"
    plt.savefig(out_p)
    plt.close()
    print(f"Saved {out_p}")


def plot_pressure_by_phase(df: pd.DataFrame) -> None:
    """Plot boxplots of pressure by match phase."""
    plot_df = pd.melt(
        df[["innings_phase", "batting_pressure", "bowling_pressure"]],
        id_vars=["innings_phase"],
        value_vars=["batting_pressure", "bowling_pressure"],
        var_name="Role",
        value_name="Pressure",
    )
    plot_df["Role"] = plot_df["Role"].map({"batting_pressure": "Batting", "bowling_pressure": "Bowling"})

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    order = ["Powerplay", "Middle", "Death"]

    sns.boxplot(
        data=plot_df,
        x="innings_phase",
        y="Pressure",
        hue="Role",
        order=order,
        palette={"Batting": "#1f77b4", "Bowling": "#d62728"},
        ax=ax,
        fliersize=1,
    )

    ax.axhline(0.65, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Threshold 0.65")
    ax.set_title("Pressure Index Distribution across Innings Phases", pad=12, fontweight="bold")
    ax.set_xlabel("Innings Phase")
    ax.set_ylabel("Pressure Index")
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=True, loc="upper left")
    plt.tight_layout()

    out_p = FIGURES_DIR / "pressure_by_phase.png"
    plt.savefig(out_p)
    plt.close()
    print(f"Saved {out_p}")


def plot_pressure_vs_rrr(df: pd.DataFrame) -> None:
    """Plot relationship between Required Run Rate, Wickets in Hand, and Pressure in Innings 2."""
    inn2 = df[(df["innings"] == 2) & df["required_run_rate_before"].notna() & (df["required_run_rate_before"] <= 24)].copy()

    # Discretize RRR and Wickets in hand
    inn2["rrr_bin"] = pd.cut(inn2["required_run_rate_before"], bins=[0, 6, 8, 10, 12, 14, 18, 24], labels=["<6", "6-8", "8-10", "10-12", "12-14", "14-18", "18-24"])
    inn2["wkt_bin"] = pd.cut(inn2["wickets_in_hand_before"], bins=[-1, 2, 4, 6, 8, 10], labels=["0-2 (Tail)", "3-4 (Lower)", "5-6 (Middle)", "7-8 (Top)", "9-10 (Full)"])

    bat_heat = inn2.pivot_table(index="wkt_bin", columns="rrr_bin", values="batting_pressure", aggfunc="mean")
    bowl_heat = inn2.pivot_table(index="wkt_bin", columns="rrr_bin", values="bowling_pressure", aggfunc="mean")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    sns.heatmap(bat_heat, annot=True, fmt=".2f", cmap="YlOrRd", vmin=0.2, vmax=0.9, ax=ax1, cbar_kws={"label": "Mean Batting Pressure"})
    ax1.set_title("Batting Pressure by RRR and Wickets in Hand (Inn 2)", fontweight="bold")
    ax1.set_xlabel("Required Run Rate (RRR)")
    ax1.set_ylabel("Wickets in Hand")

    sns.heatmap(bowl_heat, annot=True, fmt=".2f", cmap="Blues", vmin=0.2, vmax=0.9, ax=ax2, cbar_kws={"label": "Mean Bowling Pressure"})
    ax2.set_title("Bowling Pressure by RRR and Wickets in Hand (Inn 2)", fontweight="bold")
    ax2.set_xlabel("Required Run Rate (RRR)")
    ax2.set_ylabel("Wickets in Hand")

    plt.tight_layout()
    out_p = FIGURES_DIR / "pressure_vs_rrr.png"
    plt.savefig(out_p)
    plt.close()
    print(f"Saved {out_p}")


def plot_venue_par_shrinkage() -> None:
    """Plot Empirical Bayes shrinkage of venue par by sample size."""
    sum_df = pd.read_csv("outputs/pressure/venue_par_summary.csv")

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)

    # Plot points sized by sample size
    for fmt, color, marker in [("T20", "#1f77b4", "o"), ("T20I", "#2ca02c", "s")]:
        sub = sum_df[sum_df["match_format"] == fmt]
        ax.scatter(sub["raw_mean_runs"], sub["shrunk_par_runs"], s=sub["matches_count"] * 6 + 15, alpha=0.7, color=color, label=f"{fmt} Venues", edgecolors="k", linewidths=0.5)

    # 45-degree line (no shrinkage)
    lims = [120, 220]
    ax.plot(lims, lims, "k--", alpha=0.5, label="Identity (No Shrinkage)")

    # Format prior reference lines
    t20_prior = sum_df[sum_df["match_format"] == "T20"]["format_prior_mean"].iloc[0]
    t20i_prior = sum_df[sum_df["match_format"] == "T20I"]["format_prior_mean"].iloc[0]

    ax.axhline(t20_prior, color="#1f77b4", linestyle=":", alpha=0.6, label=f"IPL Prior ({t20_prior:.1f})")
    ax.axhline(t20i_prior, color="#2ca02c", linestyle=":", alpha=0.6, label=f"T20I Prior ({t20i_prior:.1f})")

    ax.set_title("Hierarchical Empirical Bayes Venue-Par Shrinkage (k = 5.0)", pad=12, fontweight="bold")
    ax.set_xlabel("Raw Venue Sample Mean [Runs]")
    ax.set_ylabel("Shrunk Venue Par [Runs]")
    ax.set_xlim(125, 215)
    ax.set_ylim(140, 205)
    ax.legend(frameon=True, loc="upper left")
    plt.tight_layout()

    out_p = FIGURES_DIR / "venue_par_shrinkage.png"
    plt.savefig(out_p)
    plt.close()
    print(f"Saved {out_p}")


def main() -> None:
    st = pd.read_csv("data/processed/match_state_features.csv", low_memory=False)
    bat = pd.read_csv("data/processed/batting_pressure_features.csv")
    bowl = pd.read_csv("data/processed/bowling_pressure_features.csv")

    comb = st.copy()
    comb["batting_pressure"] = bat["batting_pressure"]
    comb["bowling_pressure"] = bowl["bowling_pressure"]

    print("Generating diagnostic figures...")
    plot_pressure_distributions(comb["batting_pressure"], comb["bowling_pressure"])
    plot_pressure_by_phase(comb)
    plot_pressure_vs_rrr(comb)
    plot_venue_par_shrinkage()
    print("All figures successfully created in outputs/figures/")


if __name__ == "__main__":
    main()
