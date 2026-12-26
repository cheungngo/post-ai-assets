"""Publication-grade matplotlib figures for the Post-AI 6-Asset Economy study."""

from __future__ import annotations

from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
    }
)

PALETTE = {
    "navy": "#0F172A",
    "blue": "#1D4ED8",
    "teal": "#0D9488",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#64748B",
}


def generate_all_figures(
    paths_10yr: Dict[str, np.ndarray],
    paths_15yr: Dict[str, np.ndarray],
    df_10yr: pd.DataFrame,
    df_theta: pd.DataFrame,
    df_stress: pd.DataFrame,
    w_star: np.ndarray,
    theta_star: float,
    out_dir: Path,
) -> None:
    """Render all 4 manuscript figures at 300 DPI."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_fig1_trajectories(paths_10yr, paths_15yr, out_dir / "fig1_wealth_trajectories_10yr_15yr.png")
    _plot_fig2_two_tier_theta(df_theta, theta_star, out_dir / "fig2_two_tier_theta_theorem.png")
    _plot_fig3_kelly_and_stress(w_star, df_stress, out_dir / "fig3_kelly_portfolio_and_stress.png")
    _plot_fig4_purity_phase_space(df_10yr, out_dir / "fig4_purity_vs_wealth_phase_space.png")


def _plot_fig1_trajectories(
    paths_10yr: Dict[str, np.ndarray],
    paths_15yr: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    ax = axes[0]
    t10 = np.arange(41) / 4.0
    specs_10 = [
        ("12. Mega-Cap Infrastructure Baron (W0=20, Owns P + D)", "Mega-Cap Infra Baron (P+D)", PALETTE["navy"], "-"),
        ("10. Kelly-Optimal Fixed Sovereign (u*, theta*)", "Kelly-Optimal Sovereign (u*, θ*)", PALETTE["teal"], "-"),
        ("9. Regulated/Clinical Sovereign Triad (K + F + L + R)", "Regulated Sovereign (K+F+L+R)", PALETTE["blue"], "--"),
        ("8. Creator/Market Sovereign Triad (K + F + D + R)", "Creator Sovereign (K+F+D+R)", PALETTE["amber"], "-."),
        ("0. Unmoated Cognitive Worker (Standard Labor)", "Unmoated Cognitive Worker", PALETTE["slate"], ":"),
        ("1. Pure Private Vault (K Only -> Echo Chamber)", "Single-Asset Collapse (K/F/D/L Only)", PALETTE["crimson"], "-"),
    ]
    for key, label, color, ls in specs_10:
        arr = paths_10yr[key]
        med = np.median(arr, axis=0)
        p25, p75 = np.percentile(arr, [25, 75], axis=0)
        ax.plot(t10, med, label=label, color=color, linestyle=ls, linewidth=2.2)
        ax.fill_between(t10, p25, p75, color=color, alpha=0.10)

    ax.axhline(1.0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.015, 25)
    ax.set_xlabel("Years", fontsize=11, fontweight="bold")
    ax.set_ylabel("Normalized Wealth Multiple W(t) / W0 (log scale)", fontsize=10.5, fontweight="bold")
    ax.set_title("A. 10-Year 'i-Shaped' Bifurcation Across Archetypes", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(fontsize=8.3, loc="lower left", frameon=True, framealpha=0.92)

    ax2 = axes[1]
    t15 = np.arange(61) / 4.0
    specs_15 = [
        ("12. Mega-Cap Infrastructure Baron (W0=20, Owns P + D)", "Mega-Cap Infra Baron (45.0x)", PALETTE["navy"], "-"),
        ("11. Two-Stage Sovereign (Stage 1 K+F+Moat -> Stage 2 P)", "Two-Stage Sovereign -> P Lock-In (42.4x)", PALETTE["purple"], "-"),
        ("10. Kelly-Optimal Fixed Sovereign (u*, theta*)", "Kelly-Optimal Asset-Light (40.8x)", PALETTE["teal"], "--"),
        ("9. Regulated/Clinical Sovereign Triad (K + F + L + R)", "Regulated Triad (36.2x)", PALETTE["blue"], "-."),
        ("8. Creator/Market Sovereign Triad (K + F + D + R)", "Creator Triad (22.9x)", PALETTE["amber"], ":"),
    ]
    for key, label, color, ls in specs_15:
        arr = paths_15yr[key]
        med = np.median(arr, axis=0)
        p25, p75 = np.percentile(arr, [25, 75], axis=0)
        ax2.plot(t15, med, label=label, color=color, linestyle=ls, linewidth=2.2)
        ax2.fill_between(t15, p25, p75, color=color, alpha=0.10)

    ax2.axhline(5.0, color=PALETTE["purple"], linestyle=":", linewidth=1.1, alpha=0.8)
    ax2.text(0.4, 5.6, "MES Threshold (W = 5.0×)", fontsize=8.5, color=PALETTE["purple"], fontweight="bold")
    ax2.set_xlabel("Years", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Normalized Wealth Multiple W(t) / W0 (linear scale)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. 15-Year Phase Transition: Stage-2 Physical Bottleneck Crossover", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(fontsize=8.3, loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_two_tier_theta(df_theta: pd.DataFrame, theta_star: float, out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    x = df_theta["Theta_Public_Pct"].values
    med = df_theta["Median_Mult"].values
    p10 = df_theta["P10_Mult"].values
    p90 = df_theta["P90_Mult"].values
    ruin = df_theta["Ruin_Prob_%"].values

    ax1.plot(x, med, color=PALETTE["blue"], marker="o", linewidth=2.5, markersize=6, label="10-Yr Median Multiple (left)")
    ax1.fill_between(x, p10, p90, color=PALETTE["blue"], alpha=0.15, label="P10–P90 Confidence Band")
    ax1.axvline(theta_star * 100.0, color=PALETTE["teal"], linestyle="--", linewidth=1.6, label=f"Optimal θ* = {theta_star*100:.1f}%")

    ax1.annotate(
        "Silent Hermit Trap\n(0% Public -> 0.05×)",
        xy=(0.0, med[0]),
        xytext=(6.0, 1.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
        fontsize=8.8,
        color=PALETTE["crimson"],
        fontweight="bold",
    )
    ax1.annotate(
        f"90/10 Optimum\n(θ*={theta_star*100:.1f}% -> {med.max():.2f}×)",
        xy=(theta_star * 100.0, med.max()),
        xytext=(19.5, med.max() + 0.7),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.2),
        fontsize=9.0,
        color=PALETTE["teal"],
        fontweight="bold",
    )
    ax1.annotate(
        "Scraper Distillation\nCollapse (>40% Open)",
        xy=(40.0, 0.1),
        xytext=(44.0, 2.2),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
        fontsize=8.8,
        color=PALETTE["crimson"],
        fontweight="bold",
    )

    ax1.set_xlabel("Two-Tier Public Surface Exposure Ratio θ (%)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("10-Year Wealth Multiple (×)", fontsize=11, fontweight="bold", color=PALETTE["blue"])
    ax1.set_ylim(-0.2, max(p90) * 1.15)
    ax1.set_xlim(-2, 88)

    ax2 = ax1.twinx()
    ax2.plot(x, ruin, color=PALETTE["crimson"], linestyle=":", marker="s", linewidth=2.0, markersize=5, label="Ruin Probability % (right)")
    ax2.set_ylabel("Ruin Probability (%)", fontsize=11, fontweight="bold", color=PALETTE["crimson"])
    ax2.set_ylim(-5, 112)
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="center right",
        bbox_to_anchor=(0.985, 0.62),
        fontsize=8.6,
        frameon=True,
        framealpha=0.95,
    )
    ax1.set_title("The 90/10 Two-Tier Split Theorem: Visibility vs. Scraper Distillation", fontsize=12.5, fontweight="bold", pad=12)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_kelly_and_stress(w_star: np.ndarray, df_stress: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})

    ax = axes[0]
    labels = ["A1: Physical\n(P)", "A2: Liability\n(L)", "A3: Feedback\n(F)", "A4: Private\nKnow. (K)", "A5: Distrib.\n(D)", "A6: Relational\n(R)"]
    vals = w_star * 100.0
    colors = [PALETTE["slate"], PALETTE["purple"], PALETTE["teal"], PALETTE["blue"], PALETTE["amber"], PALETTE["navy"]]
    bars = ax.barh(labels, vals, color=colors, edgecolor="#1E293B", linewidth=0.7)
    ax.invert_yaxis()
    ax.set_xlim(0, 48)
    ax.set_xlabel("Optimal Reinvestment Share (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("A. Kelly-Optimal Fixed Portfolio (W0 = 1.0)", fontsize=11.5, fontweight="bold", pad=10)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.8, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold")

    ax2 = axes[1]
    short_names = [
        "Creator Triad\n(K+F+D+R)",
        "Regulated Triad\n(K+F+L+R)",
        "Kelly-Optimal\n(u*, θ*)",
        "Two-Stage\n(-> P Lock-in)",
        "Mega-Cap\nBaron (P+D)",
    ]
    sub = df_stress.iloc[1:6].reset_index(drop=True)
    x = np.arange(len(short_names))
    width = 0.19
    regimes = [
        ("baseline_Mult", "Baseline", PALETTE["blue"]),
        ("hyper_slop_Mult", "Hyper-Slop", PALETTE["crimson"]),
        ("deregulation_Mult", "Deregulation", PALETTE["amber"]),
        ("extreme_compute_Mult", "Extreme Compute", PALETTE["teal"]),
    ]
    for i, (col, lbl, col_hex) in enumerate(regimes):
        ax2.bar(x + (i - 1.5) * width, sub[col].values, width=width, label=lbl, color=col_hex, edgecolor="#1E293B", linewidth=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.8)
    ax2.set_ylabel("10-Year Median Wealth Multiple (×)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Macro Regime Stress Test Across Top Strategies", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(fontsize=8.5, loc="upper left", frameon=True, framealpha=0.94)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4_purity_phase_space(df_10yr: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=300)

    purities = df_10yr["End_Purity"].values
    mults = df_10yr["Median_Mult"].values

    for idx, row in df_10yr.iterrows():
        color = PALETTE["teal"] if row["Median_Mult"] >= 3.0 else (PALETTE["slate"] if idx == 0 else PALETTE["crimson"])
        size = 130 if row["Median_Mult"] >= 3.0 else 85
        ax.scatter(row["End_Purity"], row["Median_Mult"], s=size, color=color, edgecolor="#0F172A", linewidth=0.9, zorder=4)

    annotations = {
        0: ("0. Cognitive Worker (0.71×)", (0.48, 1.15)),
        1: ("1. Echo Chamber (K Only)", (0.04, 0.045)),
        2: ("2. Data Graveyard (F Only)", (0.64, 0.045)),
        6: ("6. Open-Source R&D", (0.16, 0.085)),
        7: ("7. Silent Hermit (θ=0%)", (0.63, 0.34)),
        8: ("8. Creator Triad (3.50×)", (0.63, 3.1)),
        9: ("9. Regulated Triad (6.26×)", (0.59, 5.7)),
        10: ("10. Kelly-Optimal (6.33×)", (0.60, 8.6)),
        11: ("11. Two-Stage (4.53× @10y)", (0.57, 4.3)),
        12: ("12. Mega-Cap Baron (14.6×)", (0.66, 14.5)),
    }
    for idx, (lbl, pos) in annotations.items():
        ax.annotate(
            lbl,
            xy=(purities[idx], mults[idx]),
            xytext=pos,
            arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8),
            fontsize=8.4,
            fontweight="bold" if mults[idx] >= 3.0 else "normal",
        )

    ax.set_yscale("log")
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(0.012, 24.0)
    ax.axhline(1.0, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax.axvline(0.80, color=PALETTE["teal"], linestyle=":", linewidth=1.1, alpha=0.8)
    ax.text(0.815, 0.90, "High-Purity\nZone (ρ > 0.80)", fontsize=8.6, color=PALETTE["teal"], fontweight="bold")
    ax.set_xlabel("Terminal Signal Purity ρ_T = K+ / (K+ + 1.65 K-)", fontsize=11, fontweight="bold")
    ax.set_ylabel("10-Year Median Wealth Multiple (log scale)", fontsize=11, fontweight="bold")
    ax.set_title("Phase Space: Signal Purity vs. Capital Compounding (Why Purity Alone Is Insufficient)", fontsize=12, fontweight="bold", pad=11)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
