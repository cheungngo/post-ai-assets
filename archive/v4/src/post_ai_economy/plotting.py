"""Publication-grade 300-DPI visualization suite for Post-AI Economy v4.0."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "ink": "#182026",
    "slate": "#4B5563",
    "teal": "#0F766E",
    "cobalt": "#1D4ED8",
    "amber": "#B45309",
    "crimson": "#B91C1C",
    "emerald": "#047857",
    "violet": "#6D28D9",
    "grid": "#E5E7EB",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.65, color=PALETTE["grid"])
    ax.tick_params(colors=PALETTE["ink"], labelsize=9.5)


def generate_v4_figures(
    paths_10: Dict[str, np.ndarray],
    paths_15: Dict[str, np.ndarray],
    df_theta_fixed: pd.DataFrame,
    df_theta_reopt: pd.DataFrame,
    theta_summary: Dict[str, Any],
    df_models: pd.DataFrame,
    df_ablations: pd.DataFrame,
    df_sensitivity: pd.DataFrame,
    df_stress16: pd.DataFrame,
    df_mes: pd.DataFrame,
    df_conv: pd.DataFrame,
    accounting_ledger: Dict[str, float],
    df_industries: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Generate all 8 publication-grade 300-DPI figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})

    # --- Fig 1: Controlled Suite A 10-yr & Horizon-Matched 15-yr Trajectories ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    plot_specs_10 = [
        ("A10. Fixed Kelly (40q-optimized)", PALETTE["cobalt"], "-", "Fixed Kelly (40q)"),
        ("A9. Regulated/Clinical Triad (K + F + L + R)", PALETTE["teal"], "-", "Regulated Triad"),
        ("A8. Creator Triad (K + F + D + R)", PALETTE["amber"], "--", "Creator Triad"),
        ("A0. Equal-Weight Naive (1/6 each, theta=10%)", PALETTE["slate"], ":", "Equal-Weight (1/6)"),
        ("A7. Silent Hermit Vault (K + F, theta=0%)", PALETTE["crimson"], "-.", "Silent Hermit (0%)"),
    ]
    q10 = np.arange(41) / 4.0
    for key, color, ls, label in plot_specs_10:
        if key in paths_10:
            p = paths_10[key]
            med = np.median(p, axis=0)
            p10, p90 = np.percentile(p, [10, 90], axis=0)
            axes[0].plot(q10, med, color=color, ls=ls, lw=2.2, label=f"{label} ({med[-1]:.2f}x)")
            if "Kelly" in label or "Regulated" in label:
                axes[0].fill_between(q10, p10, p90, color=color, alpha=0.12)
    axes[0].set_title("A. 10-Year Controlled Strategy Trajectories (Suite A, Explicit Cash-Flow)", fontsize=10.5)
    axes[0].set_xlabel("Years")
    axes[0].set_ylabel("Enterprise Value Multiplier (V_t / V_0)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(axes[0])

    plot_specs_15 = [
        ("A11. Fixed Kelly (60q-optimized)", PALETTE["cobalt"], "-", "Fixed Kelly (60q-opt)"),
        ("A13. Optimized Two-Stage (60q-optimized)", PALETTE["emerald"], "-", "Optimized Two-Stage (60q)"),
        ("A12. Hardcoded Two-Stage (v3 rule)", PALETTE["amber"], "--", "Hardcoded Two-Stage (v3)"),
        ("A10. Fixed Kelly (40q-optimized)", PALETTE["violet"], ":", "Fixed Kelly (40q-opt)"),
        ("A9. Regulated/Clinical Triad (K + F + L + R)", PALETTE["teal"], "-.", "Regulated Triad"),
    ]
    q15 = np.arange(61) / 4.0
    for key, color, ls, label in plot_specs_15:
        if key in paths_15:
            p = paths_15[key]
            med = np.median(p, axis=0)
            p10, p90 = np.percentile(p, [10, 90], axis=0)
            axes[1].plot(q15, med, color=color, ls=ls, lw=2.2, label=f"{label} ({med[-1]:.2f}x)")
            if "Optimized Two-Stage" in label or "60q-opt" in label:
                axes[1].fill_between(q15, p10, p90, color=color, alpha=0.11)
    axes[1].set_title("B. 15-Year Horizon-Matched Comparison (P10–P90 Bands)", fontsize=10.5)
    axes[1].set_xlabel("Years")
    axes[1].set_ylabel("Enterprise Value Multiplier (V_t / V_0)")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_wealth_trajectories_v4_10yr_15yr.png", dpi=300)
    plt.close(fig)

    # --- Fig 2: Fine Openness Trade-Off (Fixed vs Reoptimized + Near-Optimal Interval) ---
    fig, ax1 = plt.subplots(figsize=(9.5, 5.0), dpi=300)
    lo5, hi5 = theta_summary["near_optimal_5pct_interval"]
    ax1.axvspan(lo5, hi5, color=PALETTE["teal"], alpha=0.12, label=f"Near-Optimal 5% CE Band ({lo5:.1f}%–{hi5:.1f}%)")
    ax1.plot(df_theta_fixed["Theta_Public_Pct"], df_theta_fixed["CE_Mult"], color=PALETTE["cobalt"], lw=2.4, label="Fixed-Weight CE Multiplier J(θ, u*)")
    ax1.plot(df_theta_reopt["Theta_Public_Pct"], df_theta_reopt["Reopt_CE_Mult"], color=PALETTE["emerald"], lw=2.2, marker="o", ms=5, ls="--", label="Reoptimized Profile J*(θ) = max_u J(θ, u)")
    ax1.axvline(theta_summary["peak_theta_pct"], color=PALETTE["ink"], ls=":", lw=1.3, label=f"Peak θ* = {theta_summary['peak_theta_pct']:.1f}%")
    ax1.set_xlabel("Public Disclosure Ratio θ (%)")
    ax1.set_ylabel("10-Year Certainty-Equivalent Multiplier (CE)", color=PALETTE["ink"])
    ax1.set_title("Public Proof–Private Knowledge Trade-Off: Fixed vs. Reoptimized Openness Profiles", fontsize=11)
    _style_ax(ax1)
    ax2 = ax1.twinx()
    ax2.plot(df_theta_fixed["Theta_Public_Pct"], df_theta_fixed["Bankruptcy_Prob_%"], color=PALETTE["crimson"], lw=1.6, ls="-.", alpha=0.85, label="Bankruptcy Probability (%)")
    ax2.set_ylabel("Absorbing Bankruptcy Probability (%)", color=PALETTE["crimson"])
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_openness_tradeoff_fixed_vs_reopt.png", dpi=300)
    plt.close(fig)

    # --- Fig 3: Competing Structural Models (A/B/C) & 10-Mechanism Ablations ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)
    asset_cols = ["w_P_%", "w_L_%", "w_F_%", "w_K_%", "w_D_%", "w_R_%"]
    asset_names = ["P", "L", "F", "K", "D", "R"]
    x = np.arange(len(df_models))
    bottom = np.zeros(len(df_models))
    colors = [PALETTE["slate"], PALETTE["violet"], PALETTE["teal"], PALETTE["cobalt"], PALETTE["amber"], PALETTE["emerald"]]
    for col, aname, c in zip(asset_cols, asset_names, colors):
        vals = df_models[col].values
        axes[0].bar(x, vals, bottom=bottom, color=c, width=0.52, label=aname)
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Model A\n(Canonical)", "Model B\n(Conservative)", "Model C\n(Calibrated)"])
    axes[0].set_ylabel("Optimal Kelly Weight (%)")
    axes[0].set_title("A. Optimal Allocation Across Competing Structural Models", fontsize=10.5)
    axes[0].legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.5)
    _style_ax(axes[0])

    ab_sub = df_ablations[df_ablations["Ablation"] != "Full v4.0 Baseline"].sort_values("Delta_Log_W")
    y_pos = np.arange(len(ab_sub))
    bar_colors = [PALETTE["crimson"] if v < 0 else PALETTE["teal"] for v in ab_sub["Delta_Log_W"]]
    axes[1].barh(y_pos, ab_sub["Delta_Log_W"], color=bar_colors, height=0.65)
    axes[1].axvline(0.0, color=PALETTE["ink"], lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(ab_sub["Ablation"], fontsize=8.5)
    axes[1].set_xlabel("Δ Expected Log-Wealth vs. Full v4.0 Baseline")
    axes[1].set_title("B. Counterfactual Mechanism Ablations (10-Yr Kelly Policy)", fontsize=10.5)
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_model_families_and_ablations.png", dpi=300)
    plt.close(fig)

    # --- Fig 4: Global Sensitivity Analysis (LHS Spearman & OAT Tornado) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)
    ds = df_sensitivity.sort_values("Abs_Spearman_Rho", ascending=True)
    y = np.arange(len(ds))
    c_rho = [PALETTE["teal"] if r >= 0 else PALETTE["crimson"] for r in ds["Spearman_Rho"]]
    axes[0].barh(y, ds["Spearman_Rho"], color=c_rho, height=0.65)
    axes[0].axvline(0.0, color=PALETTE["ink"], lw=1.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ds["Parameter"], fontsize=9)
    axes[0].set_xlabel("Spearman Rank Correlation with Expected Log-Wealth")
    axes[0].set_title("A. Latin Hypercube Global Sensitivity Ranking", fontsize=10.5)
    _style_ax(axes[0])

    base_lw = float(ds["Base_LogW"].iloc[0])
    axes[1].barh(y, ds["OAT_High_LogW"] - base_lw, left=base_lw, color=PALETTE["cobalt"], alpha=0.8, height=0.42, label="High Parameter Value")
    axes[1].barh(y - 0.22, ds["OAT_Low_LogW"] - base_lw, left=base_lw, color=PALETTE["amber"], alpha=0.8, height=0.42, label="Low Parameter Value")
    axes[1].axvline(base_lw, color=PALETTE["ink"], lw=1.2, ls="--")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(ds["Parameter"], fontsize=9)
    axes[1].set_xlabel("Expected Terminal Log-Wealth (10-Yr)")
    axes[1].set_title("B. One-at-a-Time (OAT) Tornado Diagram", fontsize=10.5)
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_global_sensitivity_tornado.png", dpi=300)
    plt.close(fig)

    # --- Fig 5: 16-Regime Stress Matrix + Markov Switching ---
    ce_cols = [c for c in df_stress16.columns if c.endswith("_CE")]
    mat = df_stress16[ce_cols].values.astype(float)
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
    ax.set_yticks(np.arange(len(df_stress16)))
    ax.set_yticklabels(df_stress16["Regime"], fontsize=8.5)
    ax.set_xticks(np.arange(len(ce_cols)))
    ax.set_xticklabels([c.replace("_CE", "") for c in ce_cols], fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "white" if val > np.nanmedian(mat) * 1.15 else PALETTE["ink"]
            ax.text(j, i, f"{val:.2f}x", ha="center", va="center", color=txt_c, fontsize=8)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("10-Year Certainty-Equivalent Multiplier (CE)")
    ax.set_title("16-Regime Stress Matrix & Markov Regime Switching (CE Multiplier)", fontsize=11)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig5_regime_stress_matrix_16.png", dpi=300)
    plt.close(fig)

    # --- Fig 6: MES Sensitivity (15-Yr Horizon-Matched Fixed vs Optimized Two-Stage) ---
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    labels = [f"{r.MES_Mode}\n({r.MES_Transition})" for r in df_mes.itertuples()]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, df_mes["Fixed60_CE"], width=w, color=PALETTE["cobalt"], label="Fixed Kelly (60q-opt) CE")
    ax.bar(x + w / 2, df_mes["TwoStage_CE"], width=w, color=PALETTE["emerald"], label="Optimized Two-Stage (60q) CE")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("15-Year Certainty-Equivalent Multiplier")
    ax.set_title("15-Year Scale Transition: Horizon-Matched Fixed vs. Optimized Two-Stage Across MES Modes", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig6_stage_transition_and_mes.png", dpi=300)
    plt.close(fig)

    # --- Fig 7: Monte Carlo Convergence & Accounting Cash-Flow Waterfall ---
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=300)
    axes[0].plot(df_conv["N_mc"], df_conv["Median_Mult"], marker="o", color=PALETTE["cobalt"], lw=2.0, label="Median Multiplier")
    axes[0].fill_between(df_conv["N_mc"], df_conv["Median_CI95_Low"], df_conv["Median_CI95_High"], color=PALETTE["cobalt"], alpha=0.18, label="95% Bootstrap CI")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Monte Carlo Trajectories (N, log scale)")
    axes[0].set_ylabel("10-Year Median Multiplier")
    axes[0].set_title("A. Monte Carlo Convergence & 95% Bootstrap CI", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_ax(axes[0])

    wf_labels = ["Init Cash", "+Revenue", "-Opex", "-Reinvest", "-Shocks", "Final Cash", "+Asset Val", "Final EV"]
    wf_vals = [
        accounting_ledger["Initial_Cash"],
        accounting_ledger["Cum_Revenue_Median"],
        -accounting_ledger["Cum_Opex_Median"],
        -accounting_ledger["Cum_Reinvest_Median"],
        -accounting_ledger["Cum_Shock_Median"],
        accounting_ledger["Final_Cash_Median"],
        accounting_ledger["Final_Asset_Value_Median"],
        accounting_ledger["Final_EV_Median"],
    ]
    wf_colors = [
        PALETTE["slate"], PALETTE["teal"], PALETTE["crimson"], PALETTE["amber"],
        PALETTE["crimson"], PALETTE["cobalt"], PALETTE["emerald"], PALETTE["ink"],
    ]
    axes[1].bar(np.arange(len(wf_labels)), wf_vals, color=wf_colors, width=0.6)
    axes[1].axhline(0.0, color=PALETTE["ink"], lw=0.9)
    axes[1].set_xticks(np.arange(len(wf_labels)))
    axes[1].set_xticklabels(wf_labels, rotation=25, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Normalized Capital Units (W0 = 1.0)")
    axes[1].set_title("B. 10-Year Explicit Cash-Flow & Valuation Breakdown (Kelly 40q)", fontsize=10.5)
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig7_mc_convergence_and_accounting.png", dpi=300)
    plt.close(fig)

    # --- Fig 8: Industry-Specific Calibrations ---
    fig, ax = plt.subplots(figsize=(10.2, 5.0), dpi=300)
    x = np.arange(len(df_industries))
    bottom = np.zeros(len(df_industries))
    for col, aname, c in zip(asset_cols, asset_names, colors):
        vals = df_industries[col].values
        ax.bar(x, vals, bottom=bottom, color=c, width=0.55, label=aname)
        bottom += vals
    for idx, row in df_industries.iterrows():
        ax.text(idx, 102.5, f"θ*={row['theta_star_%']:.1f}%\nCE={row['CE_Mult']:.2f}x", ha="center", va="bottom", fontsize=8.5, color=PALETTE["ink"])
    ax.set_ylim(0, 118)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n").title() for s in df_industries["Industry"]], fontsize=9)
    ax.set_ylabel("Optimal Kelly Weight (%)")
    ax.set_title("Sector-Specific Optimal Allocations & Public Disclosure Ratios (Model C Calibrated)", fontsize=10.5)
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig8_industry_calibrations.png", dpi=300)
    plt.close(fig)
