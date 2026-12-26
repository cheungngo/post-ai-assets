"""12-Figure Publication-Grade 300-DPI Visualization Suite for Post-AI Economy v5.0."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "ink": "#111827",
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
    ax.tick_params(colors=PALETTE["ink"], labelsize=9.0)


def generate_v5_figures(
    paths_10: Dict[str, np.ndarray],
    paths_15: Dict[str, np.ndarray],
    surv_15: Dict[str, np.ndarray],
    df_10yr: pd.DataFrame,
    df_15yr: pd.DataFrame,
    df_theta_fixed: pd.DataFrame,
    df_theta_reopt: pd.DataFrame,
    theta_summary: Dict[str, Any],
    df_models: pd.DataFrame,
    df_ablations: pd.DataFrame,
    df_sobol: pd.DataFrame,
    df_sensitivity: pd.DataFrame,
    df_stress16: pd.DataFrame,
    df_mes: pd.DataFrame,
    df_stage_grid: pd.DataFrame,
    df_conv: pd.DataFrame,
    accounting_ledger: Dict[str, float],
    df_comp: pd.DataFrame,
    comp_paths: Dict[str, Dict[str, np.ndarray]],
    df_opt_bench: pd.DataFrame,
    df_calib: pd.DataFrame,
    df_industries: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Generate all 12 publication-grade 300-DPI figures for v5.0."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})

    # 1. Wealth Fan Trajectories (10yr & 15yr)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)
    specs_10 = [
        ("A10. Fixed Kelly (40q-optimized)", PALETTE["cobalt"], "-", "Fixed Kelly (40q)"),
        ("A9. Regulated/Clinical Triad (K + F + L + R)", PALETTE["teal"], "-", "Regulated Triad"),
        ("A8. Creator Triad (K + F + D + R)", PALETTE["amber"], "--", "Creator Triad"),
        ("A0. Equal-Weight Naive (1/6 each, theta=10%)", PALETTE["slate"], ":", "Equal-Weight (1/6)"),
        ("A7. Silent Hermit Vault (K + F, theta=0%)", PALETTE["crimson"], "-.", "Silent Hermit (0%)"),
    ]
    q10 = np.arange(41) / 4.0
    for key, col, ls, lbl in specs_10:
        if key in paths_10:
            p = paths_10[key]
            med = np.median(p, axis=0)
            p10, p90 = np.percentile(p, [10, 90], axis=0)
            axes[0].plot(q10, med, color=col, ls=ls, lw=2.2, label=f"{lbl} ({med[-1]:.2f}x)")
            if "Kelly" in lbl or "Regulated" in lbl:
                axes[0].fill_between(q10, p10, p90, color=col, alpha=0.12)
    axes[0].set_title("A. 10-Year Controlled Fan Trajectories (Suite A)", fontsize=10.5)
    axes[0].set_xlabel("Years")
    axes[0].set_ylabel("Enterprise Value Multiplier (V_t / V_0)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(axes[0])

    specs_15 = [
        ("A13. Optimized Two-Stage (60q-optimized)", PALETTE["emerald"], "-", "Optimized Two-Stage (60q)"),
        ("A11. Fixed Kelly (60q-optimized)", PALETTE["cobalt"], "-", "Fixed Kelly (60q-opt)"),
        ("A12. Hardcoded Two-Stage (v3 rule)", PALETTE["amber"], "--", "Hardcoded Two-Stage (v3)"),
        ("A9. Regulated/Clinical Triad (K + F + L + R)", PALETTE["teal"], "-.", "Regulated Triad"),
    ]
    q15 = np.arange(61) / 4.0
    for key, col, ls, lbl in specs_15:
        if key in paths_15:
            p = paths_15[key]
            med = np.median(p, axis=0)
            p10, p90 = np.percentile(p, [10, 90], axis=0)
            axes[1].plot(q15, med, color=col, ls=ls, lw=2.2, label=f"{lbl} ({med[-1]:.1f}x)")
            if "Optimized" in lbl or "60q-opt" in lbl:
                axes[1].fill_between(q15, p10, p90, color=col, alpha=0.12)
    axes[1].set_title("B. 15-Year Horizon-Matched Fan Trajectories", fontsize=10.5)
    axes[1].set_xlabel("Years")
    axes[1].set_ylabel("Enterprise Value Multiplier (V_t / V_0)")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig01_wealth_fan_trajectories_10yr_15yr.png", dpi=300)
    plt.close(fig)

    # 2. Kaplan-Meier Survival Curves (15yr)
    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=300)
    surv_specs = [
        ("A13. Optimized Two-Stage (60q-optimized)", PALETTE["emerald"], "-", "Optimized Two-Stage"),
        ("A11. Fixed Kelly (60q-optimized)", PALETTE["cobalt"], "--", "Fixed Kelly (60q)"),
        ("A8. Creator Triad (K + F + D + R)", PALETTE["amber"], "-", "Creator Triad"),
        ("A0. Equal-Weight Naive (1/6 each, theta=10%)", PALETTE["slate"], "-.", "Equal-Weight (1/6)"),
        ("A7. Silent Hermit Vault (K + F, theta=0%)", PALETTE["violet"], ":", "Silent Hermit (0%)"),
        ("A6. Open-Source R&D (44% K + 44% F, theta=85%)", PALETTE["crimson"], "-", "Open-Source (85%)"),
    ]
    for key, col, ls, lbl in surv_specs:
        if key in surv_15:
            ax.plot(q15, 100.0 * surv_15[key], color=col, ls=ls, lw=2.2, label=lbl)
    ax.set_ylim(-2, 104)
    ax.set_xlabel("Years")
    ax.set_ylabel("Enterprise Survival Rate (% Non-Bankrupt)")
    ax.set_title("Kaplan-Meier Survival Curves Under Absorbing Cash-Flow Bankruptcy (15-Year Horizon)", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig02_survival_curves_kaplan_meier.png", dpi=300)
    plt.close(fig)

    # 3. 201-Point Openness Trade-off
    fig, ax1 = plt.subplots(figsize=(9.6, 5.0), dpi=300)
    lo5, hi5 = theta_summary["near_optimal_5pct_interval"]
    ax1.axvspan(lo5, hi5, color=PALETTE["teal"], alpha=0.14, label=f"5% Near-Optimal CE Band ({lo5:.1f}%–{hi5:.1f}%)")
    ax1.plot(df_theta_fixed["Theta_Public_Pct"], df_theta_fixed["CE_Mult"], color=PALETTE["cobalt"], lw=2.3, label="201-Pt Fixed-Weight J(θ, u*)")
    ax1.plot(df_theta_reopt["Theta_Public_Pct"], df_theta_reopt["Reopt_CE_Mult"], color=PALETTE["emerald"], lw=2.1, marker="o", ms=4.5, ls="--", label="Reoptimized Profile J*(θ)")
    ax1.axvline(theta_summary["peak_theta_pct"], color=PALETTE["ink"], ls=":", lw=1.2, label=f"Peak θ* = {theta_summary['peak_theta_pct']:.1f}%")
    ax1.set_xlim(0, 80)
    ax1.set_xlabel("Public Disclosure Ratio θ (%)")
    ax1.set_ylabel("10-Year Certainty-Equivalent Multiplier (CE)")
    ax1.set_title("201-Point Public Disclosure Surface: Fixed vs. Reoptimized Openness Profiles", fontsize=10.5)
    _style_ax(ax1)
    ax2 = ax1.twinx()
    ax2.plot(df_theta_fixed["Theta_Public_Pct"], df_theta_fixed["Bankruptcy_Prob_%"], color=PALETTE["crimson"], lw=1.6, ls="-.", alpha=0.85, label="Bankruptcy Prob (%)")
    ax2.set_ylabel("Absorbing Bankruptcy Probability (%)", color=PALETTE["crimson"])
    ax2.spines["top"].set_visible(False)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig03_openness_201pt_fixed_vs_reopt.png", dpi=300)
    plt.close(fig)

    # 4. 4 Competing Structural Models (A/B/C/D) & 10 Ablations
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)
    asset_cols = ["w_P_%", "w_L_%", "w_F_%", "w_K_%", "w_D_%", "w_R_%"]
    asset_names = ["P", "L", "F", "K", "D", "R"]
    colors = [PALETTE["slate"], PALETTE["violet"], PALETTE["teal"], PALETTE["cobalt"], PALETTE["amber"], PALETTE["emerald"]]
    x = np.arange(len(df_models))
    bottom = np.zeros(len(df_models))
    for col, aname, c in zip(asset_cols, asset_names, colors):
        vals = df_models[col].values
        axes[0].bar(x, vals, bottom=bottom, color=c, width=0.54, label=aname)
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Model A\n(Canonical)", "Model B\n(Conserv.)", "Model C\n(Calib.)", "Model D\n(Decomp.)"], fontsize=8.5)
    axes[0].set_ylabel("Optimal Kelly Weight (%)")
    axes[0].set_title("A. Invariance Across 4 Competing Structural Models", fontsize=10.5)
    axes[0].legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.5)
    _style_ax(axes[0])

    ab_sub = df_ablations[df_ablations["Ablation"] != "Full v5.0 Baseline"].sort_values("Delta_Log_W")
    y_pos = np.arange(len(ab_sub))
    bcols = [PALETTE["crimson"] if v < 0 else PALETTE["teal"] for v in ab_sub["Delta_Log_W"]]
    axes[1].barh(y_pos, ab_sub["Delta_Log_W"], color=bcols, height=0.65)
    axes[1].axvline(0.0, color=PALETTE["ink"], lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(ab_sub["Ablation"], fontsize=8.5)
    axes[1].set_xlabel("Δ Expected Log-Wealth vs. Full v5.0 Baseline")
    axes[1].set_title("B. 10-Mechanism Counterfactual Ablation Suite", fontsize=10.5)
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig04_structural_models_and_ablations.png", dpi=300)
    plt.close(fig)

    # 5. Sobol First/Total Sensitivity + OAT Tornado
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)
    dsob = df_sobol.sort_values("Sobol_Total_Order_STi", ascending=True)
    ys = np.arange(len(dsob))
    axes[0].barh(ys + 0.17, dsob["Sobol_Total_Order_STi"], height=0.34, color=PALETTE["cobalt"], label="Total-Order S_Ti")
    axes[0].barh(ys - 0.17, dsob["Sobol_First_Order_Si"], height=0.34, color=PALETTE["teal"], label="First-Order S_i")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(dsob["Parameter"], fontsize=9)
    axes[0].set_xlabel("Variance Share of 10-Year Expected Log-Wealth")
    axes[0].set_title("A. Variance-Based Sobol Global Sensitivity Indices", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    _style_ax(axes[0])

    ds = df_sensitivity.sort_values("OAT_Swing_LogW", ascending=True)
    yt = np.arange(len(ds))
    base_lw = float(ds["Base_LogW"].iloc[0])
    axes[1].barh(yt + 0.16, ds["OAT_High_LogW"] - base_lw, left=base_lw, color=PALETTE["emerald"], height=0.32, label="High Parameter Bound")
    axes[1].barh(yt - 0.16, ds["OAT_Low_LogW"] - base_lw, left=base_lw, color=PALETTE["amber"], height=0.32, label="Low Parameter Bound")
    axes[1].axvline(base_lw, color=PALETTE["ink"], lw=1.1, ls="--")
    axes[1].set_yticks(yt)
    axes[1].set_yticklabels(ds["Parameter"], fontsize=9)
    axes[1].set_xlabel("Expected Terminal Log-Wealth")
    axes[1].set_title("B. One-at-a-Time (OAT) Tornado Swing", fontsize=10.5)
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig05_sobol_and_lhs_sensitivity.png", dpi=300)
    plt.close(fig)

    # 6. 16-Regime + Markov Stress Matrix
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
            tc = "white" if val > np.nanmedian(mat) * 1.25 else PALETTE["ink"]
            ax.text(j, i, f"{val:.2f}x", ha="center", va="center", color=tc, fontsize=8)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("10-Year Certainty-Equivalent Multiplier (CE)")
    ax.set_title("17-Environment Stress Matrix (16 Shocks + Markov Switching)", fontsize=11)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig06_regime_stress_matrix_17.png", dpi=300)
    plt.close(fig)

    # 7. 2D Stage-Transition Heatmap & 8-Mode MES Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=300)
    piv = df_stage_grid.pivot(index="Switch_Threshold_M", columns="Stage2_Physical_Pct", values="CE_Mult_15yr")
    im2 = axes[0].imshow(piv.values, cmap="viridis", aspect="auto")
    axes[0].set_yticks(np.arange(len(piv.index)))
    axes[0].set_yticklabels([f"M={m:.0f}" for m in piv.index], fontsize=9)
    axes[0].set_xticks(np.arange(len(piv.columns)))
    axes[0].set_xticklabels([f"{p:.0f}%" for p in piv.columns], fontsize=9)
    axes[0].set_xlabel("Stage-2 Physical Infrastructure Allocation u_P (%)")
    axes[0].set_ylabel("Switching Threshold M (x V_0)")
    axes[0].set_title("A. 15-Year Two-Stage Response Surface (CE Mult)", fontsize=10.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            axes[0].text(j, i, f"{piv.values[i, j]:.0f}x", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im2, ax=axes[0], shrink=0.85)

    lbls = [f"{r.MES_Mode[:3]}\n{r.MES_Transition}" for r in df_mes.itertuples()]
    xm = np.arange(len(lbls))
    axes[1].bar(xm - 0.18, df_mes["Fixed60_CE"], width=0.36, color=PALETTE["cobalt"], label="Fixed Kelly (60q)")
    axes[1].bar(xm + 0.18, df_mes["TwoStage_CE"], width=0.36, color=PALETTE["emerald"], label="Opt. Two-Stage (60q)")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(lbls, fontsize=8)
    axes[1].set_ylabel("15-Year CE Multiplier")
    axes[1].set_title("B. Robustness Across All 8 MES Modes & Transitions", fontsize=10.5)
    axes[1].legend(frameon=False, fontsize=8.5)
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig07_stage_transition_heatmap_and_mes.png", dpi=300)
    plt.close(fig)

    # 8. Monte Carlo Convergence (N=50,000) & Accounting Waterfall
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)
    axes[0].plot(df_conv["N_mc"], df_conv["Median_Mult"], marker="o", color=PALETTE["cobalt"], lw=2.0, label="Median Multiplier")
    axes[0].fill_between(df_conv["N_mc"], df_conv["Median_CI95_Low"], df_conv["Median_CI95_High"], color=PALETTE["cobalt"], alpha=0.18, label="95% Bootstrap CI")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Monte Carlo Trajectories (N, up to 50,000)")
    axes[0].set_ylabel("10-Year Median Multiplier")
    axes[0].set_title("A. Monte Carlo Convergence & 95% Bootstrap Precision", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_ax(axes[0])

    wf_labels = ["Init Cash", "+Revenue", "-Opex", "-Reinvest", "-Shocks", "Final Cash", "+Assets", "Final EV"]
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
    wf_cols = [PALETTE["slate"], PALETTE["teal"], PALETTE["crimson"], PALETTE["amber"], PALETTE["crimson"], PALETTE["cobalt"], PALETTE["emerald"], PALETTE["ink"]]
    axes[1].bar(np.arange(len(wf_labels)), wf_vals, color=wf_cols, width=0.6)
    axes[1].axhline(0.0, color=PALETTE["ink"], lw=0.9)
    axes[1].set_xticks(np.arange(len(wf_labels)))
    axes[1].set_xticklabels(wf_labels, rotation=25, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Normalized Capital Units (W0 = 1.0)")
    axes[1].set_title("B. Explicit Cash-Flow & Enterprise Value Waterfall", fontsize=10.5)
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig08_mc_convergence_50k_and_waterfall.png", dpi=300)
    plt.close(fig)

    # 9. Multi-Agent Competitive Economy (HHI/Gini + Crowding vs Defectors)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)
    qc = np.arange(len(comp_paths["Heterogeneous_Ecology"]["gini"])) / 4.0
    axes[0].plot(qc, comp_paths["Heterogeneous_Ecology"]["gini"], color=PALETTE["cobalt"], lw=2.2, label="Heterogeneous Market Gini")
    axes[0].plot(qc, comp_paths["Heterogeneous_Ecology"]["hhi"], color=PALETTE["teal"], lw=2.0, ls="--", label="Heterogeneous Market HHI")
    axes[0].plot(qc, comp_paths["All_Kelly_Crowding"]["gini"], color=PALETTE["amber"], lw=2.0, ls=":", label="All-Kelly Crowding Gini")
    axes[0].plot(qc, comp_paths["Crowded_Market_With_Defectors"]["gini"], color=PALETTE["emerald"], lw=2.0, ls="-.", label="Crowded + Defectors Gini")
    axes[0].set_xlabel("Years")
    axes[0].set_ylabel("Concentration / Inequality Index [0, 1]")
    axes[0].set_title("A. Endogenous Market Concentration & Inequality (M=24 Firms)", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_ax(axes[0])

    # Bar comparison of CE multipliers across competitive ecologies
    sub_e3 = df_comp[df_comp["Ecology"] == "Crowded_Market_With_Defectors"]
    sub_e2 = df_comp[df_comp["Ecology"] == "All_Kelly_Crowding"]
    sub_e1 = df_comp[(df_comp["Ecology"] == "Heterogeneous_Ecology") & (df_comp["Group"].isin(["6_FixedKelly", "7_OptTwoStage", "5_RegulatedTriad"]))]
    bar_names = (
        [f"Hetero: {g.split('_')[1]}" for g in sub_e1["Group"]]
        + ["All-Kelly\n(24 Clones)"]
        + [f"Defector Mkt:\n{g.split('_', 1)[1].replace('_', ' ')}" for g in sub_e3["Group"]]
    )
    bar_ces = list(sub_e1["CE_Mult"]) + list(sub_e2["CE_Mult"]) + list(sub_e3["CE_Mult"])
    b_c = [PALETTE["cobalt"]] * len(sub_e1) + [PALETTE["crimson"]] + [PALETTE["amber"], PALETTE["teal"], PALETTE["emerald"]]
    xb = np.arange(len(bar_names))
    axes[1].bar(xb, bar_ces, color=b_c[:len(xb)], width=0.58)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(bar_names, rotation=22, ha="right", fontsize=8)
    axes[1].set_ylabel("15-Year Competitive CE Multiplier")
    axes[1].set_title("B. Strategic Crowding Erosion & Contrarian Defector Advantage", fontsize=10.5)
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig09_multi_agent_competition_crowding.png", dpi=300)
    plt.close(fig)

    # 10. 6-Algorithm Optimizer Benchmark & Risk-Return Frontier
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=300)
    yo = np.arange(len(df_opt_bench))
    axes[0].barh(yo, df_opt_bench["Test_10k_CE_Mult"], color=PALETTE["cobalt"], height=0.6)
    axes[0].set_yticks(yo)
    axes[0].set_yticklabels(df_opt_bench["Algorithm"], fontsize=9)
    axes[0].set_xlabel("Untouched Out-of-Sample Test CE Multiplier (20,000 Paths)")
    axes[0].set_title("A. 6-Algorithm Optimizer Benchmark (Out-of-Sample Test)", fontsize=10.5)
    _style_ax(axes[0])

    # Risk-Return Frontier on 15-yr Suite A survivors
    surv_df = df_15yr[df_15yr["CE_Mult"] > 0.5]
    axes[1].scatter(surv_df["CVaR_5_Mult"], surv_df["CE_Mult"], s=85, color=PALETTE["emerald"], edgecolor=PALETTE["ink"], zorder=3)
    for _, r in surv_df.iterrows():
        short_lbl = r["Strategy"].split(".")[0]
        axes[1].annotate(short_lbl, (r["CVaR_5_Mult"], r["CE_Mult"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    axes[1].set_xlabel("15-Year Tail Protection: 5% CVaR Multiplier (Higher = Safer)")
    axes[1].set_ylabel("15-Year Certainty-Equivalent Multiplier (CE)")
    axes[1].set_title("B. 15-Year Strategic Risk–Return Frontier (Suite A Survivors)", fontsize=10.5)
    _style_ax(axes[1])
    fig.tight_layout()
    fig.savefig(figures_dir / "fig10_six_optimizers_and_risk_frontier.png", dpi=300)
    plt.close(fig)

    # 11. Empirical Stylized-Facts Calibration & Validation Diagnostics
    fig, ax = plt.subplots(figsize=(10.2, 4.9), dpi=300)
    yc = np.arange(len(df_calib))
    z_cols = [PALETTE["cobalt"] if sp == "calibration" else PALETTE["emerald"] for sp in df_calib["Split"]]
    ax.axvspan(-2.0, 2.0, color=PALETTE["teal"], alpha=0.10, label="±2 SD Empirical Tolerance Band")
    ax.barh(yc, df_calib["Z_Score_Error"], color=z_cols, height=0.58)
    ax.axvline(0.0, color=PALETTE["ink"], lw=1.1)
    ax.set_yticks(yc)
    ax.set_yticklabels(df_calib["Moment_ID"], fontsize=8.5)
    ax.set_xlabel("Standardized Residual Z = (Simulated - Empirical Target) / SD")
    ax.set_title("Empirical Stylized-Facts Calibration (Blue) & Held-Out Validation (Green) Diagnostics", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig11_empirical_calibration_diagnostics.png", dpi=300)
    plt.close(fig)

    # 12. 5-Sector Decomposed Industry Calibrations (Model D)
    fig, ax = plt.subplots(figsize=(10.4, 5.2), dpi=300)
    xi = np.arange(len(df_industries))
    bottom = np.zeros(len(df_industries))
    for col, aname, c in zip(asset_cols, asset_names, colors):
        vals = df_industries[col].values
        ax.bar(xi, vals, bottom=bottom, color=c, width=0.54, label=aname)
        bottom += vals
    for idx, row in df_industries.iterrows():
        ax.text(
            idx, 102.0,
            f"θ*={row['theta_star_%']:.1f}% | CE={row['CE_Mult']:.1f}x\nOwned-D={row['D_Owned_Stock_Share_%']:.0f}%",
            ha="center", va="bottom", fontsize=8, color=PALETTE["ink"],
        )
    ax.set_ylim(0, 122)
    ax.set_xticks(xi)
    ax.set_xticklabels([s.replace("_", "\n").title() for s in df_industries["Industry"]], fontsize=9)
    ax.set_ylabel("Optimal Kelly Weight (%)")
    ax.set_title("Sector-Specific Optimal Allocations & Owned Channel Share (Model D Micro-Decomposed)", fontsize=10.5)
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig12_industry_decomposed_calibrations.png", dpi=300)
    plt.close(fig)
