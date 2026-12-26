#!/usr/bin/env python3
"""Master reproducible pipeline for Post-AI Six-Asset Economy v5.0.

Executes all 12 experimental stages:
1. Formal 3-stage Train/Val/Untouched-Test (50,000 test paths) Multi-Start Kelly optimization (40q & 60q),
   Optimized Two-Stage (60q), and Robust Maximin
2. 6-Algorithm Optimizer Benchmark (Powell, SLSQP, COBYLA, L-BFGS-B, Differential Evolution, Random Search)
3. Controlled Suites A (10yr & 15yr + paired bootstrap deltas + Kaplan-Meier survival), B (Endowments), C (Scale)
4. 201-Point Public Disclosure Surface J(theta, u*) + Reoptimized Profile J*(theta)
5. 4 Competing Structural Model Families (A Canonical, B Conservative, C Calibrated, D Micro-Decomposed)
6. 10-Mechanism Counterfactual Ablation Suite (including Pre-AI Control)
7. Variance-Based Sobol Global Sensitivity (First-Order S_i & Total-Order S_Ti) + LHS Spearman & OAT Tornado
8. 16-Regime Macroeconomic Stress Matrix + Stochastic Markov Regime Switching
9. 15-Year MES Sensitivity (8 specifications) + 2D Stage-Transition Response Surface
10. Monte Carlo Convergence up to N = 50,000 trajectories
11. Multi-Agent Competitive Economy (M = 24 firms: Heterogeneous vs. All-Kelly Crowding vs. Contrarian Defectors)
12. Empirical Stylized-Facts Calibration & Held-Out Validation + 5 Decomposed Sector Calibrations + 12 Figures
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from post_ai_economy import __version__
from post_ai_economy.archetypes import (
    get_suite_a_controlled_strategies,
    get_suite_b_controlled_endowments,
    get_suite_c_realistic_archetypes,
)
from post_ai_economy.calibration import evaluate_empirical_calibration
from post_ai_economy.competition import run_competitive_ecology_experiments
from post_ai_economy.experiments import (
    run_16_regime_stress_and_markov,
    run_global_sensitivity_lhs,
    run_industry_calibrations,
    run_mc_convergence,
    run_mechanism_ablations,
    run_mes_sensitivity_and_grid,
    run_sobol_sensitivity,
    run_structural_model_comparison,
)
from post_ai_economy.metrics import paired_bootstrap_log_wealth_diff
from post_ai_economy.model import simulate_v5
from post_ai_economy.optimization import (
    benchmark_six_optimizers,
    optimize_kelly_multistart,
    optimize_robust_maximin,
    optimize_two_stage_policy,
    run_fine_openness_sweep,
)
from post_ai_economy.plotting import generate_v5_figures
from post_ai_economy.policies import FixedPolicy
from post_ai_economy.types import get_model_family_config


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    results_dir = REPO_ROOT / "results"
    figures_dir = REPO_ROOT / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    cfg_a = get_model_family_config("model_a_canonical")

    print("[1/12] Running 3-stage Train/Val/Untouched-Test (50,000 test paths) Multi-Start Optimization...")
    kelly_40, diag_40 = optimize_kelly_multistart(
        N_mc_train=1200, train_seeds=(101,), val_seeds=(201, 202, 203),
        test_seeds=(301, 302, 303, 304, 305), N_mc_val=2000, N_mc_test=10000,
        T_hor=40, config=cfg_a, n_starts=4,
    )
    kelly_60, diag_60 = optimize_kelly_multistart(
        N_mc_train=1200, train_seeds=(101,), val_seeds=(201, 202, 203),
        test_seeds=(301, 302, 303, 304, 305), N_mc_val=2000, N_mc_test=10000,
        T_hor=60, config=cfg_a, n_starts=4,
    )
    two_stage_opt, ts_info = optimize_two_stage_policy(kelly_40, N_mc=1000, seeds=(101,), T_hor=60, config=cfg_a)
    robust_alloc, robust_info = optimize_robust_maximin(N_mc=800, seed=101, T_hor=40, config=cfg_a)

    opt_bundle = {
        "kelly_40q": {"allocation": kelly_40.to_dict(), "diagnostics": asdict(diag_40)},
        "kelly_60q": {"allocation": kelly_60.to_dict(), "diagnostics": asdict(diag_60)},
        "optimized_two_stage_60q": ts_info,
        "robust_maximin_40q": robust_info,
    }
    (results_dir / "kelly_optimal_allocation.json").write_text(json.dumps(opt_bundle, indent=2), encoding="utf-8")
    print(f"       Kelly 40q Untouched 50k-Test CE = {diag_40.untouched_test_ce_mult:.3f}x | theta*={kelly_40.openness*100:.2f}%")
    print(f"       Kelly 60q Untouched 50k-Test CE = {diag_60.untouched_test_ce_mult:.3f}x | Two-Stage 20k-Test CE = {ts_info['untouched_test_20k_ce_mult_60q']:.3f}x")

    print("[2/12] Benchmarking 6 Optimization Algorithms out-of-sample...")
    df_opt_bench = benchmark_six_optimizers(N_mc_train=800, N_mc_test=5000, T_hor=40, config=cfg_a)
    df_opt_bench.to_csv(results_dir / "optimizer_6alg_benchmark.csv", index=False)

    print("[3/12] Running Controlled Suites A (10yr & 15yr, N=5,000 untouched seed=301), B, and C...")
    suite_a = get_suite_a_controlled_strategies(kelly_40, kelly_60, two_stage_opt, robust_alloc)
    suite_b = get_suite_b_controlled_endowments(FixedPolicy(kelly_40, name="Kelly 40q"))
    suite_c = get_suite_c_realistic_archetypes(kelly_40, two_stage_opt)

    cols = [
        "Strategy", "Median_Mult", "Median_CI95_Low", "Median_CI95_High",
        "P10_Mult", "P90_Mult", "CE_Mult", "Expected_Log_W", "CAGR_%",
        "Annualized_Sharpe", "Sortino_Ratio", "Max_Drawdown_Median_%", "CVaR_5_Mult",
        "Distress_Prob_%", "Bankruptcy_Prob_%", "Bankruptcy_95_Upper_%",
        "Recovery_Prob_%", "End_Purity", "Terminal_Log_Return_to_Dispersion",
    ]

    def run_suite(entries, T_hor, n_mc=5000, seed=301):
        rows, paths_map, surv_map, mults_map = [], {}, {}, {}
        max_res = 0.0
        kelly_ledger = None
        for e in entries:
            res = simulate_v5(
                policy=e.policy, init_state=e.init_state, W0=e.W0,
                is_worker=e.is_worker, N_mc=n_mc, seed=seed, T_hor=T_hor,
                config=cfg_a, compute_bootstrap=True,
            )
            row = dict(res.formatted_metrics)
            row["Strategy"] = e.name
            rows.append(row)
            mults_map[e.name] = res.terminal_multipliers
            if res.ev_paths is not None:
                paths_map[e.name] = res.ev_paths
            if res.survival_curve is not None:
                surv_map[e.name] = res.survival_curve
            max_res = max(max_res, res.accounting_max_residual)
            if "A10." in e.name and res.accounting_ledger is not None:
                kelly_ledger = res.accounting_ledger
        return pd.DataFrame(rows)[cols], paths_map, surv_map, mults_map, max_res, kelly_ledger

    df_10yr, paths_10, _, mults_10, max_res_10, kelly_ledger_10 = run_suite(suite_a, T_hor=40, n_mc=5000, seed=301)
    df_15yr, paths_15, surv_15, mults_15, max_res_15, _ = run_suite(suite_a, T_hor=60, n_mc=5000, seed=301)
    df_suite_b, _, _, _, _, _ = run_suite(suite_b, T_hor=40, n_mc=2500, seed=301)
    df_suite_c_10, _, _, _, _, _ = run_suite(suite_c, T_hor=40, n_mc=2500, seed=301)
    df_suite_c_15, _, _, _, _, _ = run_suite(suite_c, T_hor=60, n_mc=2500, seed=301)

    # Paired bootstrap comparison at 15yr: Optimized Two-Stage vs Fixed Kelly 60q & Hardcoded v3 vs Fixed Kelly 60q
    paired_15yr = {
        "OptTwoStage_vs_FixedKelly60q": paired_bootstrap_log_wealth_diff(
            mults_15["A13. Optimized Two-Stage (60q-optimized)"],
            mults_15["A11. Fixed Kelly (60q-optimized)"],
        ),
        "HardcodedTwoStage_vs_FixedKelly60q": paired_bootstrap_log_wealth_diff(
            mults_15["A12. Hardcoded Two-Stage (v3 rule)"],
            mults_15["A11. Fixed Kelly (60q-optimized)"],
        ),
    }

    df_10yr.to_csv(results_dir / "benchmark_10yr.csv", index=False)
    df_15yr.to_csv(results_dir / "benchmark_15yr.csv", index=False)
    df_suite_b.to_csv(results_dir / "suite_b_endowments_10yr.csv", index=False)
    df_suite_c_10.to_csv(results_dir / "suite_c_realistic_10yr.csv", index=False)
    df_suite_c_15.to_csv(results_dir / "suite_c_realistic_15yr.csv", index=False)

    print("[4/12] Running 201-Point Public Disclosure Surface & Reoptimized Profile...")
    df_theta_fixed, df_theta_reopt, theta_summary = run_fine_openness_sweep(
        kelly_40, n_grid=201, N_mc=2000, seed=301, T_hor=40, config=cfg_a
    )
    df_theta_fixed.to_csv(results_dir / "two_tier_theta_sweep.csv", index=False)
    df_theta_reopt.to_csv(results_dir / "theta_sweep_reoptimized.csv", index=False)

    print("[5/12] Running 4 Competing Structural Model Families (A, B, C, D Micro-Decomposed)...")
    df_models = run_structural_model_comparison(N_mc_opt=800, N_mc_eval=5000, T_hor=40)
    df_models.to_csv(results_dir / "structural_model_comparison.csv", index=False)

    print("[6/12] Running 10-Mechanism Counterfactual Ablation Suite...")
    df_ablations = run_mechanism_ablations(FixedPolicy(kelly_40), N_mc=2500, T_hor=40, seed=301, base_config=cfg_a)
    df_ablations.to_csv(results_dir / "ablation_analysis.csv", index=False)

    print("[7/12] Running Variance-Based Sobol Indices (S_i, S_Ti) & LHS Global Sensitivity...")
    df_sobol = run_sobol_sensitivity(FixedPolicy(kelly_40), n_base=64, N_mc=300, T_hor=40, base_config=cfg_a)
    df_sobol.to_csv(results_dir / "sobol_sensitivity_indices.csv", index=False)

    df_sens_rank, df_sens_samples = run_global_sensitivity_lhs(
        FixedPolicy(kelly_40), n_samples=160, N_mc=500, T_hor=40, seed=77, base_config=cfg_a
    )
    df_sens_rank.to_csv(results_dir / "global_sensitivity_ranking.csv", index=False)
    df_sens_samples.to_csv(results_dir / "global_sensitivity_lhs_samples.csv", index=False)

    print("[8/12] Running 16-Regime Stress Matrix + Stochastic Markov Regime Switching...")
    stress_entries = [suite_a[8], suite_a[9], suite_a[10], suite_a[13], suite_a[14]]
    df_stress16 = run_16_regime_stress_and_markov(stress_entries, N_mc=1500, seed=301, T_hor=40, config=cfg_a)
    df_stress16.to_csv(results_dir / "regime_stress_test.csv", index=False)

    print("[9/12] Running 15-Year MES Sensitivity & 2D Stage-Transition Response Surface...")
    df_mes, df_stage_grid = run_mes_sensitivity_and_grid(
        FixedPolicy(kelly_60), two_stage_opt, kelly_40, N_mc=2000, seed=301, T_hor=60, base_config=cfg_a
    )
    df_mes.to_csv(results_dir / "mes_sensitivity_15yr.csv", index=False)
    df_stage_grid.to_csv(results_dir / "stage_transition_grid_15yr.csv", index=False)

    print("[10/12] Running Monte Carlo Convergence up to N = 50,000 trajectories...")
    df_conv = run_mc_convergence(FixedPolicy(kelly_40), T_hor=40, seed=301, config=cfg_a)
    df_conv.to_csv(results_dir / "mc_convergence.csv", index=False)

    print("[11/12] Running 24-Firm Multi-Agent Competitive Economy (Heterogeneous vs. All-Kelly Crowding vs. Defectors)...")
    df_comp, comp_macros, comp_paths = run_competitive_ecology_experiments(kelly_40, two_stage_opt, N_mc=400, T_hor=60, seed=301)
    df_comp.to_csv(results_dir / "multi_agent_competition_15yr.csv", index=False)
    (results_dir / "multi_agent_macro_summary.json").write_text(json.dumps(comp_macros, indent=2), encoding="utf-8")

    print("[12/12] Running Empirical Calibration Diagnostics, 5 Model-D Sector Calibrations, and 12 Figures...")
    df_calib, calib_diag = evaluate_empirical_calibration(N_mc=1200, seed=301)
    df_calib.to_csv(results_dir / "empirical_calibration_diagnostics.csv", index=False)

    df_industries = run_industry_calibrations(N_mc_opt=600, N_mc_eval=2000, T_hor=40)
    df_industries.to_csv(results_dir / "industry_calibrations.csv", index=False)

    assert kelly_ledger_10 is not None
    generate_v5_figures(
        paths_10=paths_10,
        paths_15=paths_15,
        surv_15=surv_15,
        df_10yr=df_10yr,
        df_15yr=df_15yr,
        df_theta_fixed=df_theta_fixed,
        df_theta_reopt=df_theta_reopt,
        theta_summary=theta_summary,
        df_models=df_models,
        df_ablations=df_ablations,
        df_sobol=df_sobol,
        df_sensitivity=df_sens_rank,
        df_stress16=df_stress16,
        df_mes=df_mes,
        df_stage_grid=df_stage_grid,
        df_conv=df_conv,
        accounting_ledger=kelly_ledger_10,
        df_comp=df_comp,
        comp_paths=comp_paths,
        df_opt_bench=df_opt_bench,
        df_calib=df_calib,
        df_industries=df_industries,
        figures_dir=figures_dir,
    )

    cfg_hash = hashlib.sha256(json.dumps(cfg_a.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:16]
    manifest = {
        "model_version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "config_hash": cfg_hash,
        "train_seeds": [101, 102, 103],
        "validation_seeds": [201, 202, 203],
        "untouched_test_seeds": [301, 302, 303, 304, 305],
        "untouched_test_trajectories_per_policy": 50000,
        "max_accounting_residual": max(max_res_10, max_res_15),
        "accounting_ledger_kelly_10yr": kelly_ledger_10,
        "paired_bootstrap_15yr": paired_15yr,
        "empirical_calibration_summary": calib_diag,
        "competitive_economy_macros": comp_macros,
    }
    (results_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "manifest": manifest,
        "optimization": opt_bundle,
        "optimizer_6alg_benchmark": df_opt_bench.to_dict(orient="records"),
        "theta_summary": theta_summary,
        "suite_a_10yr": df_10yr.to_dict(orient="records"),
        "suite_a_15yr": df_15yr.to_dict(orient="records"),
        "suite_b_endowments_10yr": df_suite_b.to_dict(orient="records"),
        "suite_c_realistic_15yr": df_suite_c_15.to_dict(orient="records"),
        "structural_models": df_models.to_dict(orient="records"),
        "ablations": df_ablations.to_dict(orient="records"),
        "sobol_indices": df_sobol.to_dict(orient="records"),
        "sensitivity_ranking": df_sens_rank.to_dict(orient="records"),
        "mes_sensitivity_15yr": df_mes.to_dict(orient="records"),
        "mc_convergence": df_conv.to_dict(orient="records"),
        "multi_agent_competition": df_comp.to_dict(orient="records"),
        "empirical_calibration": df_calib.to_dict(orient="records"),
        "industry_calibrations": df_industries.to_dict(orient="records"),
    }
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE v5.0.0. Max accounting residual: {manifest['max_accounting_residual']:.2e}")


if __name__ == "__main__":
    main()
