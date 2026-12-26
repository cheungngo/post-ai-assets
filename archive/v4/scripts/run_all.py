#!/usr/bin/env python3
"""Master reproducible pipeline for Post-AI Six-Asset Economy v4.0.

Executes:
1. Multi-start horizon-matched Kelly optimization (40q and 60q) + Optimized Two-Stage (60q) + Robust Maximin
2. Controlled Suite A (10-yr & 15-yr), Suite B (Endowments), Suite C (Realistic Archetypes) with bootstrap CIs
3. Fine-grained Fixed & Reoptimized Openness Sweep with near-optimal intervals
4. Competing Structural Model Comparison (Model A Canonical vs Model B Conservative vs Model C Calibrated)
5. 10-Mechanism Counterfactual Ablation Suite (including No AI Cost Decline)
6. Global Sensitivity Analysis (Latin Hypercube Sampling + OAT Tornado)
7. 16-Regime Macroeconomic Stress Matrix + Markov Stochastic Regime Switching
8. Minimum Efficient Scale (MES) Mode & Transition Sensitivity + Monte Carlo Convergence + 5 Industry Calibrations
9. 8 Publication-Grade 300-DPI Figures + Immutable Experiment Manifest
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
    BALANCED_START,
    get_suite_a_controlled_strategies,
    get_suite_b_controlled_endowments,
    get_suite_c_realistic_archetypes,
)
from post_ai_economy.experiments import (
    run_16_regime_stress_and_markov,
    run_global_sensitivity_lhs,
    run_industry_calibrations,
    run_mc_convergence,
    run_mechanism_ablations,
    run_mes_sensitivity,
    run_structural_model_comparison,
)
from post_ai_economy.model import simulate_v4
from post_ai_economy.optimization import (
    optimize_kelly_multistart,
    optimize_robust_maximin,
    optimize_two_stage_policy,
    run_fine_openness_sweep,
)
from post_ai_economy.plotting import generate_v4_figures
from post_ai_economy.policies import FixedPolicy
from post_ai_economy.types import ModelConfig, get_model_family_config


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

    print("[1/9] Running multi-start Kelly optimization (40q & 60q), Optimized Two-Stage (60q), and Robust Maximin...")
    kelly_40, diag_40 = optimize_kelly_multistart(N_mc=1000, seeds=(101, 102), T_hor=40, config=cfg_a, n_starts=6)
    kelly_60, diag_60 = optimize_kelly_multistart(N_mc=1000, seeds=(101, 102), T_hor=60, config=cfg_a, n_starts=6)
    two_stage_opt, ts_info = optimize_two_stage_policy(kelly_40, N_mc=1000, seeds=(101, 102), T_hor=60, config=cfg_a)
    robust_alloc, robust_info = optimize_robust_maximin(N_mc=800, seed=101, T_hor=40, config=cfg_a)

    opt_bundle = {
        "kelly_40q": {"allocation": kelly_40.to_dict(), "diagnostics": asdict(diag_40)},
        "kelly_60q": {"allocation": kelly_60.to_dict(), "diagnostics": asdict(diag_60)},
        "optimized_two_stage_60q": ts_info,
        "robust_maximin_40q": robust_info,
    }
    (results_dir / "kelly_optimal_allocation.json").write_text(json.dumps(opt_bundle, indent=2), encoding="utf-8")
    print(f"      Kelly 40q: theta*={kelly_40.openness*100:.2f}%, F={kelly_40.feedback*100:.1f}%, K={kelly_40.knowledge*100:.1f}%, R={kelly_40.relational*100:.1f}%, L={kelly_40.institutional*100:.1f}%")
    print(f"      Kelly 60q: theta*={kelly_60.openness*100:.2f}%, P={kelly_60.physical*100:.1f}%, F={kelly_60.feedback*100:.1f}%, K={kelly_60.knowledge*100:.1f}%, R={kelly_60.relational*100:.1f}%")
    print(f"      Two-Stage 60q: M*={ts_info['switch_threshold_M']}, Stage-2 P={ts_info['stage2_allocation']['P']*100:.1f}%")

    print("[2/9] Running Controlled Suites A (10yr & 15yr), B (Endowments), and C (Realistic Archetypes) [N=2,500]...")
    suite_a = get_suite_a_controlled_strategies(kelly_40, kelly_60, two_stage_opt, robust_alloc)
    suite_b = get_suite_b_controlled_endowments(FixedPolicy(kelly_40, name="Kelly 40q"))
    suite_c = get_suite_c_realistic_archetypes(kelly_40, two_stage_opt)

    cols = [
        "Strategy", "Median_Mult", "Median_CI95_Low", "Median_CI95_High",
        "P10_Mult", "P90_Mult", "CE_Mult", "Expected_Log_W", "CAGR_%",
        "Annualized_Sharpe", "Max_Drawdown_Median_%", "CVaR_5_Mult",
        "Distress_Prob_%", "Bankruptcy_Prob_%", "Bankruptcy_95_Upper_%",
        "Recovery_Prob_%", "End_Purity", "Terminal_Log_Return_to_Dispersion",
    ]

    def run_suite(entries, T_hor, seed=42):
        rows, paths_map = [], {}
        max_res = 0.0
        kelly_ledger = None
        for e in entries:
            res = simulate_v4(
                policy=e.policy, init_state=e.init_state, W0=e.W0,
                is_worker=e.is_worker, N_mc=2500, seed=seed, T_hor=T_hor,
                config=cfg_a, compute_bootstrap=True,
            )
            row = dict(res.formatted_metrics)
            row["Strategy"] = e.name
            rows.append(row)
            if res.ev_paths is not None:
                paths_map[e.name] = res.ev_paths
            max_res = max(max_res, res.accounting_max_residual)
            if "A10." in e.name and res.accounting_ledger is not None:
                kelly_ledger = res.accounting_ledger
        return pd.DataFrame(rows)[cols], paths_map, max_res, kelly_ledger

    df_10yr, paths_10, max_res_10, kelly_ledger_10 = run_suite(suite_a, T_hor=40, seed=42)
    df_15yr, paths_15, max_res_15, _ = run_suite(suite_a, T_hor=60, seed=42)
    df_suite_b, _, _, _ = run_suite(suite_b, T_hor=40, seed=42)
    df_suite_c_10, _, _, _ = run_suite(suite_c, T_hor=40, seed=42)
    df_suite_c_15, _, _, _ = run_suite(suite_c, T_hor=60, seed=42)

    df_10yr.to_csv(results_dir / "benchmark_10yr.csv", index=False)
    df_15yr.to_csv(results_dir / "benchmark_15yr.csv", index=False)
    df_suite_b.to_csv(results_dir / "suite_b_endowments_10yr.csv", index=False)
    df_suite_c_10.to_csv(results_dir / "suite_c_realistic_10yr.csv", index=False)
    df_suite_c_15.to_csv(results_dir / "suite_c_realistic_15yr.csv", index=False)

    print("[3/9] Running fine-grained Fixed & Reoptimized Openness Sweep...")
    df_theta_fixed, df_theta_reopt, theta_summary = run_fine_openness_sweep(
        kelly_40, N_mc=2000, seed=42, T_hor=40, config=cfg_a
    )
    df_theta_fixed.to_csv(results_dir / "two_tier_theta_sweep.csv", index=False)
    df_theta_reopt.to_csv(results_dir / "theta_sweep_reoptimized.csv", index=False)
    print(f"      Peak theta*={theta_summary['peak_theta_pct']}% | 5% CE band={theta_summary['near_optimal_5pct_interval']}")

    print("[4/9] Running Competing Structural Model Comparison (Models A, B, C)...")
    df_models = run_structural_model_comparison(N_mc_opt=800, N_mc_eval=2500, T_hor=40)
    df_models.to_csv(results_dir / "structural_model_comparison.csv", index=False)

    print("[5/9] Running 10-Mechanism Counterfactual Ablation Suite...")
    df_ablations = run_mechanism_ablations(FixedPolicy(kelly_40), N_mc=2000, T_hor=40, seed=42, base_config=cfg_a)
    df_ablations.to_csv(results_dir / "ablation_analysis.csv", index=False)

    print("[6/9] Running Global Sensitivity Analysis (160 LHS samples + OAT Tornado)...")
    df_sens_rank, df_sens_samples = run_global_sensitivity_lhs(
        FixedPolicy(kelly_40), n_samples=160, N_mc=500, T_hor=40, seed=77, base_config=cfg_a
    )
    df_sens_rank.to_csv(results_dir / "global_sensitivity_ranking.csv", index=False)
    df_sens_samples.to_csv(results_dir / "global_sensitivity_lhs_samples.csv", index=False)

    print("[7/9] Running 16-Regime Macroeconomic Stress Matrix + Markov Switching...")
    stress_entries = [suite_a[8], suite_a[9], suite_a[10], suite_a[13], suite_a[14]]
    df_stress16 = run_16_regime_stress_and_markov(stress_entries, N_mc=1200, seed=42, T_hor=40, config=cfg_a)
    df_stress16.to_csv(results_dir / "regime_stress_test.csv", index=False)

    print("[8/9] Running MES Sensitivity, Monte Carlo Convergence (up to N=25,000), and 5 Industry Calibrations...")
    df_mes = run_mes_sensitivity(FixedPolicy(kelly_60), two_stage_opt, N_mc=2000, seed=42, T_hor=60, base_config=cfg_a)
    df_mes.to_csv(results_dir / "mes_sensitivity_15yr.csv", index=False)

    df_conv = run_mc_convergence(FixedPolicy(kelly_40), T_hor=40, seed=42, config=cfg_a)
    df_conv.to_csv(results_dir / "mc_convergence.csv", index=False)

    df_industries = run_industry_calibrations(N_mc_opt=600, N_mc_eval=1500, T_hor=40)
    df_industries.to_csv(results_dir / "industry_calibrations.csv", index=False)

    print("[9/9] Generating 8 Publication-Grade Figures (300 DPI) & Experiment Manifest...")
    assert kelly_ledger_10 is not None
    generate_v4_figures(
        paths_10=paths_10,
        paths_15=paths_15,
        df_theta_fixed=df_theta_fixed,
        df_theta_reopt=df_theta_reopt,
        theta_summary=theta_summary,
        df_models=df_models,
        df_ablations=df_ablations,
        df_sensitivity=df_sens_rank,
        df_stress16=df_stress16,
        df_mes=df_mes,
        df_conv=df_conv,
        accounting_ledger=kelly_ledger_10,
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
        "simulation_seed": 42,
        "optimization_seeds": [101, 102],
        "max_accounting_residual": max(max_res_10, max_res_15),
        "accounting_ledger_kelly_10yr": kelly_ledger_10,
    }
    (results_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "manifest": manifest,
        "optimization": opt_bundle,
        "theta_summary": theta_summary,
        "suite_a_10yr": df_10yr.to_dict(orient="records"),
        "suite_a_15yr": df_15yr.to_dict(orient="records"),
        "suite_b_endowments_10yr": df_suite_b.to_dict(orient="records"),
        "suite_c_realistic_15yr": df_suite_c_15.to_dict(orient="records"),
        "structural_models": df_models.to_dict(orient="records"),
        "ablations": df_ablations.to_dict(orient="records"),
        "sensitivity_ranking": df_sens_rank.to_dict(orient="records"),
        "mes_sensitivity_15yr": df_mes.to_dict(orient="records"),
        "mc_convergence": df_conv.to_dict(orient="records"),
        "industry_calibrations": df_industries.to_dict(orient="records"),
    }
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE. Max accounting residual across all trajectories: {manifest['max_accounting_residual']:.2e}")


if __name__ == "__main__":
    main()
