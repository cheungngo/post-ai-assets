#!/usr/bin/env python3
"""Master reproducible runner for the Post-AI 6-Asset Economy repository.

Executes:
1. Kelly log-wealth optimization (u*, theta*)
2. 10-year (40-quarter) benchmark across all 13 archetypes (N=2,500)
3. 15-year (60-quarter) long-horizon phase-transition benchmark (N=2,500)
4. Two-Tier public surface theta sweep (0% to 85%)
5. 4-regime macroeconomic stress test
6. Publication-grade figure generation (300 DPI)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from post_ai_economy.archetypes import BALANCED_START, get_archetypes
from post_ai_economy.model import simulate_v3
from post_ai_economy.optimization import (
    optimize_kelly_portfolio,
    run_regime_stress_test,
    run_theta_sweep,
)
from post_ai_economy.plotting import generate_all_figures


def main() -> None:
    results_dir = REPO_ROOT / "results"
    figures_dir = REPO_ROOT / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Optimizing Kelly fixed portfolio (u*, theta*)...")
    w_star, theta_star, kelly_meta = optimize_kelly_portfolio(
        init_state=BALANCED_START, W0=1.0, N_mc=1500, seed=101, T_hor=40
    )
    (results_dir / "kelly_optimal_allocation.json").write_text(
        json.dumps(kelly_meta, indent=2), encoding="utf-8"
    )
    print(f"      theta* = {kelly_meta['theta_star_pct']}% | weights = {kelly_meta['weights_pct']}")

    archetypes = get_archetypes(w_star, theta_star)

    print("[2/5] Running 10-year (40-quarter) Monte Carlo benchmark (N=2,500)...")
    rows_10, paths_10 = [], {}
    for name, mode, params, init_s, w0, is_w in archetypes:
        res, paths = simulate_v3(mode, params, init_s, W0=w0, is_worker=is_w, N_mc=2500, seed=42, T_hor=40)
        res["Strategy"] = name
        rows_10.append(res)
        paths_10[name] = paths
    cols = ["Strategy", "Median_Mult", "P10_Mult", "P90_Mult", "CAGR_%", "Log_Sharpe", "Ruin_Prob_%", "End_Purity"]
    df_10yr = pd.DataFrame(rows_10)[cols]
    df_10yr.to_csv(results_dir / "benchmark_10yr.csv", index=False)

    print("[3/5] Running 15-year (60-quarter) long-horizon benchmark (N=2,500)...")
    rows_15, paths_15 = [], {}
    for name, mode, params, init_s, w0, is_w in archetypes:
        res, paths = simulate_v3(mode, params, init_s, W0=w0, is_worker=is_w, N_mc=2500, seed=42, T_hor=60)
        res["Strategy"] = name
        rows_15.append(res)
        paths_15[name] = paths
    df_15yr = pd.DataFrame(rows_15)[cols]
    df_15yr.to_csv(results_dir / "benchmark_15yr.csv", index=False)

    print("[4/5] Running Two-Tier surface theta sweep and 4-regime stress test...")
    df_theta = run_theta_sweep(w_star, N_mc=2500, seed=42, T_hor=40)
    df_theta.to_csv(results_dir / "two_tier_theta_sweep.csv", index=False)

    df_stress = run_regime_stress_test(archetypes[7:], N_mc=1500, seed=42, T_hor=40)
    df_stress.to_csv(results_dir / "regime_stress_test.csv", index=False)

    print("[5/5] Generating publication-grade figures (300 DPI)...")
    generate_all_figures(paths_10, paths_15, df_10yr, df_theta, df_stress, w_star, theta_star, figures_dir)

    summary = {
        "kelly_optimal": kelly_meta,
        "headline_10yr": df_10yr.to_dict(orient="records"),
        "headline_15yr_top6": df_15yr.iloc[7:].to_dict(orient="records"),
        "theta_sweep": df_theta.to_dict(orient="records"),
        "regime_stress": df_stress.to_dict(orient="records"),
    }
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== 10-YEAR BENCHMARK ===")
    print(df_10yr.to_string(index=False))
    print("\n=== 15-YEAR TOP 6 ===")
    print(df_15yr.iloc[7:].to_string(index=False))
    print("\n=== THETA SWEEP ===")
    print(df_theta.to_string(index=False))
    print("\n=== REGIME STRESS TEST ===")
    print(df_stress.to_string(index=False))


if __name__ == "__main__":
    main()
