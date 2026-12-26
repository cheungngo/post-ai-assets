"""Unit and structural invariant tests for the Post-AI 6-Asset Economy model."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from post_ai_economy.archetypes import BALANCED_START, get_archetypes
from post_ai_economy.model import simulate_v3
from post_ai_economy.optimization import optimize_kelly_portfolio, run_theta_sweep


def test_deterministic_reproducibility() -> None:
    params = (0.0, 0.18, 0.34, 0.28, 0.05, 0.15, 0.11)
    r1, p1 = simulate_v3("fixed", params, BALANCED_START, N_mc=500, seed=42)
    r2, p2 = simulate_v3("fixed", params, BALANCED_START, N_mc=500, seed=42)
    assert r1 == r2
    assert np.allclose(p1, p2)


def test_single_asset_collapse_and_echo_chamber() -> None:
    # Strategy 1: Pure Private Vault -> Echo Chamber collapse (low purity, 100% ruin)
    r_vault, _ = simulate_v3(
        "fixed",
        (0.00, 0.02, 0.02, 0.88, 0.04, 0.04, 0.00),
        {"P": 0.0, "L": 0.05, "F": 0.05, "K_true": 1.20, "K_noise": 0.15, "D": 0.10, "R": 0.10},
        N_mc=500,
        seed=42,
    )
    assert r_vault["Ruin_Prob_%"] == 100.0
    assert r_vault["End_Purity"] < 0.10


def test_two_tier_interior_optimum() -> None:
    w_star, theta_star, _ = optimize_kelly_portfolio(N_mc=600, seed=101)
    assert 0.05 <= theta_star <= 0.16, f"Expected interior theta* in [5%, 16%], got {theta_star:.3f}"
    df = run_theta_sweep(w_star, thetas=(0.0, theta_star, 0.65), N_mc=600, seed=42)
    m_zero, m_opt, m_open = df["Median_Mult"].values
    assert m_opt > m_zero * 5.0
    assert m_opt > m_open * 10.0


def test_15yr_stage2_physical_crossover() -> None:
    w_star, theta_star, _ = optimize_kelly_portfolio(N_mc=1500, seed=101)
    archs = get_archetypes(w_star, theta_star)
    kelly_spec = archs[10]
    phased_spec = archs[11]
    r_kelly_15, _ = simulate_v3(kelly_spec[1], kelly_spec[2], kelly_spec[3], N_mc=1500, seed=42, T_hor=60)
    r_phased_15, _ = simulate_v3(phased_spec[1], phased_spec[2], phased_spec[3], N_mc=1500, seed=42, T_hor=60)
    assert r_phased_15["Median_Mult"] > r_kelly_15["Median_Mult"]
