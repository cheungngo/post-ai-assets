"""Core simulation, reproducibility, model-family, and v3 regression tests."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from post_ai_economy.archetypes import BALANCED_START
from post_ai_economy.model import simulate_v3, simulate_v4
from post_ai_economy.policies import FixedPolicy
from post_ai_economy.types import Allocation, ModelConfig, get_model_family_config


def test_deterministic_reproducibility_v4() -> None:
    pol = FixedPolicy(Allocation(0.0, 0.18, 0.34, 0.28, 0.05, 0.15, 0.11))
    r1 = simulate_v4(pol, BALANCED_START, N_mc=400, seed=42)
    r2 = simulate_v4(pol, BALANCED_START, N_mc=400, seed=42)
    assert r1.raw_metrics == r2.raw_metrics
    assert r1.ev_paths is not None and r2.ev_paths is not None
    assert np.allclose(r1.ev_paths, r2.ev_paths)


def test_zero_shock_deterministic_path() -> None:
    pol = FixedPolicy(Allocation(0.0, 0.10, 0.35, 0.30, 0.05, 0.20, 0.10))
    res = simulate_v4(pol, BALANCED_START, N_mc=50, seed=42, zero_shock=True)
    # All 50 trajectories must be identical when shocks are disabled
    assert np.allclose(res.terminal_multipliers, res.terminal_multipliers[0], atol=1e-12)
    assert res.raw_metrics["Terminal_Log_Return_to_Dispersion"] is None


def test_all_three_model_families_execute_cleanly() -> None:
    pol = FixedPolicy(Allocation(0.0, 0.08, 0.36, 0.30, 0.06, 0.20, 0.10))
    for fam in ("model_a_canonical", "model_b_conservative", "model_c_calibrated"):
        cfg = get_model_family_config(fam)
        res = simulate_v4(pol, BALANCED_START, N_mc=300, seed=42, T_hor=40, config=cfg)
        assert np.isfinite(res.raw_metrics["Expected_Log_W"])
        assert res.accounting_max_residual < 1e-10


def test_markov_regime_switching_runs() -> None:
    pol = FixedPolicy(Allocation(0.0, 0.08, 0.36, 0.30, 0.06, 0.20, 0.10))
    cfg = ModelConfig(enable_regime_switching=True)
    res = simulate_v4(pol, BALANCED_START, N_mc=300, seed=42, T_hor=40, config=cfg)
    assert np.isfinite(res.raw_metrics["CE_Mult"])
    assert res.accounting_max_residual < 1e-10


def test_v3_legacy_regression_wrapper() -> None:
    r_vault, _ = simulate_v3(
        "fixed",
        (0.00, 0.02, 0.02, 0.88, 0.04, 0.04, 0.00),
        {"P": 0.0, "L": 0.05, "F": 0.05, "K_true": 1.20, "K_noise": 0.15, "D": 0.10, "R": 0.10},
        N_mc=300,
        seed=42,
    )
    assert r_vault["Distress_Prob_%"] == 100.0
    assert r_vault["End_Purity"] < 0.10
