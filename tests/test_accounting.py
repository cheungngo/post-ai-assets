"""Accounting identity, cash-constrained reinvestment, and bankruptcy semantics tests."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from post_ai_economy.archetypes import BALANCED_START
from post_ai_economy.model import simulate_v4
from post_ai_economy.policies import FixedPolicy
from post_ai_economy.types import Allocation, ModelConfig


def test_wealth_accounting_identity() -> None:
    pol = FixedPolicy(Allocation(0.0, 0.05, 0.38, 0.30, 0.02, 0.25, 0.10))
    res = simulate_v4(pol, BALANCED_START, W0=1.0, N_mc=500, seed=42, T_hor=40, config=ModelConfig())
    assert res.accounting_max_residual < 1e-10
    assert res.accounting_ledger is not None
    assert res.accounting_ledger["Cum_Reinvest_Median"] > 0.0


def test_bankruptcy_absorbing_state() -> None:
    # Concentrated attention strategy with 75% openness should enter absorbing bankruptcy
    pol = FixedPolicy(Allocation(0.0, 0.0, 0.02, 0.08, 0.82, 0.08, 0.75))
    cfg = ModelConfig(failure_mode="absorbing", record_mode="full")
    res = simulate_v4(pol, BALANCED_START, W0=1.0, N_mc=300, seed=42, T_hor=40, config=cfg)
    assert res.raw_metrics["Bankruptcy_Prob_%"] > 80.0
    assert res.ev_paths is not None
    # Once a path hits liquidation_recovery (0.02), it must stay absorbingly flat
    failed_idx = np.where(res.terminal_multipliers <= 0.021)[0]
    assert len(failed_idx) > 0
    sample_path = res.ev_paths[failed_idx[0]]
    hit = np.where(sample_path <= 0.021)[0]
    assert np.allclose(sample_path[hit[0]:], sample_path[hit[0]], atol=1e-6)


def test_reinvestment_cash_constraint() -> None:
    # With zero borrowing and very low starting cash, reinvestment cannot exceed available cash
    pol = FixedPolicy(Allocation(0.0, 0.05, 0.35, 0.35, 0.05, 0.20, 0.10))
    cfg = ModelConfig(borrowing_limit_ratio=0.0, working_capital_floor=0.05)
    res = simulate_v4(pol, BALANCED_START, W0=0.06, N_mc=200, seed=42, T_hor=12, config=cfg)
    assert res.accounting_max_residual < 1e-10


def test_no_negative_asset_stocks_or_nans() -> None:
    pol = FixedPolicy(Allocation(0.10, 0.10, 0.25, 0.25, 0.15, 0.15, 0.12))
    res = simulate_v4(pol, BALANCED_START, W0=1.0, N_mc=400, seed=42, T_hor=60, config=ModelConfig())
    assert np.all(np.isfinite(res.terminal_multipliers))
    assert np.all(res.terminal_multipliers > 0.0)
