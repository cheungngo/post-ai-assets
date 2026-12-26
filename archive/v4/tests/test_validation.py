"""Input validation, MES semantics, metric dispersion, and unrounded objective tests."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from post_ai_economy.archetypes import BALANCED_START, ENDOWMENT_PROFILES
from post_ai_economy.metrics import compute_metrics
from post_ai_economy.model import compute_mes_threshold, simulate_v4
from post_ai_economy.policies import FixedPolicy
from post_ai_economy.types import Allocation, ModelConfig


def test_allocation_sums_to_one() -> None:
    with pytest.raises(ValueError):
        Allocation(0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.10)


def test_negative_weight_rejected() -> None:
    with pytest.raises(ValueError):
        Allocation(-0.1, 0.2, 0.3, 0.3, 0.1, 0.2, 0.10)


def test_invalid_theta_rejected() -> None:
    with pytest.raises(ValueError):
        Allocation(0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 1.25)
    with pytest.raises(ValueError):
        Allocation(0.0, 0.2, 0.2, 0.2, 0.2, 0.2, -0.05)


def test_absolute_and_relative_mes_scaling() -> None:
    cfg_abs = ModelConfig(mes_mode="absolute", mes_threshold=5.0)
    cfg_rel = ModelConfig(mes_mode="relative", mes_threshold=5.0)
    assert compute_mes_threshold(cfg_abs, 20.0) == 5.0
    assert compute_mes_threshold(cfg_rel, 20.0) == 100.0
    assert compute_mes_threshold(cfg_rel, 0.5) == 2.5


def test_zero_dispersion_metric_undefined() -> None:
    mults = np.full(100, 0.02)
    m = compute_metrics(
        terminal_mults=mults,
        ev_paths=None,
        distressed=np.ones(100, dtype=bool),
        bankrupt=np.ones(100, dtype=bool),
        time_to_failure=np.full(100, 5.0),
        purity=np.full(100, 0.10),
        T_hor=40,
    )
    assert m["Terminal_Log_Return_to_Dispersion"] is None


def test_raw_metrics_not_rounded() -> None:
    pol = FixedPolicy(Allocation(0.0, 0.05, 0.38, 0.30, 0.02, 0.25, 0.10))
    res = simulate_v4(pol, BALANCED_START, W0=1.0, N_mc=300, seed=42, T_hor=40)
    raw_val = res.raw_metrics["Expected_Log_W"]
    fmt_val = res.formatted_metrics["Expected_Log_W"]
    assert abs(raw_val - round(raw_val, 4)) > 1e-12 or raw_val == fmt_val
    assert isinstance(raw_val, float)


def test_suite_b_endowments_strictly_equalized() -> None:
    for name, state in ENDOWMENT_PROFILES.items():
        total = sum(state.values())
        assert abs(total - 1.50) < 1e-9, f"{name} sums to {total}, expected 1.50"
