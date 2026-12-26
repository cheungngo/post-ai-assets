"""Unit and statistical tests for v5.0 extensions: Model D sub-assets, Sobol indices,
24-firm multi-agent competition, empirical calibration, YAML scenario loader, and paired bootstrap.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from post_ai_economy.archetypes import BALANCED_START
from post_ai_economy.calibration import evaluate_empirical_calibration
from post_ai_economy.competition import FirmSpec, simulate_competitive_economy
from post_ai_economy.experiments import run_sobol_sensitivity
from post_ai_economy.metrics import paired_bootstrap_log_wealth_diff
from post_ai_economy.model import simulate_v5
from post_ai_economy.policies import EqualWeightPolicy, FixedPolicy
from post_ai_economy.types import Allocation, get_model_family_config, load_yaml_scenario


def test_model_d_micro_decomposed_subassets() -> None:
    cfg_d = get_model_family_config("model_d_decomposed")
    pol = FixedPolicy(Allocation(0.0, 0.12, 0.36, 0.26, 0.10, 0.16, 0.10))
    res = simulate_v5(pol, BALANCED_START, W0=1.0, N_mc=300, seed=42, T_hor=40, config=cfg_d)
    assert res.accounting_max_residual < 1e-10
    assert res.subasset_summary is not None
    # Owned distribution stock must exceed rented distribution stock after 40q under platform slop decay
    assert res.subasset_summary["D_owned_share_%"] > 55.0
    assert res.subasset_summary["G_legitimacy_median"] > 0.0
    assert res.subasset_summary["E_liability_exposure_median"] >= 0.0
    assert res.survival_curve is not None and len(res.survival_curve) == 41


def test_sobol_indices_bounds_and_ordering() -> None:
    pol = FixedPolicy(Allocation(0.0, 0.0, 0.45, 0.27, 0.0, 0.28, 0.10))
    df_sob = run_sobol_sensitivity(pol, n_base=24, N_mc=120, T_hor=40)
    assert len(df_sob) == 10
    assert np.all(df_sob["Sobol_First_Order_Si"] >= 0.0)
    assert np.all(df_sob["Sobol_Total_Order_STi"] <= 1.0)
    assert np.all(df_sob["Sobol_Total_Order_STi"] >= df_sob["Sobol_First_Order_Si"] - 1e-9)


def test_multi_agent_competitive_economy_invariants() -> None:
    kelly_pol = FixedPolicy(Allocation(0.0, 0.0, 0.45, 0.27, 0.0, 0.28, 0.10))
    eq_pol = EqualWeightPolicy(0.10)
    firms = [FirmSpec(i, "Kelly", kelly_pol) for i in range(4)] + [FirmSpec(4 + i, "Equal", eq_pol) for i in range(4)]
    df, macro, paths = simulate_competitive_economy(firms, T_hor=24, N_mc=80, seed=42)
    assert len(df) == 2
    assert 0.125 <= macro["terminal_HHI"] <= 1.0
    assert 0.0 <= macro["terminal_Gini"] <= 1.0
    k_ce = float(df[df["Group"] == "Kelly"]["CE_Mult"].iloc[0])
    e_ce = float(df[df["Group"] == "Equal"]["CE_Mult"].iloc[0])
    assert k_ce > e_ce


def test_empirical_calibration_diagnostics() -> None:
    df, diag = evaluate_empirical_calibration(N_mc=250, seed=42)
    assert diag["total_moments"] == 8
    assert np.all(np.isfinite(df["Z_Score_Error"]))
    assert diag["calibration_rmse_z"] <= 3.0
    assert diag["moments_within_2sd"] >= 6


def test_paired_bootstrap_crn() -> None:
    a = np.full(200, 10.0)
    b = np.full(200, 5.0)
    res = paired_bootstrap_log_wealth_diff(a, b, n_bootstrap=100)
    assert abs(res["mean_log_diff"] - np.log(2.0)) < 1e-6
    assert res["prob_a_beats_b_%"] == 100.0


def test_yaml_scenario_roundtrip() -> None:
    p = REPO_ROOT / "configs" / "baseline.yaml"
    if p.exists():
        cfg, reg = load_yaml_scenario(p)
        assert cfg.model_family in {"model_a_canonical", "model_c_calibrated", "model_d_decomposed"}
        assert reg.gamma_c > 0.0
