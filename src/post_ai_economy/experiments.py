"""Comprehensive robustness experiments for Post-AI Economy v5.0.

Includes:
- Saltelli/Jansen variance-based Sobol First-Order (S_i) & Total-Order (S_Ti) Sensitivity Analysis
- Latin Hypercube Global Sensitivity + OAT Tornado
- Monte Carlo convergence analysis up to N = 50,000 trajectories
- 10-mechanism counterfactual ablation suite (including Pre-AI Control)
- 4 Competing Structural Model Families (A Canonical, B Conservative, C Calibrated, D Micro-Decomposed)
- 16-regime macroeconomic stress matrix + Markov stochastic regime switching
- Minimum Efficient Scale (MES) mode & transition sensitivity + 2D Stage-Transition Heatmap
- 5-sector industry calibration comparison (using Model D Micro-Decomposed)
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from .archetypes import BALANCED_START, BenchmarkEntry
from .model import simulate_v5
from .optimization import optimize_kelly_multistart
from .policies import FixedPolicy, Policy, TwoStagePolicy
from .types import (
    Allocation,
    ModelConfig,
    REGIME_LIBRARY,
    RegimeConfig,
    get_model_family_config,
)


INDUSTRY_CONFIGS: Dict[str, Dict[str, Any]] = {
    "software": {
        "description": "AI-enabled software: fast knowledge leakage, high compute leverage, low licensure moat.",
        "regime_overrides": {"gamma_c": 0.13, "gamma_s": 0.085, "leak_open_coeff": 0.65, "l_erosion": 0.10},
        "config_overrides": {"r_bandwidth_sat": 0.08, "p_lead_quarters": 0, "engine_scale": 1.98, "d_owned_invest_share": 0.75},
    },
    "professional_services": {
        "description": "Law/consulting/advisory: strong relational & private-feedback moats, tight human bandwidth.",
        "regime_overrides": {"gamma_c": 0.09, "gamma_s": 0.060, "leak_open_coeff": 0.40, "l_erosion": 0.045},
        "config_overrides": {"r_bandwidth_sat": 0.24, "p_lead_quarters": 0, "f_gain": 1.15, "d_owned_invest_share": 0.85},
    },
    "healthcare_services": {
        "description": "Regulated clinical/biotech: durable licensure shield, high malpractice exposure mitigated by insurance.",
        "regime_overrides": {"gamma_c": 0.09, "gamma_s": 0.055, "leak_open_coeff": 0.32, "l_erosion": 0.025},
        "config_overrides": {"r_bandwidth_sat": 0.14, "p_lead_quarters": 2, "static_license_scale": 0.085, "l_insurance_mitigation": 0.40},
    },
    "digital_media": {
        "description": "Publishing/creators: severe synthetic slop flood, high rented-platform churn, low licensure.",
        "regime_overrides": {"gamma_c": 0.11, "gamma_s": 0.120, "leak_open_coeff": 0.72, "l_erosion": 0.12, "d_erosion_add": 0.04},
        "config_overrides": {"r_bandwidth_sat": 0.08, "p_lead_quarters": 0, "d_owned_invest_share": 0.50},
    },
    "industrial": {
        "description": "Energy/manufacturing/logistics: higher physical tolls, 2-quarter capex lag, lower MES barrier.",
        "regime_overrides": {"gamma_c": 0.08, "gamma_s": 0.040, "leak_open_coeff": 0.30, "p_toll_mult": 1.35},
        "config_overrides": {"r_bandwidth_sat": 0.08, "p_lead_quarters": 2, "mes_threshold": 3.5},
    },
}


PARAM_SPECS = [
    ("gamma_c", "regime", 0.10, 0.03, 0.20),
    ("gamma_s", "regime", 0.065, 0.01, 0.15),
    ("leak_open_coeff", "regime", 0.48, 0.05, 0.90),
    ("l_erosion", "regime", 0.055, 0.01, 0.15),
    ("reinvest_rate", "config", 0.22, 0.08, 0.40),
    ("reinvest_exp", "config", 0.72, 0.45, 0.95),
    ("F_half", "config", 0.38, 0.12, 0.90),
    ("noise_penalty", "config", 1.65, 0.60, 2.80),
    ("mes_threshold", "config", 5.0, 2.0, 12.0),
    ("eta_compute", "config", 0.26, 0.08, 0.50),
]


def run_sobol_sensitivity(
    policy: Policy,
    n_base: int = 64,
    N_mc: int = 300,
    T_hor: int = 40,
    seed: int = 314,
    base_config: ModelConfig = ModelConfig(),
) -> pd.DataFrame:
    """Compute variance-based Saltelli/Jansen First-Order (S_i) and Total-Order (S_Ti) Sobol indices.

    Total model evaluations = n_base * (k + 2) = 64 * 12 = 768 evaluations across 10 independent inputs.
    """
    rng = np.random.default_rng(seed)
    k = len(PARAM_SPECS)

    # Two independent quasi-stratified uniform base matrices A and B of shape (n_base, k)
    A = np.zeros((n_base, k))
    B = np.zeros((n_base, k))
    for j in range(k):
        A[:, j] = (rng.permutation(n_base) + rng.random(n_base)) / n_base
        B[:, j] = (rng.permutation(n_base) + rng.random(n_base)) / n_base

    base_cfg_d = {**base_config.to_dict(), "record_mode": "metrics_only"}
    base_reg_d = asdict(REGIME_LIBRARY["baseline"])

    def eval_unit_row(u_row: np.ndarray) -> float:
        c_d = dict(base_cfg_d)
        r_d = dict(base_reg_d)
        for j, (name, target, _, lo, hi) in enumerate(PARAM_SPECS):
            val = float(lo + u_row[j] * (hi - lo))
            if target == "regime":
                r_d[name] = val
            else:
                c_d[name] = val
        res = simulate_v5(
            policy=policy,
            init_state=BALANCED_START,
            W0=1.0,
            N_mc=N_mc,
            seed=42,
            T_hor=T_hor,
            config=ModelConfig(**c_d),
            regime_override=RegimeConfig(**r_d),
        )
        return float(res.raw_metrics["Expected_Log_W"])

    f_A = np.array([eval_unit_row(A[i]) for i in range(n_base)])
    f_B = np.array([eval_unit_row(B[i]) for i in range(n_base)])
    total_var = float(np.var(np.concatenate([f_A, f_B]), ddof=1))
    total_var = max(total_var, 1e-12)

    rows = []
    for j, (name, _, bval, lo, hi) in enumerate(PARAM_SPECS):
        AB_j = A.copy()
        AB_j[:, j] = B[:, j]
        f_AB_j = np.array([eval_unit_row(AB_j[i]) for i in range(n_base)])

        # Jansen (1999) / Saltelli (2010) estimators:
        # Total-order S_Ti = E[(f(A) - f(AB_j))^2] / (2 * Var(Y))
        # First-order S_i  = 1 - E[(f(B) - f(AB_j))^2] / (2 * Var(Y))
        s_ti = float(np.mean((f_A - f_AB_j) ** 2) / (2.0 * total_var))
        s_i = float(max(0.0, 1.0 - np.mean((f_B - f_AB_j) ** 2) / (2.0 * total_var)))
        s_ti = max(s_ti, s_i)
        rows.append(
            {
                "Parameter": name,
                "Baseline": bval,
                "Range": f"[{lo}, {hi}]",
                "Sobol_First_Order_Si": round(min(1.0, s_i), 4),
                "Sobol_Total_Order_STi": round(min(1.0, s_ti), 4),
                "Interaction_Share_STi_minus_Si": round(max(0.0, min(1.0, s_ti) - min(1.0, s_i)), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("Sobol_Total_Order_STi", ascending=False).reset_index(drop=True)


def run_mc_convergence(
    policy: Policy,
    sample_sizes: Sequence[int] = (250, 500, 1000, 2500, 5000, 10000, 25000, 50000),
    T_hor: int = 40,
    seed: int = 42,
    config: ModelConfig = ModelConfig(),
) -> pd.DataFrame:
    """Measure Monte Carlo convergence and precision across sample sizes up to N = 50,000."""
    fast_cfg = ModelConfig(**{**config.to_dict(), "record_mode": "metrics_only"})
    rows = []
    for n in sample_sizes:
        res = simulate_v5(
            policy=policy,
            init_state=BALANCED_START,
            W0=1.0,
            N_mc=int(n),
            seed=seed,
            T_hor=T_hor,
            config=fast_cfg,
            compute_bootstrap=True,
        )
        m = res.raw_metrics
        rows.append(
            {
                "N_mc": int(n),
                "Median_Mult": round(m["Median_Mult"], 4),
                "Median_CI95_Low": round(m.get("Median_CI95_Low", m["Median_Mult"]), 4),
                "Median_CI95_High": round(m.get("Median_CI95_High", m["Median_Mult"]), 4),
                "Expected_Log_W": round(m["Expected_Log_W"], 5),
                "Expected_Log_W_SE": round(m["Expected_Log_W_SE"], 5),
                "CE_Mult": round(m["CE_Mult"], 4),
                "P10_Mult": round(m["P10_Mult"], 4),
                "P90_Mult": round(m["P90_Mult"], 4),
                "Bankruptcy_Count": int(m["Bankruptcy_Count"]),
                "Bankruptcy_Prob_%": round(m["Bankruptcy_Prob_%"], 4),
                "Bankruptcy_95_Upper_%": round(m["Bankruptcy_95_Upper_%"], 4),
            }
        )
    return pd.DataFrame(rows)


def run_global_sensitivity_lhs(
    policy: Policy,
    n_samples: int = 160,
    N_mc: int = 500,
    T_hor: int = 40,
    seed: int = 77,
    base_config: ModelConfig = ModelConfig(),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Latin Hypercube global sensitivity analysis + OAT tornado across 10 key parameters."""
    rng = np.random.default_rng(seed)
    k = len(PARAM_SPECS)
    lhs = np.zeros((n_samples, k))
    for j in range(k):
        lhs[:, j] = (rng.permutation(n_samples) + rng.random(n_samples)) / n_samples

    base_cfg_d = {**base_config.to_dict(), "record_mode": "metrics_only"}
    base_reg_d = asdict(REGIME_LIBRARY["baseline"])

    sample_rows = []
    for i in range(n_samples):
        c_d = dict(base_cfg_d)
        r_d = dict(base_reg_d)
        row: Dict[str, float] = {}
        for j, (name, target, _, lo, hi) in enumerate(PARAM_SPECS):
            val = float(lo + lhs[i, j] * (hi - lo))
            row[name] = val
            if target == "regime":
                r_d[name] = val
            else:
                c_d[name] = val
        res = simulate_v5(
            policy=policy,
            init_state=BALANCED_START,
            W0=1.0,
            N_mc=N_mc,
            seed=42,
            T_hor=T_hor,
            config=ModelConfig(**c_d),
            regime_override=RegimeConfig(**r_d),
        )
        row["Expected_Log_W"] = float(res.raw_metrics["Expected_Log_W"])
        row["CE_Mult"] = float(res.raw_metrics["CE_Mult"])
        row["Bankruptcy_Prob_%"] = float(res.raw_metrics["Bankruptcy_Prob_%"])
        sample_rows.append(row)

    df_samples = pd.DataFrame(sample_rows)
    base_res = simulate_v5(policy, BALANCED_START, W0=1.0, N_mc=N_mc, seed=42, T_hor=T_hor, config=ModelConfig(**base_cfg_d))
    base_log_w = float(base_res.raw_metrics["Expected_Log_W"])

    ranking_rows = []
    for name, target, bval, lo, hi in PARAM_SPECS:
        rho, pval = spearmanr(df_samples[name], df_samples["Expected_Log_W"])
        oat_vals = []
        for extreme in (lo, hi):
            c_d = dict(base_cfg_d)
            r_d = dict(base_reg_d)
            if target == "regime":
                r_d[name] = extreme
            else:
                c_d[name] = extreme
            r_ext = simulate_v5(policy, BALANCED_START, W0=1.0, N_mc=N_mc, seed=42, T_hor=T_hor, config=ModelConfig(**c_d), regime_override=RegimeConfig(**r_d))
            oat_vals.append(float(r_ext.raw_metrics["Expected_Log_W"]))

        ranking_rows.append(
            {
                "Parameter": name,
                "Baseline": bval,
                "Low": lo,
                "High": hi,
                "Spearman_Rho": round(float(rho), 4),
                "Abs_Spearman_Rho": round(abs(float(rho)), 4),
                "P_Value": round(float(pval), 6),
                "OAT_Low_LogW": round(oat_vals[0], 4),
                "OAT_High_LogW": round(oat_vals[1], 4),
                "OAT_Swing_LogW": round(abs(oat_vals[1] - oat_vals[0]), 4),
                "Base_LogW": round(base_log_w, 4),
            }
        )
    return pd.DataFrame(ranking_rows).sort_values("Abs_Spearman_Rho", ascending=False).reset_index(drop=True), df_samples


def run_mechanism_ablations(
    policy: Policy,
    N_mc: int = 2500,
    T_hor: int = 40,
    seed: int = 42,
    base_config: ModelConfig = ModelConfig(),
) -> pd.DataFrame:
    """Remove one mechanism at a time and quantify impact on Expected Log-Wealth and Survival."""
    base_d = {**base_config.to_dict(), "record_mode": "metrics_only"}
    base_res = simulate_v5(policy, BALANCED_START, W0=1.0, N_mc=N_mc, seed=seed, T_hor=T_hor, config=ModelConfig(**base_d))
    base_m = base_res.raw_metrics

    ablations = [
        ("Full v5.0 Baseline", {}),
        ("No Knowledge Leakage", {"enable_leakage": False}),
        ("No Public Credibility Effect", {"enable_proof_cred": False}),
        ("No Synthetic Slop Growth", {"enable_slop_growth": False}),
        ("No Feedback Purity Mechanism", {"enable_feedback_purity": False}),
        ("No Relational Moat", {"enable_relational_moat": False}),
        ("No Physical MES Threshold", {"enable_mes_threshold": False}),
        ("No Liability Tail Shocks", {"enable_liability_shocks": False}),
        ("No Knowledge Contamination", {"enable_knowledge_contamination": False}),
        ("No Asset Complementarity (Additive)", {"enable_complementarity": False}),
        ("No AI Cost Decline (Pre-AI Control)", {"enable_ai_cost_decline": False}),
    ]

    rows = []
    for label, overrides in ablations:
        cfg_d = {**base_d, **overrides}
        res = simulate_v5(policy, BALANCED_START, W0=1.0, N_mc=N_mc, seed=seed, T_hor=T_hor, config=ModelConfig(**cfg_d))
        m = res.raw_metrics
        rows.append(
            {
                "Ablation": label,
                "Median_Mult": round(m["Median_Mult"], 3),
                "CE_Mult": round(m["CE_Mult"], 3),
                "Expected_Log_W": round(m["Expected_Log_W"], 4),
                "Delta_Log_W": round(m["Expected_Log_W"] - base_m["Expected_Log_W"], 4),
                "Bankruptcy_Prob_%": round(m["Bankruptcy_Prob_%"], 2),
                "End_Purity": round(m["End_Purity"], 3),
            }
        )
    return pd.DataFrame(rows)


def run_structural_model_comparison(
    N_mc_opt: int = 800,
    N_mc_eval: int = 5000,
    T_hor: int = 40,
) -> pd.DataFrame:
    """Compare optimal Kelly portfolios and outcomes across all 4 structural models (A, B, C, D)."""
    rows = []
    for fam in ("model_a_canonical", "model_b_conservative", "model_c_calibrated", "model_d_decomposed"):
        cfg = get_model_family_config(fam)
        alloc, diag = optimize_kelly_multistart(
            N_mc_train=N_mc_opt,
            train_seeds=(101,),
            val_seeds=(201, 202),
            test_seeds=(301,),
            N_mc_val=1200,
            N_mc_test=N_mc_eval,
            T_hor=T_hor,
            config=cfg,
            n_starts=3,
        )
        eval_res = simulate_v5(
            FixedPolicy(alloc),
            BALANCED_START,
            W0=1.0,
            N_mc=N_mc_eval,
            seed=301,
            T_hor=T_hor,
            config=cfg,
            compute_bootstrap=True,
        )
        m = eval_res.raw_metrics
        rows.append(
            {
                "Model_Family": fam,
                "w_P_%": round(alloc.physical * 100.0, 2),
                "w_L_%": round(alloc.institutional * 100.0, 2),
                "w_F_%": round(alloc.feedback * 100.0, 2),
                "w_K_%": round(alloc.knowledge * 100.0, 2),
                "w_D_%": round(alloc.distribution * 100.0, 2),
                "w_R_%": round(alloc.relational * 100.0, 2),
                "theta_star_%": round(alloc.openness * 100.0, 2),
                "Median_Mult": round(m["Median_Mult"], 3),
                "CE_Mult": round(m["CE_Mult"], 3),
                "Expected_Log_W": round(m["Expected_Log_W"], 4),
                "CAGR_%": round(m["CAGR_%"], 2),
                "Bankruptcy_Prob_%": round(m["Bankruptcy_Prob_%"], 2),
                "End_Purity": round(m["End_Purity"], 3),
            }
        )
    return pd.DataFrame(rows)


def run_16_regime_stress_and_markov(
    entries: List[BenchmarkEntry],
    N_mc: int = 1500,
    seed: int = 42,
    T_hor: int = 40,
    config: ModelConfig = ModelConfig(),
) -> pd.DataFrame:
    """Evaluate key strategies across all 16 regimes plus stochastic Markov regime switching."""
    cfg_d = {**config.to_dict(), "record_mode": "metrics_only"}
    base_cfg = ModelConfig(**cfg_d)
    markov_cfg = ModelConfig(**{**cfg_d, "enable_regime_switching": True})

    rows = []
    for reg_name in list(REGIME_LIBRARY.keys()) + ["markov_switching"]:
        row: Dict[str, Any] = {"Regime": reg_name}
        for entry in entries:
            use_cfg = markov_cfg if reg_name == "markov_switching" else base_cfg
            use_reg = "baseline" if reg_name == "markov_switching" else reg_name
            res = simulate_v5(
                policy=entry.policy,
                init_state=entry.init_state,
                W0=entry.W0,
                is_worker=entry.is_worker,
                N_mc=N_mc,
                seed=seed,
                regime=use_reg,
                T_hor=T_hor,
                config=use_cfg,
            )
            short = entry.name.split(".")[0].strip()
            row[f"{short}_CE"] = round(res.raw_metrics["CE_Mult"], 3)
            row[f"{short}_Bankrupt_%"] = round(res.raw_metrics["Bankruptcy_Prob_%"], 2)
        rows.append(row)
    return pd.DataFrame(rows)


def run_mes_sensitivity_and_grid(
    fixed_60: Policy,
    two_stage_opt: TwoStagePolicy,
    stage1_alloc: Allocation,
    N_mc: int = 2000,
    seed: int = 42,
    T_hor: int = 60,
    base_config: ModelConfig = ModelConfig(),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Test 15-year Two-Stage across 8 MES modes AND sweep 2D (Switch Threshold M x Stage-2 Physical Weight)."""
    base_d = {**base_config.to_dict(), "record_mode": "metrics_only"}

    rows = []
    for mes_mode in ("absolute", "relative"):
        for mes_trans in ("hard", "smooth", "continuous", "none"):
            cfg = ModelConfig(**{**base_d, "mes_mode": mes_mode, "mes_transition": mes_trans})
            r_fix = simulate_v5(fixed_60, BALANCED_START, W0=1.0, N_mc=N_mc, seed=seed, T_hor=T_hor, config=cfg)
            r_ts = simulate_v5(two_stage_opt, BALANCED_START, W0=1.0, N_mc=N_mc, seed=seed, T_hor=T_hor, config=cfg)
            rows.append(
                {
                    "MES_Mode": mes_mode,
                    "MES_Transition": mes_trans,
                    "Fixed60_Median": round(r_fix.raw_metrics["Median_Mult"], 3),
                    "Fixed60_CE": round(r_fix.raw_metrics["CE_Mult"], 3),
                    "Fixed60_P10": round(r_fix.raw_metrics["P10_Mult"], 3),
                    "TwoStage_Median": round(r_ts.raw_metrics["Median_Mult"], 3),
                    "TwoStage_CE": round(r_ts.raw_metrics["CE_Mult"], 3),
                    "TwoStage_P10": round(r_ts.raw_metrics["P10_Mult"], 3),
                    "Delta_CE_TwoStage_minus_Fixed": round(r_ts.raw_metrics["CE_Mult"] - r_fix.raw_metrics["CE_Mult"], 3),
                }
            )

    # 2D Transition Heatmap: M in [3, 5, 8, 11, 14] x u_P2 in [0.0, 0.20, 0.40, 0.60, 0.80]
    grid_cfg = ModelConfig(**base_d)
    grid_rows = []
    base_non_p = np.array([0.0, 0.02, 0.44, 0.27, 0.0, 0.27])
    base_non_p = base_non_p / np.sum(base_non_p)
    for m_val in (3.0, 5.0, 8.0, 11.0, 14.0):
        for p_wt in (0.0, 0.20, 0.40, 0.60, 0.80):
            w2 = (1.0 - p_wt) * base_non_p
            w2[0] = p_wt
            pol = TwoStagePolicy(stage1=stage1_alloc, stage2=Allocation.from_array(w2, 0.10), switch_threshold=m_val)
            r = simulate_v5(pol, BALANCED_START, W0=1.0, N_mc=800, seed=seed, T_hor=T_hor, config=grid_cfg)
            grid_rows.append(
                {
                    "Switch_Threshold_M": m_val,
                    "Stage2_Physical_Pct": round(p_wt * 100.0, 1),
                    "CE_Mult_15yr": round(r.raw_metrics["CE_Mult"], 2),
                    "Bankruptcy_%": round(r.raw_metrics["Bankruptcy_Prob_%"], 2),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(grid_rows)


def run_industry_calibrations(
    N_mc_opt: int = 600,
    N_mc_eval: int = 2000,
    T_hor: int = 40,
) -> pd.DataFrame:
    """Optimize and evaluate Kelly portfolios across 5 sectors using Model D (Micro-Decomposed)."""
    rows = []
    for sector, spec in INDUSTRY_CONFIGS.items():
        cfg = get_model_family_config("model_d_decomposed", **spec["config_overrides"])
        reg = RegimeConfig(name=sector, **spec["regime_overrides"])
        fast_cfg = ModelConfig(**{**cfg.to_dict(), "record_mode": "metrics_only"})

        def obj(x: np.ndarray) -> float:
            ex = np.exp(x[:6] - np.max(x[:6]))
            w = ex / np.sum(ex)
            th = float(1.0 / (1.0 + np.exp(-np.clip(x[6], -20.0, 20.0))))
            r = simulate_v5(
                FixedPolicy(Allocation.from_array(w, th)),
                BALANCED_START,
                W0=1.0,
                N_mc=N_mc_opt,
                seed=101,
                T_hor=T_hor,
                config=fast_cfg,
                regime_override=reg,
            )
            return -float(r.raw_metrics["Expected_Log_W"])

        x0 = np.array([-2.0, 0.2, 0.9, 0.8, -0.8, 0.7, -2.2])
        opt = minimize(obj, x0, method="Powell", options={"maxiter": 140, "ftol": 1e-4})
        ex = np.exp(opt.x[:6] - np.max(opt.x[:6]))
        w = ex / np.sum(ex)
        th = float(1.0 / (1.0 + np.exp(-np.clip(opt.x[6], -20.0, 20.0))))
        alloc = Allocation.from_array(w, th)

        ev = simulate_v5(
            FixedPolicy(alloc),
            BALANCED_START,
            W0=1.0,
            N_mc=N_mc_eval,
            seed=301,
            T_hor=T_hor,
            config=cfg,
            regime_override=reg,
        )
        m = ev.raw_metrics
        sub = ev.subasset_summary or {}
        rows.append(
            {
                "Industry": sector,
                "w_P_%": round(alloc.physical * 100.0, 1),
                "w_L_%": round(alloc.institutional * 100.0, 1),
                "w_F_%": round(alloc.feedback * 100.0, 1),
                "w_K_%": round(alloc.knowledge * 100.0, 1),
                "w_D_%": round(alloc.distribution * 100.0, 1),
                "w_R_%": round(alloc.relational * 100.0, 1),
                "theta_star_%": round(alloc.openness * 100.0, 1),
                "D_Owned_Stock_Share_%": round(sub.get("D_owned_share_%", 0.0), 1),
                "Median_Mult": round(m["Median_Mult"], 2),
                "CE_Mult": round(m["CE_Mult"], 2),
                "CAGR_%": round(m["CAGR_%"], 1),
                "Bankruptcy_%": round(m["Bankruptcy_Prob_%"], 2),
            }
        )
    return pd.DataFrame(rows)
