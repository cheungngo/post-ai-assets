"""Multi-start Kelly optimization, dynamic Two-Stage optimization, robust maximin, and fine openness sweeps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .archetypes import BALANCED_START
from .model import simulate_v4
from .policies import FixedPolicy, TwoStagePolicy
from .types import ASSET_LABELS, Allocation, ModelConfig


@dataclass
class OptimizationDiagnostics:
    """Full optimizer diagnostics for scientific auditability."""

    success: bool
    algorithm: str
    n_starts: int
    best_start_name: str
    iterations: int
    function_evaluations: int
    objective_expected_log_w: float
    certainty_equivalent_mult: float
    tolerance: float
    termination_reason: str
    weight_std_across_starts: Dict[str, float]
    theta_std_across_starts: float
    horizon_quarters: int
    model_family: str


def _logits_to_alloc(x: np.ndarray) -> Allocation:
    ex = np.exp(x[:6] - np.max(x[:6]))
    w = ex / np.sum(ex)
    theta = float(1.0 / (1.0 + np.exp(-np.clip(x[6], -20.0, 20.0))))
    return Allocation.from_array(w, theta)


def _eval_fixed_obj(
    x: np.ndarray,
    init_state: Dict[str, float],
    W0: float,
    N_mc: int,
    seeds: Sequence[int],
    T_hor: int,
    config: ModelConfig,
    regime: str = "baseline",
) -> float:
    """Unrounded negative expected log-wealth averaged across optimization seeds."""
    alloc = _logits_to_alloc(x)
    policy = FixedPolicy(alloc)
    vals = []
    for sd in seeds:
        res = simulate_v4(
            policy=policy,
            init_state=init_state,
            W0=W0,
            N_mc=N_mc,
            seed=sd,
            regime=regime,
            T_hor=T_hor,
            config=config,
        )
        vals.append(float(res.raw_metrics["Expected_Log_W"]))
    return -float(np.mean(vals))


def _default_starts(seed: int = 7) -> List[Tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [
        ("equal_weight", np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.2])),
        ("v3_prior", np.array([-3.0, 0.2, 0.9, 0.8, -2.5, 0.6, -2.2])),
        ("feedback_heavy", np.array([-3.0, -0.5, 1.8, 0.4, -1.0, 0.2, -2.0])),
        ("knowledge_heavy", np.array([-3.0, -0.5, 0.4, 1.8, -1.0, 0.2, -2.5])),
        ("relational_heavy", np.array([-3.0, -0.5, 0.3, 0.3, -1.0, 1.8, -2.2])),
        ("physical_heavy", np.array([1.5, -0.5, 0.3, 0.3, -1.0, 0.2, -2.0])),
        ("random_simplex_1", np.concatenate([rng.normal(0.0, 1.0, size=6), [rng.uniform(-3.0, -0.5)]])),
        ("random_simplex_2", np.concatenate([rng.normal(0.0, 1.0, size=6), [rng.uniform(-3.0, -0.5)]])),
    ]


def optimize_kelly_multistart(
    init_state: Dict[str, float] = BALANCED_START,
    W0: float = 1.0,
    N_mc: int = 1200,
    seeds: Sequence[int] = (101, 102),
    T_hor: int = 40,
    config: Optional[ModelConfig] = None,
    regime: str = "baseline",
    n_starts: int = 6,
    method: str = "Powell",
) -> Tuple[Allocation, OptimizationDiagnostics]:
    """Multi-start Kelly optimization using unrounded raw_metrics + exact zero-weight pruning check."""
    opt_cfg = (config or ModelConfig()).to_dict()
    opt_cfg["record_mode"] = "metrics_only"
    fast_cfg = ModelConfig(**opt_cfg)

    starts = _default_starts()[:n_starts]
    best_fun = np.inf
    best_x = starts[0][1]
    best_name = starts[0][0]
    best_opt = None
    total_iter = 0
    total_fev = 0
    collected_w = []
    collected_th = []

    for start_name, x0 in starts:
        opt = minimize(
            _eval_fixed_obj,
            x0,
            args=(init_state, W0, N_mc, seeds, T_hor, fast_cfg, regime),
            method=method,
            options={"maxiter": 400, "ftol": 1e-5},
        )
        total_iter += int(getattr(opt, "nit", 0))
        total_fev += int(getattr(opt, "nfev", 0))
        al = _logits_to_alloc(opt.x)
        collected_w.append(al.as_array())
        collected_th.append(al.openness)
        if opt.fun < best_fun:
            best_fun = float(opt.fun)
            best_x = opt.x.copy()
            best_name = start_name
            best_opt = opt

    # Explicit boundary / zero-weight exclusion check (softmax cannot hit exact 0 at finite logits)
    best_alloc = _logits_to_alloc(best_x)
    w_arr = best_alloc.as_array()
    pruned_w = np.where(w_arr < 0.015, 0.0, w_arr)
    if np.sum(pruned_w) > 0.0 and np.any(w_arr < 0.015):
        pruned_w = pruned_w / np.sum(pruned_w)
        pruned_alloc = Allocation.from_array(pruned_w, best_alloc.openness)
        vals = [
            float(
                simulate_v4(
                    FixedPolicy(pruned_alloc),
                    init_state,
                    W0=W0,
                    N_mc=N_mc,
                    seed=sd,
                    regime=regime,
                    T_hor=T_hor,
                    config=fast_cfg,
                ).raw_metrics["Expected_Log_W"]
            )
            for sd in seeds
        ]
        pruned_obj = -float(np.mean(vals))
        if pruned_obj <= best_fun + 1e-4:
            best_alloc = pruned_alloc
            best_fun = min(best_fun, pruned_obj)

    w_stack = np.vstack(collected_w)
    w_std = {label: round(float(s * 100.0), 3) for label, s in zip(ASSET_LABELS, np.std(w_stack, axis=0))}
    diag = OptimizationDiagnostics(
        success=bool(best_opt.success) if best_opt is not None else False,
        algorithm=f"{method} (multi-start + zero-pruning)",
        n_starts=len(starts),
        best_start_name=best_name,
        iterations=total_iter,
        function_evaluations=total_fev,
        objective_expected_log_w=float(-best_fun),
        certainty_equivalent_mult=float(np.exp(-best_fun)),
        tolerance=1e-5,
        termination_reason=str(getattr(best_opt, "message", "ok")),
        weight_std_across_starts=w_std,
        theta_std_across_starts=round(float(np.std(collected_th) * 100.0), 3),
        horizon_quarters=T_hor,
        model_family=fast_cfg.model_family,
    )
    return best_alloc, diag


def optimize_two_stage_policy(
    base_stage1: Allocation,
    init_state: Dict[str, float] = BALANCED_START,
    W0: float = 1.0,
    N_mc: int = 1200,
    seeds: Sequence[int] = (101, 102),
    T_hor: int = 60,
    config: Optional[ModelConfig] = None,
) -> Tuple[TwoStagePolicy, Dict[str, Any]]:
    """Optimize Two-Stage policy pi = (u1, u2, theta1, theta2, M) directly for 60-quarter log-wealth."""
    opt_cfg = (config or ModelConfig()).to_dict()
    opt_cfg["record_mode"] = "metrics_only"
    fast_cfg = ModelConfig(**opt_cfg)

    def unpack(z: np.ndarray) -> TwoStagePolicy:
        # Stage 1 reuses optimized early-stage weights with tuned theta1
        th1 = float(1.0 / (1.0 + np.exp(-np.clip(z[0], -10.0, 10.0))))
        s1 = Allocation.from_array(base_stage1.as_array(), th1)
        # Stage 2 optimizes all 6 weights + theta2 + switching threshold M in [2.0, 15.0]
        ex2 = np.exp(z[1:7] - np.max(z[1:7]))
        w2 = ex2 / np.sum(ex2)
        th2 = float(1.0 / (1.0 + np.exp(-np.clip(z[7], -10.0, 10.0))))
        m_thresh = float(2.0 + 13.0 / (1.0 + np.exp(-np.clip(z[8], -10.0, 10.0))))
        s2 = Allocation.from_array(w2, th2)
        return TwoStagePolicy(stage1=s1, stage2=s2, switch_threshold=m_thresh, name="Optimized Two-Stage (60q)")

    def obj(z: np.ndarray) -> float:
        pol = unpack(z)
        vals = [
            float(
                simulate_v4(
                    pol,
                    init_state,
                    W0=W0,
                    N_mc=N_mc,
                    seed=sd,
                    T_hor=T_hor,
                    config=fast_cfg,
                ).raw_metrics["Expected_Log_W"]
            )
            for sd in seeds
        ]
        return -float(np.mean(vals))

    # Multi-start over 3 distinct switching thresholds / physical weights
    starts = [
        np.array([-2.2, 0.8, -0.5, 0.6, 0.4, -2.0, 0.4, -2.2, -1.0]),  # M ~ 5.5, P ~ 35%
        np.array([-2.2, 1.4, -0.6, 0.4, 0.3, -2.0, 0.3, -2.2, -0.2]),  # M ~ 7.8, P ~ 50%
        np.array([-2.2, -0.2, -0.4, 0.9, 0.7, -2.0, 0.6, -2.2, 0.5]),  # M ~ 10.1, P ~ 15%
    ]
    best_opt = None
    best_fun = np.inf
    for z0 in starts:
        opt = minimize(obj, z0, method="Powell", options={"maxiter": 350, "ftol": 1e-4})
        if opt.fun < best_fun:
            best_fun = float(opt.fun)
            best_opt = opt

    assert best_opt is not None
    best_pol = unpack(best_opt.x)
    info = {
        "switch_threshold_M": round(best_pol.switch_threshold, 3),
        "stage1_allocation": best_pol.stage1.to_dict(),
        "stage2_allocation": best_pol.stage2.to_dict(),
        "expected_log_w_opt_60q": round(float(-best_fun), 4),
        "ce_mult_opt_60q": round(float(np.exp(-best_fun)), 4),
        "optimizer_success": bool(best_opt.success),
    }
    return best_pol, info


def optimize_robust_maximin(
    regimes: Sequence[str] = ("baseline", "hyper_slop", "deregulation", "demand_recession", "combined_crisis"),
    init_state: Dict[str, float] = BALANCED_START,
    W0: float = 1.0,
    N_mc: int = 800,
    seed: int = 101,
    T_hor: int = 40,
    config: Optional[ModelConfig] = None,
) -> Tuple[Allocation, Dict[str, Any]]:
    """Find robust fixed policy maximizing worst-case expected log-wealth across stress regimes."""
    opt_cfg = (config or ModelConfig()).to_dict()
    opt_cfg["record_mode"] = "metrics_only"
    fast_cfg = ModelConfig(**opt_cfg)

    def obj(x: np.ndarray) -> float:
        alloc = _logits_to_alloc(x)
        pol = FixedPolicy(alloc)
        worst = np.inf
        for reg in regimes:
            res = simulate_v4(
                pol,
                init_state,
                W0=W0,
                N_mc=N_mc,
                seed=seed,
                regime=reg,
                T_hor=T_hor,
                config=fast_cfg,
            )
            worst = min(worst, float(res.raw_metrics["Expected_Log_W"]))
        return -float(worst)

    x0 = np.array([-3.0, 0.2, 0.9, 0.8, -2.5, 0.8, -2.3])
    opt = minimize(obj, x0, method="Powell", options={"maxiter": 350, "ftol": 1e-4})
    alloc = _logits_to_alloc(opt.x)
    return alloc, {
        "regimes_considered": list(regimes),
        "worst_case_expected_log_w": round(float(-opt.fun), 4),
        "worst_case_ce_mult": round(float(np.exp(-opt.fun)), 4),
        "allocation": alloc.to_dict(),
        "optimizer_success": bool(opt.success),
    }


def run_fine_openness_sweep(
    fixed_alloc: Allocation,
    thetas: Optional[Sequence[float]] = None,
    reopt_thetas: Sequence[float] = (0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50, 0.75),
    init_state: Dict[str, float] = BALANCED_START,
    N_mc: int = 2500,
    seed: int = 42,
    T_hor: int = 40,
    config: Optional[ModelConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run high-resolution fixed-allocation sweep J(theta, u*) AND reoptimized profile J*(theta)."""
    cfg = (config or ModelConfig()).to_dict()
    cfg["record_mode"] = "metrics_only"
    fast_cfg = ModelConfig(**cfg)

    grid = np.linspace(0.0, 0.85, 44) if thetas is None else np.asarray(thetas, dtype=float)
    fixed_rows = []
    for th in grid:
        al = Allocation.from_array(fixed_alloc.as_array(), float(th))
        res = simulate_v4(FixedPolicy(al), init_state, W0=1.0, N_mc=N_mc, seed=seed, T_hor=T_hor, config=fast_cfg)
        m = res.raw_metrics
        fixed_rows.append(
            {
                "Theta_Public_Pct": round(float(th) * 100.0, 2),
                "Median_Mult": round(m["Median_Mult"], 4),
                "P10_Mult": round(m["P10_Mult"], 4),
                "P90_Mult": round(m["P90_Mult"], 4),
                "CE_Mult": round(m["CE_Mult"], 4),
                "Expected_Log_W": round(m["Expected_Log_W"], 4),
                "CAGR_%": round(m["CAGR_%"], 2),
                "Distress_Prob_%": round(m["Distress_Prob_%"], 2),
                "Bankruptcy_Prob_%": round(m["Bankruptcy_Prob_%"], 2),
                "End_Purity": round(m["End_Purity"], 3),
            }
        )
    df_fixed = pd.DataFrame(fixed_rows)

    # Compute near-optimal intervals (within 2% and 5% of peak CE_Mult)
    peak_idx = int(df_fixed["CE_Mult"].idxmax())
    peak_ce = float(df_fixed.loc[peak_idx, "CE_Mult"])
    peak_theta = float(df_fixed.loc[peak_idx, "Theta_Public_Pct"])
    band_2pct = df_fixed[df_fixed["CE_Mult"] >= 0.98 * peak_ce]["Theta_Public_Pct"]
    band_5pct = df_fixed[df_fixed["CE_Mult"] >= 0.95 * peak_ce]["Theta_Public_Pct"]

    # Reoptimized profile J*(theta) = max_u E[ln(V_T/V_0)]
    reopt_rows = []
    for th in reopt_thetas:
        def obj_u(u_logits: np.ndarray) -> float:
            ex = np.exp(u_logits - np.max(u_logits))
            w = ex / np.sum(ex)
            al = Allocation.from_array(w, float(th))
            r = simulate_v4(FixedPolicy(al), init_state, W0=1.0, N_mc=800, seed=101, T_hor=T_hor, config=fast_cfg)
            return -float(r.raw_metrics["Expected_Log_W"])

        x0 = np.array([-3.0, 0.2, 0.9, 0.8, -2.0, 0.7])
        opt = minimize(obj_u, x0, method="Powell", options={"maxiter": 200, "ftol": 1e-4})
        ex = np.exp(opt.x - np.max(opt.x))
        w_opt = ex / np.sum(ex)
        al_opt = Allocation.from_array(w_opt, float(th))
        eval_res = simulate_v4(FixedPolicy(al_opt), init_state, W0=1.0, N_mc=N_mc, seed=seed, T_hor=T_hor, config=fast_cfg)
        em = eval_res.raw_metrics
        reopt_rows.append(
            {
                "Theta_Public_Pct": round(float(th) * 100.0, 2),
                "Reopt_CE_Mult": round(em["CE_Mult"], 4),
                "Reopt_Median_Mult": round(em["Median_Mult"], 4),
                "Reopt_Bankruptcy_%": round(em["Bankruptcy_Prob_%"], 2),
                "w_F_%": round(float(w_opt[2] * 100.0), 1),
                "w_K_%": round(float(w_opt[3] * 100.0), 1),
                "w_R_%": round(float(w_opt[5] * 100.0), 1),
                "w_L_%": round(float(w_opt[1] * 100.0), 1),
                "w_D_%": round(float(w_opt[4] * 100.0), 1),
            }
        )
    df_reopt = pd.DataFrame(reopt_rows)

    summary = {
        "peak_theta_pct": peak_theta,
        "peak_ce_mult": round(peak_ce, 4),
        "near_optimal_2pct_interval": [float(band_2pct.min()), float(band_2pct.max())],
        "near_optimal_5pct_interval": [float(band_5pct.min()), float(band_5pct.max())],
    }
    return df_fixed, df_reopt, summary
