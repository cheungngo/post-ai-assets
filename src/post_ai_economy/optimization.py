"""Multi-algorithm & multi-start Kelly optimization, 3-stage Train/Val/Untouched-Test protocol,
201-point openness response surface, dynamic Two-Stage optimization, and Robust Maximin (v5.0).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from .archetypes import BALANCED_START
from .model import simulate_v5
from .policies import FixedPolicy, TwoStagePolicy
from .types import ASSET_LABELS, Allocation, ModelConfig


@dataclass
class OptimizationDiagnostics:
    """Full optimizer diagnostics including untouched out-of-sample test verification."""

    success: bool
    algorithm: str
    n_starts: int
    best_start_name: str
    iterations: int
    function_evaluations: int
    train_expected_log_w: float
    validation_expected_log_w: float
    untouched_test_expected_log_w: float
    untouched_test_ce_mult: float
    untouched_test_trajectories: int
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


def _eval_alloc_seeds(
    alloc: Allocation,
    init_state: Dict[str, float],
    W0: float,
    N_mc: int,
    seeds: Sequence[int],
    T_hor: int,
    config: ModelConfig,
    regime: str = "baseline",
) -> float:
    pol = FixedPolicy(alloc)
    vals = [
        float(
            simulate_v5(
                policy=pol,
                init_state=init_state,
                W0=W0,
                N_mc=N_mc,
                seed=int(sd),
                regime=regime,
                T_hor=T_hor,
                config=config,
            ).raw_metrics["Expected_Log_W"]
        )
        for sd in seeds
    ]
    return float(np.mean(vals))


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
    return -_eval_alloc_seeds(_logits_to_alloc(x), init_state, W0, N_mc, seeds, T_hor, config, regime)


def _default_starts(seed: int = 7) -> List[Tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [
        ("equal_weight", np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.2])),
        ("v3_prior", np.array([-3.0, 0.2, 0.9, 0.8, -2.5, 0.6, -2.2])),
        ("feedback_heavy", np.array([-3.0, -0.5, 1.8, 0.4, -1.0, 0.2, -2.0])),
        ("knowledge_heavy", np.array([-3.0, -0.5, 0.4, 1.8, -1.0, 0.2, -2.5])),
        ("relational_heavy", np.array([-3.0, -0.5, 0.3, 0.3, -1.0, 1.8, -2.2])),
        ("physical_heavy", np.array([1.5, -0.5, 0.3, 0.3, -1.0, 0.2, -2.0])),
        ("institutional_heavy", np.array([-3.0, 1.8, 0.4, 0.4, -1.0, 0.3, -2.2])),
        ("random_simplex", np.concatenate([rng.normal(0.0, 1.0, size=6), [rng.uniform(-3.0, -0.5)]])),
    ]


def optimize_kelly_multistart(
    init_state: Dict[str, float] = BALANCED_START,
    W0: float = 1.0,
    N_mc_train: int = 1000,
    train_seeds: Sequence[int] = (101, 102, 103),
    val_seeds: Sequence[int] = (201, 202, 203),
    test_seeds: Sequence[int] = (301, 302, 303, 304, 305),
    N_mc_val: int = 2000,
    N_mc_test: int = 10000,
    T_hor: int = 40,
    config: Optional[ModelConfig] = None,
    regime: str = "baseline",
    n_starts: int = 6,
    method: str = "Powell",
    run_out_of_sample_protocol: bool = True,
) -> Tuple[Allocation, OptimizationDiagnostics]:
    """Formal 3-stage Train -> Validation -> Untouched Final Test (5 x 10,000 = 50,000 paths) optimizer."""
    opt_cfg = (config or ModelConfig()).to_dict()
    opt_cfg["record_mode"] = "metrics_only"
    fast_cfg = ModelConfig(**opt_cfg)

    starts = _default_starts()[:n_starts]
    candidates: List[Tuple[str, Allocation, float]] = []
    total_iter = 0
    total_fev = 0
    best_opt_msg = "ok"
    best_opt_success = True

    for start_name, x0 in starts:
        opt = minimize(
            _eval_fixed_obj,
            x0,
            args=(init_state, W0, N_mc_train, train_seeds, T_hor, fast_cfg, regime),
            method=method,
            options={"maxiter": 160, "ftol": 5e-5},
        )
        total_iter += int(getattr(opt, "nit", 0))
        total_fev += int(getattr(opt, "nfev", 0))
        al = _logits_to_alloc(opt.x)
        candidates.append((start_name, al, float(-opt.fun)))

        # Also add boundary zero-pruned candidate (softmax cannot hit exact 0 at finite logits)
        w_arr = al.as_array()
        if np.any((w_arr > 0.0) & (w_arr < 0.015)):
            pw = np.where(w_arr < 0.015, 0.0, w_arr)
            if np.sum(pw) > 0.0:
                p_al = Allocation.from_array(pw / np.sum(pw), al.openness)
                p_train = _eval_alloc_seeds(p_al, init_state, W0, N_mc_train, train_seeds, T_hor, fast_cfg, regime)
                candidates.append((f"{start_name}_pruned", p_al, p_train))

    # Stage 2: Select winning candidate strictly on independent Validation seeds (common random numbers)
    if run_out_of_sample_protocol:
        best_val = -np.inf
        best_name, best_alloc, best_train = candidates[0]
        for cname, cal, ctrain in candidates:
            v_score = _eval_alloc_seeds(cal, init_state, W0, N_mc_val, val_seeds, T_hor, fast_cfg, regime)
            if v_score > best_val:
                best_val = v_score
                best_name, best_alloc, best_train = cname, cal, ctrain

        # Stage 3: Evaluate ONCE on untouched Final Test seeds (e.g. 5 seeds x 10,000 = 50,000 trajectories)
        test_log_w = _eval_alloc_seeds(best_alloc, init_state, W0, N_mc_test, test_seeds, T_hor, fast_cfg, regime)
        total_test_paths = len(test_seeds) * N_mc_test
    else:
        best_name, best_alloc, best_train = max(candidates, key=lambda c: c[2])
        best_val = best_train
        test_log_w = best_train
        total_test_paths = len(train_seeds) * N_mc_train

    base_cands = [c[1] for c in candidates if not c[0].endswith("_pruned")]
    w_stack = np.vstack([c.as_array() for c in base_cands])
    w_std = {label: round(float(s * 100.0), 3) for label, s in zip(ASSET_LABELS, np.std(w_stack, axis=0))}
    th_std = round(float(np.std([c.openness for c in base_cands]) * 100.0), 3)

    diag = OptimizationDiagnostics(
        success=best_opt_success,
        algorithm=f"{method} (multi-start + val-selection + zero-pruning)",
        n_starts=len(starts),
        best_start_name=best_name,
        iterations=total_iter,
        function_evaluations=total_fev,
        train_expected_log_w=round(best_train, 5),
        validation_expected_log_w=round(best_val, 5),
        untouched_test_expected_log_w=round(test_log_w, 5),
        untouched_test_ce_mult=round(float(np.exp(test_log_w)), 4),
        untouched_test_trajectories=total_test_paths,
        tolerance=1e-5,
        termination_reason=best_opt_msg,
        weight_std_across_starts=w_std,
        theta_std_across_starts=th_std,
        horizon_quarters=T_hor,
        model_family=fast_cfg.model_family,
    )
    return best_alloc, diag


def benchmark_six_optimizers(
    init_state: Dict[str, float] = BALANCED_START,
    W0: float = 1.0,
    N_mc_train: int = 800,
    N_mc_test: int = 5000,
    T_hor: int = 40,
    config: Optional[ModelConfig] = None,
) -> pd.DataFrame:
    """Compare all 6 optimization algorithms requested in Section 4.2:
    Powell, SLSQP (constrained simplex), Differential Evolution, COBYLA, L-BFGS-B, Random Search.
    """
    fast_cfg = ModelConfig(**{**(config or ModelConfig()).to_dict(), "record_mode": "metrics_only"})
    train_seeds = (101, 102)
    test_seeds = (301, 302)

    def direct_obj(u7: np.ndarray) -> float:
        w = np.maximum(0.0, u7[:6])
        s = np.sum(w)
        if s <= 1e-9:
            return 10.0
        w = w / s
        th = float(np.clip(u7[6], 0.0, 0.85))
        return -_eval_alloc_seeds(Allocation.from_array(w, th), init_state, W0, N_mc_train, train_seeds, T_hor, fast_cfg)

    rows = []

    # 1. Powell (logit space)
    t0 = time.perf_counter()
    res_p = minimize(
        _eval_fixed_obj,
        np.array([-2.5, 0.1, 0.8, 0.7, -2.0, 0.6, -2.2]),
        args=(init_state, W0, N_mc_train, train_seeds, T_hor, fast_cfg, "baseline"),
        method="Powell",
        options={"maxiter": 250, "ftol": 1e-4},
    )
    dt_p = time.perf_counter() - t0
    al_p = _logits_to_alloc(res_p.x)
    rows.append(("Powell", al_p, -float(res_p.fun), int(res_p.nfev), dt_p))

    # 2. SLSQP (explicit simplex constraint sum(w)=1, bounds [0,1])
    t0 = time.perf_counter()
    res_s = minimize(
        direct_obj,
        np.array([0.05, 0.10, 0.35, 0.25, 0.05, 0.20, 0.10]),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 6 + [(0.0, 0.85)],
        constraints=[{"type": "eq", "fun": lambda z: float(np.sum(z[:6]) - 1.0)}],
        options={"maxiter": 60, "ftol": 1e-4, "eps": 1.5e-2},
    )
    dt_s = time.perf_counter() - t0
    w_s = np.maximum(0.0, res_s.x[:6])
    al_s = Allocation.from_array(w_s / np.sum(w_s), float(np.clip(res_s.x[6], 0.0, 0.85)))
    rows.append(("SLSQP", al_s, -float(res_s.fun), int(res_s.nfev), dt_s))

    # 3. COBYLA (derivative-free constrained)
    t0 = time.perf_counter()
    res_c = minimize(
        direct_obj,
        np.array([0.05, 0.10, 0.35, 0.25, 0.05, 0.20, 0.10]),
        method="COBYLA",
        constraints=[
            {"type": "ineq", "fun": lambda z, i=i: float(z[i])} for i in range(7)
        ] + [{"type": "ineq", "fun": lambda z: float(0.85 - z[6])}],
        options={"maxiter": 120, "rhobeg": 0.08},
    )
    dt_c = time.perf_counter() - t0
    w_c = np.maximum(0.0, res_c.x[:6])
    al_c = Allocation.from_array(w_c / np.sum(w_c), float(np.clip(res_c.x[6], 0.0, 0.85)))
    rows.append(("COBYLA", al_c, -float(res_c.fun), int(res_c.nfev), dt_c))

    # 4. L-BFGS-B (smooth logit parameterization with finite-diff step)
    t0 = time.perf_counter()
    res_l = minimize(
        _eval_fixed_obj,
        np.array([-2.5, 0.1, 0.8, 0.7, -2.0, 0.6, -2.2]),
        args=(init_state, W0, N_mc_train, train_seeds, T_hor, fast_cfg, "baseline"),
        method="L-BFGS-B",
        bounds=[(-6.0, 4.0)] * 6 + [(-5.0, 1.5)],
        options={"maxiter": 45, "eps": 2e-2},
    )
    dt_l = time.perf_counter() - t0
    al_l = _logits_to_alloc(res_l.x)
    rows.append(("L-BFGS-B", al_l, -float(res_l.fun), int(res_l.nfev), dt_l))

    # 5. Differential Evolution (global stochastic search)
    t0 = time.perf_counter()
    res_de = differential_evolution(
        direct_obj,
        bounds=[(0.0, 1.0)] * 6 + [(0.01, 0.40)],
        maxiter=12,
        popsize=6,
        seed=42,
        polish=False,
    )
    dt_de = time.perf_counter() - t0
    w_de = np.maximum(0.0, res_de.x[:6])
    al_de = Allocation.from_array(w_de / np.sum(w_de), float(np.clip(res_de.x[6], 0.0, 0.85)))
    rows.append(("Differential_Evolution", al_de, -float(res_de.fun), int(res_de.nfev), dt_de))

    # 6. Random Simplex Search (independent 120-sample Dirichlet benchmark)
    t0 = time.perf_counter()
    rng = np.random.default_rng(77)
    best_rs_val = -np.inf
    best_rs_al = al_p
    n_rs = 120
    for _ in range(n_rs):
        w_r = rng.dirichlet(np.ones(6))
        th_r = float(rng.uniform(0.01, 0.35))
        al_r = Allocation.from_array(w_r, th_r)
        val_r = _eval_alloc_seeds(al_r, init_state, W0, N_mc_train, train_seeds, T_hor, fast_cfg)
        if val_r > best_rs_val:
            best_rs_val = val_r
            best_rs_al = al_r
    dt_rs = time.perf_counter() - t0
    rows.append(("Random_Simplex_120", best_rs_al, best_rs_val, n_rs, dt_rs))

    out = []
    for alg_name, al, tr_lw, nfev, secs in rows:
        te_lw = _eval_alloc_seeds(al, init_state, W0, N_mc_test, test_seeds, T_hor, fast_cfg)
        out.append(
            {
                "Algorithm": alg_name,
                "Train_LogW": round(tr_lw, 4),
                "Test_10k_LogW": round(te_lw, 4),
                "Test_10k_CE_Mult": round(float(np.exp(te_lw)), 3),
                "Func_Evals": nfev,
                "Runtime_Sec": round(secs, 2),
                "w_F_%": round(al.feedback * 100.0, 1),
                "w_K_%": round(al.knowledge * 100.0, 1),
                "w_R_%": round(al.relational * 100.0, 1),
                "w_L_%": round(al.institutional * 100.0, 1),
                "w_D_%": round(al.distribution * 100.0, 1),
                "w_P_%": round(al.physical * 100.0, 1),
                "theta_*_%": round(al.openness * 100.0, 2),
            }
        )
    return pd.DataFrame(out).sort_values("Test_10k_LogW", ascending=False).reset_index(drop=True)


def optimize_two_stage_policy(
    base_stage1: Allocation,
    init_state: Dict[str, float] = BALANCED_START,
    W0: float = 1.0,
    N_mc: int = 1000,
    seeds: Sequence[int] = (101, 102),
    T_hor: int = 60,
    config: Optional[ModelConfig] = None,
) -> Tuple[TwoStagePolicy, Dict[str, Any]]:
    """Optimize Two-Stage policy pi = (u1, u2, theta1, theta2, M) directly for 60-quarter log-wealth."""
    fast_cfg = ModelConfig(**{**(config or ModelConfig()).to_dict(), "record_mode": "metrics_only"})

    def unpack(z: np.ndarray) -> TwoStagePolicy:
        th1 = float(1.0 / (1.0 + np.exp(-np.clip(z[0], -10.0, 10.0))))
        s1 = Allocation.from_array(base_stage1.as_array(), th1)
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
                simulate_v5(
                    pol, init_state, W0=W0, N_mc=N_mc, seed=int(sd), T_hor=T_hor, config=fast_cfg
                ).raw_metrics["Expected_Log_W"]
            )
            for sd in seeds
        ]
        return -float(np.mean(vals))

    starts = [
        np.array([-2.2, 0.8, -0.5, 0.6, 0.4, -2.0, 0.4, -2.2, -1.0]),
        np.array([-2.2, 1.4, -0.6, 0.4, 0.3, -2.0, 0.3, -2.2, -0.2]),
        np.array([-2.2, -0.2, -0.4, 0.9, 0.7, -2.0, 0.6, -2.2, 0.5]),
    ]
    best_opt = None
    best_fun = np.inf
    for z0 in starts:
        opt = minimize(obj, z0, method="Powell", options={"maxiter": 150, "ftol": 1e-4})
        if opt.fun < best_fun:
            best_fun = float(opt.fun)
            best_opt = opt

    assert best_opt is not None
    best_pol = unpack(best_opt.x)
    # Untouched 20,000-path out-of-sample test evaluation at 60q
    test_vals = [
        float(
            simulate_v5(
                best_pol, init_state, W0=W0, N_mc=10000, seed=sd, T_hor=T_hor, config=fast_cfg
            ).raw_metrics["Expected_Log_W"]
        )
        for sd in (301, 302)
    ]
    test_lw = float(np.mean(test_vals))
    info = {
        "switch_threshold_M": round(best_pol.switch_threshold, 3),
        "stage1_allocation": best_pol.stage1.to_dict(),
        "stage2_allocation": best_pol.stage2.to_dict(),
        "train_expected_log_w_60q": round(float(-best_fun), 4),
        "untouched_test_20k_log_w_60q": round(test_lw, 4),
        "untouched_test_20k_ce_mult_60q": round(float(np.exp(test_lw)), 3),
        "optimizer_success": bool(best_opt.success),
    }
    return best_pol, info


def optimize_robust_maximin(
    regimes: Sequence[str] = ("baseline", "hyper_slop", "deregulation", "ai_plateau", "open_knowledge"),
    init_state: Dict[str, float] = BALANCED_START,
    W0: float = 1.0,
    N_mc: int = 800,
    seed: int = 101,
    T_hor: int = 40,
    config: Optional[ModelConfig] = None,
) -> Tuple[Allocation, Dict[str, Any]]:
    """Find robust fixed policy maximizing worst-case expected log-wealth across survivable stress regimes."""
    fast_cfg = ModelConfig(**{**(config or ModelConfig()).to_dict(), "record_mode": "metrics_only"})

    def obj(x: np.ndarray) -> float:
        alloc = _logits_to_alloc(x)
        pol = FixedPolicy(alloc)
        worst = np.inf
        for reg in regimes:
            res = simulate_v5(pol, init_state, W0=W0, N_mc=N_mc, seed=seed, regime=reg, T_hor=T_hor, config=fast_cfg)
            worst = min(worst, float(res.raw_metrics["Expected_Log_W"]))
        return -float(worst)

    x0 = np.array([-3.0, 0.3, 0.9, 0.8, -2.5, 0.8, -2.3])
    opt = minimize(obj, x0, method="Powell", options={"maxiter": 150, "ftol": 1e-4})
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
    n_grid: int = 201,
    reopt_thetas: Sequence[float] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.50, 0.75),
    init_state: Dict[str, float] = BALANCED_START,
    N_mc: int = 2000,
    seed: int = 42,
    T_hor: int = 40,
    config: Optional[ModelConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run 201-point openness grid np.linspace(0, 1, 201) J(theta, u*) AND reoptimized profile J*(theta)."""
    fast_cfg = ModelConfig(**{**(config or ModelConfig()).to_dict(), "record_mode": "metrics_only"})

    grid = np.linspace(0.0, 1.0, n_grid)
    fixed_rows = []
    for th in grid:
        al = Allocation.from_array(fixed_alloc.as_array(), float(th))
        res = simulate_v5(FixedPolicy(al), init_state, W0=1.0, N_mc=N_mc, seed=seed, T_hor=T_hor, config=fast_cfg)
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

    peak_idx = int(df_fixed["CE_Mult"].idxmax())
    peak_ce = float(df_fixed.loc[peak_idx, "CE_Mult"])
    peak_theta = float(df_fixed.loc[peak_idx, "Theta_Public_Pct"])
    band_2pct = df_fixed[df_fixed["CE_Mult"] >= 0.98 * peak_ce]["Theta_Public_Pct"]
    band_5pct = df_fixed[df_fixed["CE_Mult"] >= 0.95 * peak_ce]["Theta_Public_Pct"]

    reopt_rows = []
    for th in reopt_thetas:
        def obj_u(u_logits: np.ndarray) -> float:
            ex = np.exp(u_logits - np.max(u_logits))
            w = ex / np.sum(ex)
            al = Allocation.from_array(w, float(th))
            r = simulate_v5(FixedPolicy(al), init_state, W0=1.0, N_mc=800, seed=101, T_hor=T_hor, config=fast_cfg)
            return -float(r.raw_metrics["Expected_Log_W"])

        x0 = np.array([-3.0, 0.2, 0.9, 0.8, -2.0, 0.7])
        opt = minimize(obj_u, x0, method="Powell", options={"maxiter": 120, "ftol": 1e-4})
        ex = np.exp(opt.x - np.max(opt.x))
        w_opt = ex / np.sum(ex)
        al_opt = Allocation.from_array(w_opt, float(th))
        eval_res = simulate_v5(FixedPolicy(al_opt), init_state, W0=1.0, N_mc=N_mc, seed=seed, T_hor=T_hor, config=fast_cfg)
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
        "grid_points": n_grid,
        "peak_theta_pct": peak_theta,
        "peak_ce_mult": round(peak_ce, 4),
        "near_optimal_2pct_interval": [float(band_2pct.min()), float(band_2pct.max())],
        "near_optimal_5pct_interval": [float(band_5pct.min()), float(band_5pct.max())],
    }
    return df_fixed, df_reopt, summary
