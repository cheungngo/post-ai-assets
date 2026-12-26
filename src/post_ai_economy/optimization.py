"""Kelly log-wealth optimization, Two-Tier surface sweep, and regime stress tests."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .archetypes import ArchetypeSpec, BALANCED_START
from .model import REGIME_PRESETS, simulate_v3


ASSET_LABELS = [
    "Asset 1: Physical (P)",
    "Asset 2: Liability (L)",
    "Asset 3: Feedback (F)",
    "Asset 4: Private Knowledge (K)",
    "Asset 5: Distribution (D)",
    "Asset 6: Relational (R)",
]


def optimize_kelly_portfolio(
    init_state: Dict[str, float] = BALANCED_START,
    W0: float = 1.0,
    N_mc: int = 1500,
    seed: int = 101,
    T_hor: int = 40,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """Maximize expected terminal log-wealth E[ln(W_T / W_0)] via Powell optimization."""

    def objective(x: np.ndarray) -> float:
        ex = np.exp(x[:6] - np.max(x[:6]))
        w = ex / np.sum(ex)
        theta = 1.0 / (1.0 + np.exp(-x[6]))
        res, _ = simulate_v3(
            "fixed",
            (w[0], w[1], w[2], w[3], w[4], w[5], theta),
            init_state,
            W0=W0,
            N_mc=N_mc,
            seed=seed,
            T_hor=T_hor,
        )
        return -res["Expected_Log_W"]

    x0 = np.array([-3.0, 0.2, 0.7, 0.7, 0.2, 0.4, -2.1])
    opt = minimize(objective, x0, method="Powell", options={"maxiter": 600, "ftol": 1e-4})
    ex = np.exp(opt.x[:6] - np.max(opt.x[:6]))
    w_star = ex / np.sum(ex)
    theta_star = float(1.0 / (1.0 + np.exp(-opt.x[6])))

    meta = {
        "weights_pct": {label: round(float(val * 100.0), 2) for label, val in zip(ASSET_LABELS, w_star)},
        "theta_star_pct": round(theta_star * 100.0, 2),
        "private_vault_pct": round((1.0 - theta_star) * 100.0, 2),
        "expected_log_w_opt": round(float(-opt.fun), 4),
        "optimizer_success": bool(opt.success),
    }
    return w_star, theta_star, meta


def run_theta_sweep(
    w_star: np.ndarray,
    thetas: Sequence[float] = (0.00, 0.03, 0.06, 0.093, 0.12, 0.18, 0.25, 0.40, 0.65, 0.85),
    init_state: Dict[str, float] = BALANCED_START,
    N_mc: int = 2500,
    seed: int = 42,
    T_hor: int = 40,
) -> pd.DataFrame:
    """Sweep public exposure ratio theta while holding Kelly asset weights fixed."""
    rows = []
    for th in thetas:
        res, _ = simulate_v3(
            "fixed",
            (w_star[0], w_star[1], w_star[2], w_star[3], w_star[4], w_star[5], float(th)),
            init_state,
            W0=1.0,
            N_mc=N_mc,
            seed=seed,
            T_hor=T_hor,
        )
        rows.append(
            {
                "Theta_Public_Pct": round(float(th) * 100.0, 1),
                "Median_Mult": res["Median_Mult"],
                "P10_Mult": res["P10_Mult"],
                "P90_Mult": res["P90_Mult"],
                "CAGR_%": res["CAGR_%"],
                "Ruin_Prob_%": res["Ruin_Prob_%"],
                "End_Purity": res["End_Purity"],
            }
        )
    return pd.DataFrame(rows)


def run_regime_stress_test(
    archetypes: List[ArchetypeSpec],
    N_mc: int = 1500,
    seed: int = 42,
    T_hor: int = 40,
) -> pd.DataFrame:
    """Evaluate strategies across all 4 macroeconomic regimes."""
    rows = []
    for name, mode, params, init_s, w0, is_w in archetypes:
        row: Dict[str, object] = {"Strategy": name}
        for reg in REGIME_PRESETS:
            res, _ = simulate_v3(
                mode,
                params,
                init_s,
                W0=w0,
                is_worker=is_w,
                N_mc=N_mc,
                seed=seed,
                regime=reg,
                T_hor=T_hor,
            )
            row[f"{reg}_Mult"] = res["Median_Mult"]
            row[f"{reg}_Ruin_%"] = res["Ruin_Prob_%"]
        rows.append(row)
    return pd.DataFrame(rows)
