"""Canonical vectorized coupled dynamical-systems engine (v3) for the Post-AI 6-Asset Economy.

Implements the stochastic difference equations over discrete quarters t = 0..T_hor
with exogenous inference cost deflation c(t), compute leverage Lambda_c(t), and
synthetic slop / clone flood S(t).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


REGIME_PRESETS: Dict[str, Dict[str, float]] = {
    "baseline": {
        "gamma_c": 0.10,
        "gamma_s": 0.065,
        "leak_open_coeff": 0.48,
        "l_erosion": 0.055,
    },
    "hyper_slop": {
        "gamma_c": 0.10,
        "gamma_s": 0.105,
        "leak_open_coeff": 0.68,
        "l_erosion": 0.055,
    },
    "deregulation": {
        "gamma_c": 0.10,
        "gamma_s": 0.065,
        "leak_open_coeff": 0.48,
        "l_erosion": 0.12,
    },
    "extreme_compute": {
        "gamma_c": 0.16,
        "gamma_s": 0.065,
        "leak_open_coeff": 0.48,
        "l_erosion": 0.055,
    },
}


@dataclass(frozen=True)
class ModelConfig:
    """Structural parameters for the canonical v3 model."""

    eta_compute: float = 0.26
    reinvest_rate: float = 0.22
    reinvest_exp: float = 0.72
    F_half: float = 0.38
    p_true_base: float = 0.12
    p_true_fals_gain: float = 0.85
    noise_penalty: float = 1.65
    mes_threshold: float = 5.0
    ruin_drawdown_floor: float = 0.30


def simulate_v3(
    alloc_mode: str,
    alloc_params: Optional[Tuple[float, float, float, float, float, float, float]],
    init_state: Dict[str, float],
    W0: float = 1.0,
    is_worker: bool = False,
    N_mc: int = 2500,
    seed: int = 42,
    regime: str = "baseline",
    T_hor: int = 40,
    config: ModelConfig = ModelConfig(),
) -> Tuple[Dict[str, float], np.ndarray]:
    """Run vectorized Monte Carlo trajectories of the 6-asset post-AI economy.

    Parameters
    ----------
    alloc_mode : {"fixed", "phased_opt"}
        Portfolio control rule.
    alloc_params : tuple of 7 floats or None
        (u_P, u_L, u_F, u_K, u_D, u_R, theta) when alloc_mode == "fixed".
    init_state : dict
        Initial stocks {"P", "L", "F", "K_true", "K_noise", "D", "R"}.
    W0 : float
        Initial enterprise capital / wealth baseline.
    is_worker : bool
        If True, runs the unmoated standard cognitive labor benchmark.
    N_mc : int
        Number of Monte Carlo trajectories.
    seed : int
        Random number generator seed.
    regime : {"baseline", "hyper_slop", "deregulation", "extreme_compute"}
        Macroeconomic shock regime.
    T_hor : int
        Horizon in quarters (40 = 10 years, 60 = 15 years).
    config : ModelConfig
        Model structural parameters.

    Returns
    -------
    metrics : dict
        Summary statistics (Median_Mult, P10_Mult, P90_Mult, CAGR_%, Log_Sharpe,
        Ruin_Prob_%, End_Purity, Expected_Log_W).
    rel_paths : np.ndarray, shape (N_mc, T_hor + 1)
        Normalized wealth trajectories W(t) / W0.
    """
    if regime not in REGIME_PRESETS:
        raise ValueError(f"Unknown regime '{regime}'. Choose from {list(REGIME_PRESETS)}.")

    rng = np.random.default_rng(seed)
    tg = np.arange(T_hor + 1)
    rp = REGIME_PRESETS[regime]

    c_t = np.exp(-rp["gamma_c"] * tg)
    Lambda_c = (1.0 / c_t) ** config.eta_compute
    S_t = np.exp(rp["gamma_s"] * tg)

    W = np.full(N_mc, float(W0))
    wealth_paths = np.zeros((N_mc, T_hor + 1))
    wealth_paths[:, 0] = W
    ruined = np.zeros(N_mc, dtype=bool)

    if is_worker:
        for t in range(1, T_hor + 1):
            wage = 0.058 * (c_t[t] ** 0.55) + 0.022
            dW = wage - 0.052 + rng.normal(0, 0.008, size=N_mc)
            W = np.maximum(0.05, W + dW)
            ruined |= W <= config.ruin_drawdown_floor * W0
            wealth_paths[:, t] = W
        purity = np.full(N_mc, 0.50)
    else:
        P = np.full(N_mc, float(init_state["P"]))
        L = np.full(N_mc, float(init_state["L"]))
        F = np.full(N_mc, float(init_state["F"]))
        Kt = np.full(N_mc, float(init_state["K_true"]))
        Kn = np.full(N_mc, float(init_state["K_noise"]))
        D = np.full(N_mc, float(init_state["D"]))
        R = np.full(N_mc, float(init_state["R"]))

        for t in range(1, T_hor + 1):
            comp_mult = Lambda_c[t]
            slop = S_t[t]

            if alloc_mode == "fixed":
                assert alloc_params is not None, "alloc_params required for fixed mode"
                uP, uL, uF, uK, uD, uR, theta = alloc_params
            elif alloc_mode == "phased_opt":
                big = W >= config.mes_threshold
                uP = np.where(big, 0.35, 0.00)
                uL = np.where(big, 0.12, 0.18)
                uF = np.where(big, 0.20, 0.33)
                uK = np.where(big, 0.17, 0.27)
                uD = np.where(big, 0.07, 0.09)
                uR = np.where(big, 0.09, 0.13)
                theta = np.where(big, 0.10, 0.11)
            else:
                raise ValueError(f"Unknown alloc_mode '{alloc_mode}'.")

            reinvest = config.reinvest_rate * (np.maximum(W, 0.08) ** config.reinvest_exp)

            # 1. Empirical Falsification Efficiency (Asset 3: F)
            fals_eff = F / (F + config.F_half)

            # 2. Private Refined Knowledge (Asset 4: K_true & K_noise)
            raw_K = uK * reinvest * (comp_mult ** 0.46)
            p_true = config.p_true_base + config.p_true_fals_gain * fals_eff

            dKt = raw_K * p_true * rng.lognormal(0, 0.10, size=N_mc)
            dKn = raw_K * (1.0 - p_true) * rng.lognormal(0, 0.12, size=N_mc)

            moat_shield = (1.10 * L + 1.05 * R + 0.80 * D) / (0.75 + 1.10 * L + 1.05 * R + 0.80 * D)
            scraper_leak = rp["leak_open_coeff"] * (theta ** 1.45)
            k_leak = np.minimum(0.90, 0.03 + scraper_leak + 0.17 * (1.0 - moat_shield))

            Kt = np.maximum(0.01, Kt * (1.0 - k_leak) + dKt)
            Kn = np.maximum(0.00, Kn * (1.0 - 0.58 * fals_eff - 0.04) + dKn)

            purity = Kt / (Kt + config.noise_penalty * Kn + 1e-6)

            # 3. Empirical Feedback Loop Upkeep (Asset 3: F)
            F = np.maximum(0.01, F * 0.91 + uF * reinvest * 1.05)

            # 4. Trust & Relational Capital Accumulation (Assets 5 & 6: D & R)
            cold_ad_eff = 0.25 / (1.0 + 0.40 * np.log1p(slop))
            proof_cred = 3.2 * (theta ** 0.50) * ((1.0 - theta) ** 1.3) * (Kt ** 0.55) * (purity ** 1.5)

            rep_erosion = 0.22 * (1.0 - purity) * (0.20 + theta)
            slop_decay = 0.055 + 0.055 * (slop / (slop + 5.0))

            dD_in = uD * reinvest * (cold_ad_eff + 1.85 * proof_cred) + 0.025 * proof_cred
            dR_in = uR * reinvest * (0.22 + 1.75 * proof_cred) + 0.020 * proof_cred * (0.8 + 0.25 * np.minimum(L, 2.0))

            D = np.maximum(0.01, D * (1.0 - slop_decay - rep_erosion) + dD_in)
            R = np.maximum(0.01, R * (0.93 - 0.50 * rep_erosion) + dR_in)

            # 5. Liability & Licensure (Asset 2: L)
            shock_mask = rng.random(N_mc) < (0.10 * ((1.0 - purity) ** 1.25))
            shock_loss = np.where(shock_mask, (0.14 + 0.25 * np.minimum(L, 1.5)) * W * (1.0 - purity), 0.0)
            L = np.where(shock_mask, L * 0.70, L)
            D = np.where(shock_mask, D * 0.72, D)
            L = np.maximum(0.01, L * (1.0 - rp["l_erosion"]) + uL * reinvest * 0.96)

            # 6. Physical Bottlenecks & Energy (Asset 1: P) - Minimum Efficient Scale
            above_mes = W >= config.mes_threshold
            P = np.where(
                above_mes,
                np.maximum(0.0, P * 0.96 + uP * reinvest * 1.05),
                np.maximum(0.0, P * 0.80 + uP * reinvest * 0.20),
            )
            p_toll_eff = np.where(above_mes, 1.0, 0.15)

            # --- VALUE PRODUCTION & CAPTURE ---
            engine_out = (
                0.48
                * (comp_mult ** 0.36)
                * ((Kt ** 0.48) * (F ** 0.44))
                / (1.0 + 0.04 * (Kt + F))
                * (purity ** 1.35)
            )
            trust_gate = (1.10 * D + 1.25 * R + 0.15 * L) / (
                1.10 * D + 1.25 * R + 0.15 * L + 0.35 * (slop ** 0.36)
            )
            moat_margin = 0.14 + 0.86 * (
                (1.15 * L + 0.85 * D + 1.05 * R) / (0.65 + 1.15 * L + 0.85 * D + 1.05 * R)
            )

            captured_alpha = engine_out * trust_gate * moat_margin
            static_license_rent = 0.042 * (L ** 0.60) * np.exp(-0.028 * t)
            physical_toll = 0.165 * p_toll_eff * (P ** 0.95) * (comp_mult ** 0.54)

            burn = 0.038 + 0.033 * F + 0.030 * P + 0.019 * D + 0.017 * L + 0.012 * R

            dW = (
                captured_alpha
                + static_license_rent
                + physical_toll
                - burn
                - shock_loss
                + rng.normal(0, 0.022 * np.maximum(W, 0.15))
            )
            W = np.maximum(0.02, W + dW)
            ruined |= W <= config.ruin_drawdown_floor * W0
            wealth_paths[:, t] = W

    mults = wealth_paths[:, -1] / W0
    yrs = T_hor / 4.0
    p10, p50, p90 = np.percentile(mults, [10, 50, 90])
    cagr = ((p50 ** (1.0 / yrs)) - 1.0) * 100.0
    log_ret = np.log(np.maximum(mults, 1e-3))
    log_sharpe = np.mean(log_ret) / (np.std(log_ret) + 1e-6)
    return {
        "Median_Mult": round(float(p50), 2),
        "P10_Mult": round(float(p10), 2),
        "P90_Mult": round(float(p90), 2),
        "CAGR_%": round(float(cagr), 1),
        "Log_Sharpe": round(float(log_sharpe), 2),
        "Ruin_Prob_%": round(float(100.0 * np.mean(ruined)), 1),
        "End_Purity": round(float(np.mean(purity)), 2),
        "Expected_Log_W": round(float(np.mean(log_ret)), 4),
    }, wealth_paths / W0
