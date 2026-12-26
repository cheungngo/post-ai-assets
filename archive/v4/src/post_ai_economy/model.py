"""Canonical vectorized dynamical-systems engine (v4.0) for the Post-AI Six-Asset Economy.

Implements:
- Explicit quarterly cash-flow accounting and independent enterprise valuation
- Three competing structural model families (Model A Canonical, Model B Conservative, Model C Calibrated)
- Absolute vs. relative Minimum Efficient Scale (MES) with hard/smooth/continuous/none transitions
- Absorbing bankruptcy vs. recoverable/recapitalization/liquidation failure modes
- 16 macroeconomic stress regimes + optional Markov stochastic regime switching
- 10 mechanism ablation switches for counterfactual hypothesis testing
- Memory-efficient recording modes (metrics_only, terminal_only, sample_paths, full)
- Backward-compatible simulate_v3() wrapper for v3 regression checks
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from .accounting import (
    compute_enterprise_value,
    execute_cashflow_step,
    summarize_accounting_ledger,
)
from .metrics import compute_metrics, format_metrics
from .policies import FixedPolicy, Policy, TwoStagePolicy
from .types import (
    Allocation,
    ModelConfig,
    REGIME_LIBRARY,
    RegimeConfig,
    SimulationResult,
)

# Preserve v3 regime presets for legacy regression compatibility
REGIME_PRESETS: Dict[str, Dict[str, float]] = {
    k: {
        "gamma_c": r.gamma_c,
        "gamma_s": r.gamma_s,
        "leak_open_coeff": r.leak_open_coeff,
        "l_erosion": r.l_erosion,
    }
    for k, r in REGIME_LIBRARY.items()
    if k in {"baseline", "hyper_slop", "deregulation", "extreme_compute"}
}

# 4-state Markov regime transition matrix for stochastic regime switching
MARKOV_STATES = ("baseline", "hyper_slop", "deregulation", "demand_recession")
MARKOV_TRANSITION = np.array(
    [
        [0.88, 0.05, 0.03, 0.04],  # from baseline
        [0.14, 0.78, 0.04, 0.04],  # from hyper_slop
        [0.12, 0.04, 0.80, 0.04],  # from deregulation
        [0.18, 0.05, 0.03, 0.74],  # from demand_recession
    ],
    dtype=float,
)


def compute_mes_threshold(config: ModelConfig, initial_wealth: float) -> float:
    """Resolve Minimum Efficient Scale threshold under explicit absolute or relative mode."""
    if config.mes_mode == "absolute":
        return float(config.mes_threshold)
    if config.mes_mode == "relative":
        return float(config.mes_threshold * initial_wealth)
    raise ValueError(f"Invalid mes_mode '{config.mes_mode}'. Choose 'absolute' or 'relative'.")


def compute_mes_efficiency(
    wealth: np.ndarray,
    threshold: float,
    config: ModelConfig,
) -> np.ndarray:
    """Return physical infrastructure scale efficiency in [0.15, 1.0]."""
    if not config.enable_mes_threshold or config.mes_transition == "none":
        return np.ones_like(wealth)
    if config.mes_transition == "hard":
        return np.where(wealth >= threshold, 1.0, 0.15)
    if config.mes_transition == "smooth":
        sig = 1.0 / (1.0 + np.exp(-config.mes_sharpness * (wealth - threshold)))
        return 0.15 + 0.85 * sig
    if config.mes_transition == "continuous":
        ratio = np.maximum(wealth, 0.01) / max(threshold, 0.01)
        return 0.15 + 0.85 * (ratio / (1.0 + ratio))
    raise ValueError(f"Invalid mes_transition '{config.mes_transition}'.")


def _sample_markov_regimes(
    rng: np.random.Generator,
    n_mc: int,
    T_hor: int,
) -> np.ndarray:
    """Sample per-path Markov regime indices over T_hor quarters starting from baseline (0)."""
    states = np.zeros((n_mc, T_hor + 1), dtype=np.int32)
    cdf = np.cumsum(MARKOV_TRANSITION, axis=1)
    for t in range(1, T_hor + 1):
        u = rng.random(n_mc)
        prev = states[:, t - 1]
        probs = cdf[prev]
        states[:, t] = np.sum(u[:, None] > probs, axis=1)
    return states


def simulate_v4(
    policy: Optional[Policy],
    init_state: Dict[str, float],
    W0: float = 1.0,
    is_worker: bool = False,
    N_mc: int = 2500,
    seed: int = 42,
    regime: str = "baseline",
    T_hor: int = 40,
    config: ModelConfig = ModelConfig(),
    regime_override: Optional[RegimeConfig] = None,
    compute_bootstrap: bool = False,
    zero_shock: bool = False,
) -> SimulationResult:
    """Run vectorized Monte Carlo simulation of the v4.0 Post-AI Six-Asset Economy."""
    if W0 <= 0.0:
        raise ValueError(f"Initial wealth W0 must be positive, got {W0}")
    if T_hor <= 0:
        raise ValueError(f"Horizon T_hor must be positive, got {T_hor}")
    if N_mc <= 0:
        raise ValueError(f"N_mc must be positive, got {N_mc}")
    if not is_worker and policy is None:
        raise ValueError("A Policy instance is required when is_worker=False.")

    rp = regime_override if regime_override is not None else REGIME_LIBRARY.get(regime)
    if rp is None:
        raise ValueError(f"Unknown regime '{regime}'. Choose from {list(REGIME_LIBRARY)}.")

    rng = np.random.default_rng(seed)
    tg = np.arange(T_hor + 1)

    # Precompute exogenous macro paths (respecting ablation flags)
    eff_gamma_c = rp.gamma_c if config.enable_ai_cost_decline else 0.0
    eff_gamma_s = rp.gamma_s if config.enable_slop_growth else 0.0

    c_t = np.exp(-eff_gamma_c * tg)
    Lambda_c = (1.0 / c_t) ** config.eta_compute
    S_t = np.exp(eff_gamma_s * tg)

    # Optional stochastic Markov regime switching
    markov_idx = _sample_markov_regimes(rng, N_mc, T_hor) if config.enable_regime_switching else None
    markov_regs = [REGIME_LIBRARY[name] for name in MARKOV_STATES]

    # Recording setup
    record_full = config.record_mode == "full"
    record_sample = config.record_mode == "sample_paths"
    sample_n = min(N_mc, 200) if record_sample else N_mc

    ev_paths = np.zeros((sample_n, T_hor + 1)) if (record_full or record_sample) else None
    cash_paths = np.zeros((sample_n, T_hor + 1)) if record_full else None

    distressed = np.zeros(N_mc, dtype=bool)
    bankrupt = np.zeros(N_mc, dtype=bool)
    time_to_failure = np.full(N_mc, -1.0)
    max_acct_residual = 0.0

    if is_worker:
        cash = np.full(N_mc, float(W0))
        initial_ev = float(W0)
        if ev_paths is not None:
            ev_paths[:, 0] = cash[:sample_n] / initial_ev
        if cash_paths is not None:
            cash_paths[:, 0] = cash[:sample_n] / initial_ev

        for t in range(1, T_hor + 1):
            active = ~bankrupt if config.failure_mode == "absorbing" else np.ones(N_mc, dtype=bool)
            wage = (0.058 * (c_t[t] ** 0.55) + 0.022) * rp.demand_mult
            noise = np.zeros(N_mc) if zero_shock else rng.normal(0.0, 0.008, size=N_mc)
            dW = np.where(active, wage - 0.052 + noise, 0.0)
            cash = cash + dW
            if config.failure_mode == "absorbing":
                newly_bankrupt = active & (cash <= config.bankruptcy_threshold * W0)
                bankrupt |= newly_bankrupt
                time_to_failure = np.where(newly_bankrupt, float(t), time_to_failure)
                cash = np.where(bankrupt, config.liquidation_recovery * W0, cash)
            else:
                cash = np.maximum(config.liquidation_recovery * W0, cash)
            distressed |= cash <= config.distress_threshold * W0
            if ev_paths is not None:
                ev_paths[:, t] = cash[:sample_n] / initial_ev
            if cash_paths is not None:
                cash_paths[:, t] = cash[:sample_n] / initial_ev

        terminal_mults = cash / initial_ev
        purity = np.full(N_mc, 0.50)
        ledger = None
    else:
        # Validate initial stocks
        for key in ("P", "L", "F", "K_true", "K_noise", "D", "R"):
            if key not in init_state or init_state[key] < 0.0:
                raise ValueError(f"Initial state must contain non-negative '{key}'.")

        P = np.full(N_mc, float(init_state["P"]))
        L = np.full(N_mc, float(init_state["L"]))
        F = np.full(N_mc, float(init_state["F"]))
        Kt = np.full(N_mc, float(init_state["K_true"]))
        Kn = np.full(N_mc, float(init_state["K_noise"]))
        D = np.full(N_mc, float(init_state["D"]))
        R = np.full(N_mc, float(init_state["R"]))

        cash = np.full(N_mc, float(W0))
        debt = np.zeros(N_mc, dtype=float)

        # Construction pipeline buffer for P when p_lead_quarters > 0
        p_pipeline = [np.zeros(N_mc, dtype=float) for _ in range(max(1, config.p_lead_quarters))]

        if config.accounting_mode == "v4_explicit_cashflow":
            ev = compute_enterprise_value(cash, P, L, F, Kt, D, R, debt, config)
            initial_ev = float(ev[0])
        else:
            ev = cash.copy()
            initial_ev = float(W0)

        if ev_paths is not None:
            ev_paths[:, 0] = ev[:sample_n] / initial_ev
        if cash_paths is not None:
            cash_paths[:, 0] = cash[:sample_n] / initial_ev

        cum_revenue = np.zeros(N_mc, dtype=float)
        cum_opex = np.zeros(N_mc, dtype=float)
        cum_reinvest = np.zeros(N_mc, dtype=float)
        cum_shock = np.zeros(N_mc, dtype=float)

        mes_thresh = compute_mes_threshold(config, initial_ev)
        purity = Kt / (Kt + config.noise_penalty * Kn + 1e-6)

        for t in range(1, T_hor + 1):
            active = ~bankrupt if config.failure_mode == "absorbing" else np.ones(N_mc, dtype=bool)
            comp_mult = Lambda_c[t]
            slop = S_t[t]

            # Per-quarter regime parameters (constant or Markov-switched)
            if markov_idx is not None:
                st = markov_idx[:, t]
                leak_coeff = np.array([markov_regs[i].leak_open_coeff for i in st])
                l_erosion = np.array([markov_regs[i].l_erosion for i in st])
                demand_mult = np.array([markov_regs[i].demand_mult for i in st])
                energy_mult = np.array([markov_regs[i].energy_cost_mult for i in st])
                r_erosion_add = np.array([markov_regs[i].r_erosion_add for i in st])
                d_erosion_add = np.array([markov_regs[i].d_erosion_add for i in st])
                f_cost_mult = np.array([markov_regs[i].f_cost_mult for i in st])
                p_toll_mult = np.array([markov_regs[i].p_toll_mult for i in st])
                credit_spread = float(np.mean([markov_regs[i].credit_spread for i in st]))
            else:
                leak_coeff = rp.leak_open_coeff
                l_erosion = rp.l_erosion
                demand_mult = rp.demand_mult
                energy_mult = rp.energy_cost_mult
                r_erosion_add = rp.r_erosion_add
                d_erosion_add = rp.d_erosion_add
                f_cost_mult = rp.f_cost_mult
                p_toll_mult = rp.p_toll_mult
                credit_spread = rp.credit_spread

            # Policy allocation based on current enterprise value
            assert policy is not None
            uP, uL, uF, uK, uD, uR, theta = policy.allocate_vectorized(ev, t, T_hor)

            # Target quarterly reinvestment budget
            reinvest_target = config.reinvest_rate * (np.maximum(ev, 0.08) ** config.reinvest_exp)

            # --- REVENUE & OPERATING BURN FROM EXISTING STOCKS ---
            # 1. Empirical falsification efficiency
            fals_eff = (F / (F + config.F_half)) if config.enable_feedback_purity else np.full(N_mc, 0.65)
            purity = Kt / (Kt + config.noise_penalty * Kn + 1e-6) if config.enable_knowledge_contamination else np.ones(N_mc)

            # 2. Relational effective stock (human bandwidth saturation in Model B / C)
            R_eff = R / (1.0 + config.r_bandwidth_sat * R) if config.r_bandwidth_sat > 0.0 else R

            # 3. Value production & capture
            if config.enable_complementarity:
                core_prod = (Kt ** 0.48) * (F ** 0.44)
            else:
                core_prod = 0.55 * (Kt ** 0.72) + 0.55 * (F ** 0.72)

            engine_out = (
                config.engine_scale
                * (comp_mult ** config.engine_comp_exp)
                * core_prod
                / (1.0 + config.engine_sat_coeff * (Kt + F))
                * (purity ** 1.35)
            )

            if config.enable_relational_moat:
                trust_num = 1.10 * D + 1.25 * R_eff + 0.15 * L
                moat_num = 1.15 * L + 0.85 * D + 1.05 * R_eff
            else:
                trust_num = 1.10 * D + 0.15 * L
                moat_num = 1.15 * L + 0.85 * D

            trust_gate = trust_num / (trust_num + 0.35 * (slop ** 0.36))
            moat_margin = 0.14 + 0.86 * (moat_num / (0.65 + moat_num))

            captured_alpha = engine_out * trust_gate * moat_margin * demand_mult
            static_license_rent = config.static_license_scale * (L ** 0.60) * np.exp(-0.028 * t) * demand_mult

            p_scale_eff = compute_mes_efficiency(ev, mes_thresh, config)
            physical_toll = (
                config.physical_toll_scale
                * p_scale_eff
                * p_toll_mult
                * (P ** 0.95)
                * (comp_mult ** config.physical_toll_comp_exp)
                * demand_mult
            )

            revenue = captured_alpha + static_license_rent + physical_toll
            opex = (
                config.fixed_burn
                + 0.033 * f_cost_mult * F
                + 0.030 * energy_mult * P
                + 0.019 * D
                + 0.017 * L
                + 0.012 * R
            )

            # Liability / malpractice tail risk shock
            if config.enable_liability_shocks and not zero_shock:
                shock_mask = active & (rng.random(N_mc) < (0.10 * ((1.0 - purity) ** 1.25)))
                shock_loss = np.where(
                    shock_mask,
                    (0.14 + 0.25 * np.minimum(L, 1.5)) * np.maximum(ev, 0.05) * (1.0 - purity),
                    0.0,
                )
            else:
                shock_mask = np.zeros(N_mc, dtype=bool)
                shock_loss = np.zeros(N_mc, dtype=float)

            noise_pnl = (
                np.zeros(N_mc)
                if zero_shock
                else rng.normal(0.0, config.noise_vol * np.maximum(ev, 0.15), size=N_mc)
            )

            # --- EXPLICIT CASH-FLOW ACCOUNTING STEP ---
            if config.accounting_mode == "v4_explicit_cashflow":
                acct = execute_cashflow_step(
                    cash=cash,
                    debt=debt,
                    revenue=revenue,
                    opex=opex,
                    reinvest_target=reinvest_target,
                    shock_loss=shock_loss,
                    noise_pnl=noise_pnl,
                    active_mask=active,
                    credit_spread=credit_spread,
                    W0=W0,
                    config=config,
                )
                cash = acct.cash_next
                debt = acct.debt_next
                reinvest = acct.reinvest_actual
                max_acct_residual = max(max_acct_residual, acct.accounting_residual)
                cum_revenue += np.where(active, revenue, 0.0)
                cum_opex += np.where(active, opex + acct.interest_paid, 0.0)
                cum_reinvest += reinvest
                cum_shock += np.where(active, shock_loss, 0.0)
            else:
                # Legacy v3 accounting (no reinvestment deduction from cash)
                reinvest = np.where(active, reinvest_target, 0.0)
                cash = np.where(active, np.maximum(0.02, cash + revenue - opex - shock_loss + noise_pnl), cash)

            # --- ASSET TRANSITIONS (funded by actual reinvestment I_t) ---
            # 1. Knowledge (K_true, K_noise)
            raw_K = uK * reinvest * (comp_mult ** config.k_comp_exp)
            p_true = (
                config.p_true_base + config.p_true_fals_gain * fals_eff
                if config.enable_feedback_purity
                else np.full(N_mc, 0.72)
            )
            eps_pos = np.ones(N_mc) if zero_shock else rng.lognormal(0.0, 0.10, size=N_mc)
            eps_neg = np.ones(N_mc) if zero_shock else rng.lognormal(0.0, 0.12, size=N_mc)

            dKt = raw_K * p_true * eps_pos
            dKn = (raw_K * (1.0 - p_true) * eps_neg) if config.enable_knowledge_contamination else np.zeros(N_mc)

            moat_shield = (
                (1.10 * L + 1.05 * R_eff + 0.80 * D) / (0.75 + 1.10 * L + 1.05 * R_eff + 0.80 * D)
                if config.enable_relational_moat
                else (1.10 * L + 0.80 * D) / (0.75 + 1.10 * L + 0.80 * D)
            )
            if config.enable_leakage:
                scraper_leak = leak_coeff * (theta ** config.k_leak_exp)
                k_leak = np.minimum(0.90, config.k_base_leak + scraper_leak + config.k_moat_leak_coeff * (1.0 - moat_shield))
            else:
                k_leak = np.full(N_mc, config.k_base_leak)

            Kt = np.where(active, np.maximum(0.01, Kt * (1.0 - k_leak) + dKt), Kt)
            Kn = np.where(active, np.maximum(0.00, Kn * (1.0 - 0.58 * fals_eff - 0.04) + dKn), Kn)
            purity = Kt / (Kt + config.noise_penalty * Kn + 1e-6) if config.enable_knowledge_contamination else np.ones(N_mc)

            # 2. Feedback (F)
            F = np.where(active, np.maximum(0.01, F * config.f_retention + uF * reinvest * (config.f_gain / f_cost_mult)), F)

            # 3. Proof-seeded Distribution (D) & Relational Capital (R)
            cold_ad_eff = 0.25 / (1.0 + 0.40 * np.log1p(slop))
            if not config.enable_proof_cred:
                proof_cred = np.full(N_mc, 0.35)
            elif config.model_family == "model_b_conservative":
                # Competing specification: saturating Michaelis-Menten credibility (no baked-in (1-theta)^1.3)
                proof_cred = 2.1 * (theta / (theta + 0.08)) * (Kt ** 0.55) * (purity ** 1.35)
            else:
                proof_cred = 3.2 * (theta ** 0.50) * ((1.0 - theta) ** 1.30) * (Kt ** 0.55) * (purity ** 1.50)

            rep_erosion = 0.22 * (1.0 - purity) * (0.20 + theta)
            slop_decay = 0.055 + 0.055 * (slop / (slop + 5.0)) + d_erosion_add

            dD_in = uD * reinvest * (cold_ad_eff + 1.85 * proof_cred) + 0.025 * proof_cred
            dR_in = uR * reinvest * (0.22 + 1.75 * proof_cred) + 0.020 * proof_cred * (0.8 + 0.25 * np.minimum(L, 2.0))

            D = np.where(active, np.maximum(0.01, D * np.maximum(0.10, 1.0 - slop_decay - rep_erosion) + dD_in), D)
            R = np.where(active, np.maximum(0.01, R * np.maximum(0.10, config.r_retention - r_erosion_add - 0.50 * rep_erosion) + dR_in), R)

            # 4. Liability & Licensure (L)
            L = np.where(shock_mask, L * 0.70, L)
            D = np.where(shock_mask, D * 0.72, D)
            L = np.where(active, np.maximum(0.01, L * (1.0 - l_erosion) + uL * reinvest * 0.96), L)

            # 5. Physical Bottlenecks (P) with smooth/hard MES & optional construction lead time
            p_dep = 0.20 - 0.16 * ((p_scale_eff - 0.15) / 0.85)
            p_build_eff = 0.20 + 0.85 * ((p_scale_eff - 0.15) / 0.85)
            p_inflow = uP * reinvest * p_build_eff
            if config.p_lead_quarters > 0:
                p_completed = p_pipeline.pop(0)
                p_pipeline.append(np.where(active, p_inflow, 0.0))
            else:
                p_completed = p_inflow
            P = np.where(active, np.maximum(0.0, P * (1.0 - p_dep) + p_completed), P)

            # --- UPDATE ENTERPRISE VALUE & FAILURE STATES ---
            if config.accounting_mode == "v4_explicit_cashflow":
                ev = compute_enterprise_value(cash, P, L, F, Kt, D, R, debt, config)
            else:
                ev = cash.copy()

            distressed |= ev <= config.distress_threshold * initial_ev

            if config.failure_mode == "absorbing":
                newly_bankrupt = active & ((cash <= 0.0) | (ev <= config.bankruptcy_threshold * initial_ev))
                bankrupt |= newly_bankrupt
                time_to_failure = np.where(newly_bankrupt, float(t), time_to_failure)
                if np.any(newly_bankrupt):
                    cash = np.where(newly_bankrupt, config.liquidation_recovery * initial_ev, cash)
                    P = np.where(newly_bankrupt, 0.0, P)
                    L = np.where(newly_bankrupt, 0.0, L)
                    F = np.where(newly_bankrupt, 0.0, F)
                    Kt = np.where(newly_bankrupt, 0.0, Kt)
                    Kn = np.where(newly_bankrupt, 0.0, Kn)
                    D = np.where(newly_bankrupt, 0.0, D)
                    R = np.where(newly_bankrupt, 0.0, R)
                    debt = np.where(newly_bankrupt, 0.0, debt)
                    ev = np.where(newly_bankrupt, config.liquidation_recovery * initial_ev, ev)
            elif config.failure_mode == "recapitalization":
                insolvent = cash <= 0.0
                cash = np.where(insolvent, 0.25 * W0, cash)
                debt = np.where(insolvent, debt + 0.25 * W0, debt)
                ev = compute_enterprise_value(cash, P, L, F, Kt, D, R, debt, config)
            else:
                # recoverable / liquidation
                ev = np.maximum(config.liquidation_recovery * initial_ev, ev)

            if ev_paths is not None:
                ev_paths[:, t] = ev[:sample_n] / initial_ev
            if cash_paths is not None:
                cash_paths[:, t] = cash[:sample_n] / initial_ev

        terminal_mults = np.maximum(ev / initial_ev, config.liquidation_recovery)
        final_asset_val = compute_enterprise_value(np.zeros(N_mc), P, L, F, Kt, D, R, np.zeros(N_mc), config)
        ledger = summarize_accounting_ledger(
            cum_revenue=cum_revenue,
            cum_opex=cum_opex,
            cum_reinvest=cum_reinvest,
            cum_shock=cum_shock,
            initial_cash=W0,
            final_cash=cash,
            final_asset_val=final_asset_val,
            initial_ev=initial_ev,
            final_ev=ev,
        )

    raw = compute_metrics(
        terminal_mults=terminal_mults,
        ev_paths=ev_paths if record_full else None,
        distressed=distressed,
        bankrupt=bankrupt,
        time_to_failure=time_to_failure,
        purity=purity,
        T_hor=T_hor,
        risk_free_annual=config.risk_free_rate_annual,
        compute_bootstrap=compute_bootstrap,
    )
    return SimulationResult(
        raw_metrics=raw,
        formatted_metrics=format_metrics(raw, decimals=4),
        terminal_multipliers=terminal_mults,
        ev_paths=ev_paths,
        cash_paths=cash_paths,
        accounting_max_residual=max_acct_residual,
        accounting_ledger=ledger,
    )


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
) -> Tuple[Dict[str, float], np.ndarray]:
    """Backward-compatible v3 wrapper preserving legacy accounting for regression comparison."""
    legacy_cfg = ModelConfig(
        model_family="model_a_canonical",
        accounting_mode="v3_legacy",
        mes_mode="absolute",
        mes_transition="hard",
        failure_mode="recoverable",
        record_mode="full",
        engine_scale=0.48,
    )
    policy: Optional[Policy] = None
    if not is_worker:
        if alloc_mode == "fixed":
            if alloc_params is None:
                raise ValueError("alloc_params required for fixed mode")
            policy = FixedPolicy(
                Allocation(
                    physical=alloc_params[0],
                    institutional=alloc_params[1],
                    feedback=alloc_params[2],
                    knowledge=alloc_params[3],
                    distribution=alloc_params[4],
                    relational=alloc_params[5],
                    openness=alloc_params[6],
                )
            )
        elif alloc_mode == "phased_opt":
            policy = TwoStagePolicy(
                stage1=Allocation(0.00, 0.18, 0.33, 0.27, 0.09, 0.13, 0.11),
                stage2=Allocation(0.35, 0.12, 0.20, 0.17, 0.07, 0.09, 0.10),
                switch_threshold=5.0,
            )
        else:
            raise ValueError(f"Unknown alloc_mode '{alloc_mode}'.")

    res = simulate_v4(
        policy=policy,
        init_state=init_state,
        W0=W0,
        is_worker=is_worker,
        N_mc=N_mc,
        seed=seed,
        regime=regime,
        T_hor=T_hor,
        config=legacy_cfg,
    )
    assert res.ev_paths is not None
    return res.formatted_metrics, res.ev_paths
