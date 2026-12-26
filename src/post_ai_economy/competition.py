"""Multi-Agent Competitive Post-AI Economy (Section 3.3 & v5.0 Milestone).

Investigates endogenous market clearing when M firms compete simultaneously for:
1. Finite / growing aggregate customer demand pool Y_mkt(t) via quality-adjusted trust shares.
2. Scarce real-world empirical feedback (endogenous feedback congestion cost).
3. Cross-firm knowledge spillovers from public disclosure theta_j.
4. Endogenous physical bottleneck scarcity rents when aggregate AI compute usage outstrips physical supply.

Computes market-level HHI concentration, Wealth Gini, surviving firm count, profit margins,
and strategy-group CE multipliers across:
- Ecology 1: Heterogeneous Market (diverse strategic archetypes)
- Ecology 2: All-Kelly Clone Crowding (every firm adopts the single-agent Kelly allocation)
- Ecology 3: Crowded Kelly Market + Contrarian Defectors (Licensure, Owned-D, Physical Pivots)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from .accounting import compute_enterprise_value, execute_cashflow_step
from .archetypes import BALANCED_START
from .model import compute_mes_efficiency, compute_mes_threshold
from .policies import EqualWeightPolicy, FixedPolicy, Policy, TwoStagePolicy
from .types import Allocation, ModelConfig, REGIME_LIBRARY


@dataclass(frozen=True)
class FirmSpec:
    """Single firm agent specification inside an M-firm competitive market."""

    firm_id: int
    group: str
    policy: Policy
    W0: float = 1.0


def _gini_vectorized(x: np.ndarray) -> np.ndarray:
    """Compute Gini coefficient per Monte Carlo world across M firms; x has shape (N_mc, M)."""
    xs = np.sort(np.maximum(x, 0.0), axis=1)
    n = xs.shape[1]
    idx = np.arange(1, n + 1, dtype=float)
    num = 2.0 * np.sum(xs * idx[None, :], axis=1)
    den = n * np.maximum(np.sum(xs, axis=1), 1e-9)
    return (num / den) - (n + 1.0) / n


def simulate_competitive_economy(
    firms: List[FirmSpec],
    T_hor: int = 40,
    N_mc: int = 400,
    seed: int = 42,
    config: ModelConfig = ModelConfig(),
    feedback_congestion_coeff: float = 0.55,
    spillover_absorption: float = 0.14,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, np.ndarray]]:
    """Simulate an M-firm competitive economy across N_mc parallel worlds."""
    m_firms = len(firms)
    rng = np.random.default_rng(seed)
    rp = REGIME_LIBRARY["baseline"]
    tg = np.arange(T_hor + 1)

    c_t = np.exp(-rp.gamma_c * tg)
    Lambda_c = (1.0 / c_t) ** config.eta_compute
    S_t = np.exp(rp.gamma_s * tg)

    # State arrays of shape (N_mc, M)
    W0_arr = np.array([f.W0 for f in firms], dtype=float)[None, :]
    cash = np.repeat(W0_arr, N_mc, axis=0)
    debt = np.zeros((N_mc, m_firms), dtype=float)

    P = np.full((N_mc, m_firms), float(BALANCED_START["P"]))
    L = np.full((N_mc, m_firms), float(BALANCED_START["L"]))
    F = np.full((N_mc, m_firms), float(BALANCED_START["F"]))
    Kt = np.full((N_mc, m_firms), float(BALANCED_START["K_true"]))
    Kn = np.full((N_mc, m_firms), float(BALANCED_START["K_noise"]))
    D = np.full((N_mc, m_firms), float(BALANCED_START["D"]))
    R = np.full((N_mc, m_firms), float(BALANCED_START["R"]))

    ev = compute_enterprise_value(cash, P, L, F, Kt, D, R, debt, config)
    init_ev = ev.copy()
    bankrupt = np.zeros((N_mc, m_firms), dtype=bool)
    mes_thresh = compute_mes_threshold(config, float(init_ev[0, 0]))

    hhi_path = np.zeros(T_hor + 1, dtype=float)
    gini_path = np.zeros(T_hor + 1, dtype=float)
    survivors_path = np.zeros(T_hor + 1, dtype=float)
    hhi_path[0] = 1.0 / m_firms
    gini_path[0] = float(np.mean(_gini_vectorized(ev)))
    survivors_path[0] = float(m_firms)

    # Calibrate baseline aggregate customer spending pool per active firm capacity
    # Grows modestly with AI macro productivity (Lambda_c^0.28) rather than infinitely per firm
    base_pool_per_firm = 0.58

    for t in range(1, T_hor + 1):
        active = ~bankrupt
        comp_mult = Lambda_c[t]
        slop = S_t[t]

        # Collect policy decisions across M firms
        uP = np.zeros((N_mc, m_firms))
        uL = np.zeros((N_mc, m_firms))
        uF = np.zeros((N_mc, m_firms))
        uK = np.zeros((N_mc, m_firms))
        uD = np.zeros((N_mc, m_firms))
        uR = np.zeros((N_mc, m_firms))
        theta = np.zeros((N_mc, m_firms))

        for j, f in enumerate(firms):
            p_out = f.policy.allocate_vectorized(ev[:, j], t, T_hor)
            uP[:, j], uL[:, j], uF[:, j], uK[:, j], uD[:, j], uR[:, j], theta[:, j] = p_out

        # Endogenous feedback congestion: rises with economy-wide average F stock
        mean_F = np.mean(np.where(active, F, 0.0), axis=1, keepdims=True)
        f_cong_mult = 1.0 + feedback_congestion_coeff * np.maximum(0.0, mean_F - 0.35)

        fals_eff = F / (F + config.F_half)
        purity = Kt / (Kt + config.noise_penalty * Kn + 1e-6)
        R_eff = R / (1.0 + 0.14 * R)  # realistic relational bandwidth in competitive markets

        # Individual quality-weighted capability score
        raw_quality = (
            ((Kt ** 0.48) * (F ** 0.44))
            / (1.0 + config.engine_sat_coeff * (Kt + F))
            * (purity ** 1.35)
        )
        trust_num = 1.10 * D + 1.25 * R_eff + 0.18 * L
        trust_gate = trust_num / (trust_num + 0.35 * (slop ** 0.36))
        moat_margin = 0.14 + 0.86 * ((1.15 * L + 0.85 * D + 1.05 * R_eff) / (0.65 + 1.15 * L + 0.85 * D + 1.05 * R_eff))

        attractiveness = np.where(active, raw_quality * trust_gate, 0.0)
        outside_slop_option = 0.08 * m_firms * (slop ** 0.18)
        total_attract = np.sum(attractiveness, axis=1, keepdims=True) + outside_slop_option
        mkt_shares = attractiveness / np.maximum(total_attract, 1e-9)

        # Aggregate addressable market expenditure pool
        mean_attract = np.mean(attractiveness, axis=1, keepdims=True)
        agg_demand_pool = m_firms * base_pool_per_firm * (comp_mult ** 0.44) * ((1.0 + 1.35 * mean_attract) ** 0.62)
        captured_alpha = agg_demand_pool * mkt_shares * moat_margin

        static_license_rent = np.where(active, config.static_license_scale * (L ** 0.60) * np.exp(-0.028 * t), 0.0)

        # Endogenous physical bottleneck scarcity pricing:
        # High economy-wide knowledge/AI output relative to aggregate physical stock raises physical toll multiplier
        agg_ai_load = np.sum(np.where(active, Kt * comp_mult ** 0.25, 0.0), axis=1, keepdims=True)
        agg_P_supply = np.sum(np.where(active, P, 0.0), axis=1, keepdims=True) + 2.5
        scarcity_p_mult = np.clip(0.75 + 0.35 * (agg_ai_load / agg_P_supply), 0.65, 2.40)

        p_scale_eff = compute_mes_efficiency(ev, mes_thresh, config)
        physical_toll = np.where(
            active,
            config.physical_toll_scale * p_scale_eff * scarcity_p_mult * (P ** 0.95) * (comp_mult ** config.physical_toll_comp_exp),
            0.0,
        )

        revenue = captured_alpha + static_license_rent + physical_toll
        opex = np.where(
            active,
            config.fixed_burn + 0.033 * f_cong_mult * F + 0.030 * P + 0.019 * D + 0.017 * L + 0.012 * R,
            0.0,
        )

        shock_mask = active & (rng.random((N_mc, m_firms)) < (0.10 * ((1.0 - purity) ** 1.25)))
        shock_loss = np.where(shock_mask, (0.14 + 0.25 * np.minimum(L, 1.5)) * np.maximum(ev, 0.05) * (1.0 - purity), 0.0)
        noise_pnl = np.where(active, rng.normal(0.0, config.noise_vol * np.maximum(ev, 0.15)), 0.0)
        reinvest_target = config.reinvest_rate * (np.maximum(ev, 0.08) ** config.reinvest_exp)

        # Apply exact cash-flow step per firm
        reinvest = np.zeros_like(cash)
        for j in range(m_firms):
            acct = execute_cashflow_step(
                cash=cash[:, j],
                debt=debt[:, j],
                revenue=revenue[:, j],
                opex=opex[:, j],
                reinvest_target=reinvest_target[:, j],
                shock_loss=shock_loss[:, j],
                noise_pnl=noise_pnl[:, j],
                active_mask=active[:, j],
                credit_spread=rp.credit_spread,
                W0=firms[j].W0,
                config=config,
            )
            cash[:, j] = acct.cash_next
            debt[:, j] = acct.debt_next
            reinvest[:, j] = acct.reinvest_actual

        # Cross-firm public knowledge commons spillover
        public_commons = np.mean(np.where(active, theta * Kt, 0.0), axis=1, keepdims=True)
        spillover_gain = spillover_absorption * public_commons * fals_eff

        raw_K = uK * reinvest * (comp_mult ** config.k_comp_exp)
        p_true = config.p_true_base + config.p_true_fals_gain * fals_eff
        dKt = raw_K * p_true * rng.lognormal(0.0, 0.10, size=(N_mc, m_firms)) + 0.04 * spillover_gain
        dKn = raw_K * (1.0 - p_true) * rng.lognormal(0.0, 0.12, size=(N_mc, m_firms))

        moat_shield = (1.10 * L + 1.05 * R_eff + 0.80 * D) / (0.75 + 1.10 * L + 1.05 * R_eff + 0.80 * D)
        k_leak = np.minimum(0.90, config.k_base_leak + rp.leak_open_coeff * (theta ** config.k_leak_exp) + config.k_moat_leak_coeff * (1.0 - moat_shield))

        Kt = np.where(active, np.maximum(0.01, Kt * (1.0 - k_leak) + dKt), Kt)
        Kn = np.where(active, np.maximum(0.00, Kn * (1.0 - 0.58 * fals_eff - 0.04) + dKn), Kn)
        F = np.where(active, np.maximum(0.01, F * config.f_retention + uF * reinvest * (config.f_gain / f_cong_mult)), F)

        cold_ad_eff = 0.25 / (1.0 + 0.40 * np.log1p(slop))
        proof_cred = 3.2 * (theta ** 0.50) * ((1.0 - theta) ** 1.30) * (Kt ** 0.55) * (purity ** 1.50)
        rep_erosion = 0.22 * (1.0 - purity) * (0.20 + theta)
        slop_decay = 0.055 + 0.055 * (slop / (slop + 5.0))

        D = np.where(active, np.maximum(0.01, D * np.maximum(0.10, 1.0 - slop_decay - rep_erosion) + uD * reinvest * (cold_ad_eff + 1.85 * proof_cred) + 0.025 * proof_cred), D)
        R = np.where(active, np.maximum(0.01, R * np.maximum(0.10, config.r_retention - 0.50 * rep_erosion) + uR * reinvest * (0.22 + 1.75 * proof_cred) + 0.020 * proof_cred * (0.8 + 0.25 * np.minimum(L, 2.0))), R)
        L = np.where(shock_mask, L * 0.70, L)
        D = np.where(shock_mask, D * 0.72, D)
        L = np.where(active, np.maximum(0.01, L * (1.0 - rp.l_erosion) + uL * reinvest * 0.96), L)

        p_dep = 0.20 - 0.16 * ((p_scale_eff - 0.15) / 0.85)
        p_build_eff = 0.20 + 0.85 * ((p_scale_eff - 0.15) / 0.85)
        P = np.where(active, np.maximum(0.0, P * (1.0 - p_dep) + uP * reinvest * p_build_eff), P)

        ev = compute_enterprise_value(cash, P, L, F, Kt, D, R, debt, config)
        newly_bankrupt = active & ((cash <= 0.0) | (ev <= config.bankruptcy_threshold * init_ev))
        bankrupt |= newly_bankrupt
        if np.any(newly_bankrupt):
            cash = np.where(newly_bankrupt, config.liquidation_recovery * init_ev, cash)
            P = np.where(newly_bankrupt, 0.0, P)
            L = np.where(newly_bankrupt, 0.0, L)
            F = np.where(newly_bankrupt, 0.0, F)
            Kt = np.where(newly_bankrupt, 0.0, Kt)
            Kn = np.where(newly_bankrupt, 0.0, Kn)
            D = np.where(newly_bankrupt, 0.0, D)
            R = np.where(newly_bankrupt, 0.0, R)
            debt = np.where(newly_bankrupt, 0.0, debt)
            ev = np.where(newly_bankrupt, config.liquidation_recovery * init_ev, ev)

        # Normalize firm revenue shares among active competitors for HHI
        firm_rev_tot = np.sum(np.where(~bankrupt, revenue, 0.0), axis=1, keepdims=True)
        norm_shares = np.where(firm_rev_tot > 1e-9, np.where(~bankrupt, revenue, 0.0) / np.maximum(firm_rev_tot, 1e-9), 1.0 / m_firms)
        hhi_path[t] = float(np.mean(np.sum(norm_shares ** 2, axis=1)))
        gini_path[t] = float(np.mean(_gini_vectorized(ev)))
        survivors_path[t] = float(np.mean(np.sum(~bankrupt, axis=1)))

    mults = np.maximum(ev / init_ev, config.liquidation_recovery)
    groups = sorted(set(f.group for f in firms))
    rows = []
    for grp in groups:
        idx = [i for i, f in enumerate(firms) if f.group == grp]
        g_mults = mults[:, idx].ravel()
        g_bkr = bankrupt[:, idx].ravel()
        g_sh = norm_shares[:, idx]
        ce = float(np.exp(np.mean(np.log(np.maximum(g_mults, 1e-6)))))
        rows.append(
            {
                "Group": grp,
                "Firm_Count": len(idx),
                "Median_Mult": round(float(np.median(g_mults)), 3),
                "CE_Mult": round(ce, 3),
                "P10_Mult": round(float(np.percentile(g_mults, 10)), 3),
                "P90_Mult": round(float(np.percentile(g_mults, 90)), 3),
                "Bankruptcy_%": round(float(100.0 * np.mean(g_bkr)), 2),
                "Group_Revenue_Share_%": round(float(100.0 * np.mean(np.sum(g_sh, axis=1))), 2),
            }
        )

    macro = {
        "n_firms": m_firms,
        "horizon_qtr": T_hor,
        "terminal_HHI": round(float(hhi_path[-1]), 4),
        "terminal_Gini": round(float(gini_path[-1]), 4),
        "terminal_Survivors_of_M": round(float(survivors_path[-1]), 2),
        "final_feedback_congestion_mult": round(float(np.mean(f_cong_mult)), 3),
        "final_physical_scarcity_mult": round(float(np.mean(scarcity_p_mult)), 3),
    }
    paths = {"hhi": hhi_path, "gini": gini_path, "survivors": survivors_path}
    return pd.DataFrame(rows), macro, paths


def run_competitive_ecology_experiments(
    kelly_alloc: Allocation,
    two_stage_pol: TwoStagePolicy,
    N_mc: int = 400,
    T_hor: int = 60,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    """Compare Heterogeneous Ecology vs. All-Kelly Clone Crowding vs. Strategic Defection (M=24, 15yr)."""
    kelly_pol = FixedPolicy(kelly_alloc, name="Fixed Kelly")
    reg_pol = FixedPolicy(Allocation(0.00, 0.18, 0.34, 0.28, 0.05, 0.15, 0.11), name="Regulated Triad")
    cre_pol = FixedPolicy(Allocation(0.00, 0.02, 0.34, 0.28, 0.22, 0.14, 0.12), name="Creator Triad")
    open_pol = FixedPolicy(Allocation(0.00, 0.02, 0.44, 0.44, 0.05, 0.05, 0.85), name="Open-Source 85%")
    hermit_pol = FixedPolicy(Allocation(0.00, 0.12, 0.37, 0.35, 0.08, 0.08, 0.00), name="Silent Hermit")
    eq_pol = EqualWeightPolicy(0.10)

    # Contrarian early-physical & licensure-moat defectors when everyone else crowds into F+K+R
    early_phys_defector = TwoStagePolicy(
        stage1=Allocation(0.05, 0.10, 0.35, 0.25, 0.05, 0.20, 0.10),
        stage2=Allocation(0.65, 0.05, 0.12, 0.10, 0.00, 0.08, 0.10),
        switch_threshold=3.0,
        name="Premature-Physical Defector (M=3)",
    )
    scaled_phys_defector = TwoStagePolicy(
        stage1=kelly_alloc,
        stage2=Allocation(0.75, 0.00, 0.09, 0.09, 0.00, 0.07, 0.09),
        switch_threshold=5.2,
        name="Scaled-Physical Defector (M=5.2)",
    )

    # 1. Heterogeneous 24-firm ecosystem
    eco1 = (
        [FirmSpec(i, "1_OpenSource_85%", open_pol) for i in range(4)]
        + [FirmSpec(4 + i, "2_SilentHermit_0%", hermit_pol) for i in range(4)]
        + [FirmSpec(8 + i, "3_EqualWeight", eq_pol) for i in range(4)]
        + [FirmSpec(12 + i, "4_CreatorTriad", cre_pol) for i in range(4)]
        + [FirmSpec(16 + i, "5_RegulatedTriad", reg_pol) for i in range(4)]
        + [FirmSpec(20 + i, "6_FixedKelly", kelly_pol) for i in range(2)]
        + [FirmSpec(22 + i, "7_OptTwoStage", two_stage_pol) for i in range(2)]
    )

    # 2. All-Kelly Clone Crowding (24 identical Kelly firms competing for the same customers & feedback)
    eco2 = [FirmSpec(i, "All_Kelly_Clones", kelly_pol) for i in range(24)]

    # 3. Crowded Kelly Market with 4 Contrarian Defectors (20 Kelly Clones + 2 Early-Physical + 2 Moat/Channel)
    eco3 = (
        [FirmSpec(i, "1_Crowded_Kelly_Clones", kelly_pol) for i in range(20)]
        + [FirmSpec(20 + i, "2_Premature_Physical_M3", early_phys_defector) for i in range(2)]
        + [FirmSpec(22 + i, "3_Scaled_Physical_Defector_M5", scaled_phys_defector) for i in range(2)]
    )

    all_rows = []
    macros: Dict[str, Any] = {}
    all_paths: Dict[str, Dict[str, np.ndarray]] = {}

    for label, specs in [
        ("Heterogeneous_Ecology", eco1),
        ("All_Kelly_Crowding", eco2),
        ("Crowded_Market_With_Defectors", eco3),
    ]:
        df, mac, pth = simulate_competitive_economy(specs, T_hor=T_hor, N_mc=N_mc, seed=seed)
        df.insert(0, "Ecology", label)
        all_rows.append(df)
        macros[label] = mac
        all_paths[label] = pth

    return pd.concat(all_rows, ignore_index=True), macros, all_paths
