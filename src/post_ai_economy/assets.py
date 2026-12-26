"""Micro-founded sub-asset state decomposition and transition equations (Section 3.2, v5.0).

Explicitly decomposes aggregate stocks into economically distinct components:
1. Physical (P_t): Construction pipeline lag, capacity utilization u_cap, energy cost, hardware obsolescence.
2. Institutional & Liability L_t = (G_t, E_t): Entry barrier / legitimacy G_t vs. liability exposure E_t.
3. Empirical Feedback F_eff: Observation stock * quality * diversity / (1 + latency).
4. Private Knowledge (K_true, K_noise): Technological obsolescence + competitive replication + scraper leakage.
5. Distribution D_t = D_owned + D_rented: Durable direct channels vs. rented algorithmic platforms.
6. Relational Capital R_t: Retention, bandwidth ceiling, purity-driven referrals, and post-shock trust scars.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from .types import ModelConfig


@dataclass
class DecomposedAssetState:
    """Vectorized 9-stock micro-founded productive state across N_mc trajectories."""

    P: np.ndarray
    G: np.ndarray  # Institutional legitimacy / entry barrier
    E: np.ndarray  # Liability exposure
    F: np.ndarray
    Kt: np.ndarray
    Kn: np.ndarray
    D_owned: np.ndarray
    D_rented: np.ndarray
    R: np.ndarray
    trust_scar: np.ndarray  # Multi-quarter post-shock reputation recovery drag
    p_pipeline: List[np.ndarray]

    @property
    def L_total(self) -> np.ndarray:
        return self.G

    @property
    def D_total(self) -> np.ndarray:
        return self.D_owned + self.D_rented


def init_decomposed_state(init_state: Dict[str, float], n_mc: int, config: ModelConfig) -> DecomposedAssetState:
    """Initialize micro-decomposed sub-assets consistently from standard 1.50-unit endowments."""
    L0 = float(init_state["L"])
    D0 = float(init_state["D"])
    return DecomposedAssetState(
        P=np.full(n_mc, float(init_state["P"])),
        G=np.full(n_mc, L0),
        E=np.full(n_mc, 0.65 * L0 * (1.0 - config.l_insurance_mitigation)),
        F=np.full(n_mc, float(init_state["F"])),
        Kt=np.full(n_mc, float(init_state["K_true"])),
        Kn=np.full(n_mc, float(init_state["K_noise"])),
        D_owned=np.full(n_mc, 0.55 * D0),
        D_rented=np.full(n_mc, 0.45 * D0),
        R=np.full(n_mc, float(init_state["R"])),
        trust_scar=np.zeros(n_mc, dtype=float),
        p_pipeline=[np.zeros(n_mc, dtype=float) for _ in range(max(1, config.p_lead_quarters))],
    )


def compute_decomposed_revenue_and_opex(
    st: DecomposedAssetState,
    ev: np.ndarray,
    comp_mult: float,
    slop: float,
    p_scale_eff: np.ndarray,
    demand_mult: np.ndarray | float,
    energy_mult: np.ndarray | float,
    f_cost_mult: np.ndarray | float,
    p_toll_mult: np.ndarray | float,
    quarter: int,
    config: ModelConfig,
) -> Dict[str, np.ndarray]:
    """Compute effective sub-asset metrics, gross operating revenue, and opex."""
    n_mc = len(ev)

    # Effective feedback discounted by quality, diversity, and latency
    F_eff = (st.F * config.f_quality_diversity) / (1.0 + config.f_latency_quarters)
    fals_eff = (F_eff / (F_eff + config.F_half)) if config.enable_feedback_purity else np.full(n_mc, 0.65)
    purity = (
        st.Kt / (st.Kt + config.noise_penalty * st.Kn + 1e-6)
        if config.enable_knowledge_contamination
        else np.ones(n_mc)
    )

    # Relational effective stock discounted by human bandwidth saturation and active trust scars
    R_raw = st.R * np.maximum(0.35, 1.0 - st.trust_scar)
    R_eff = R_raw / (1.0 + config.r_bandwidth_sat * R_raw) if config.r_bandwidth_sat > 0.0 else R_raw

    # Owned distribution carries 1.35x higher conversion trust than rented platform distribution
    D_eff = 1.25 * st.D_owned + 0.75 * st.D_rented

    if config.enable_complementarity:
        core_prod = (st.Kt ** 0.48) * (F_eff ** 0.44)
    else:
        core_prod = 0.55 * (st.Kt ** 0.72) + 0.55 * (F_eff ** 0.72)

    engine_out = (
        config.engine_scale
        * (comp_mult ** config.engine_comp_exp)
        * core_prod
        / (1.0 + config.engine_sat_coeff * (st.Kt + F_eff))
        * (purity ** 1.35)
    )

    if config.enable_relational_moat:
        trust_num = 1.10 * D_eff + 1.25 * R_eff + 0.18 * st.G
        moat_num = 1.20 * st.G + 0.95 * st.D_owned + 0.45 * st.D_rented + 1.05 * R_eff
    else:
        trust_num = 1.10 * D_eff + 0.18 * st.G
        moat_num = 1.20 * st.G + 0.95 * st.D_owned + 0.45 * st.D_rented

    trust_gate = trust_num / (trust_num + 0.35 * (slop ** 0.36))
    moat_margin = 0.14 + 0.86 * (moat_num / (0.65 + moat_num))

    captured_alpha = engine_out * trust_gate * moat_margin * demand_mult
    static_license_rent = config.static_license_scale * (st.G ** 0.60) * np.exp(-0.028 * quarter) * demand_mult

    # Physical utilization scales with demand & trust access
    utilization = np.clip(0.55 + 0.45 * trust_gate * np.minimum(demand_mult, 1.2), 0.35, 1.0)
    physical_toll = (
        config.physical_toll_scale
        * p_scale_eff
        * utilization
        * p_toll_mult
        * (st.P ** 0.95)
        * (comp_mult ** config.physical_toll_comp_exp)
        * demand_mult
    )

    revenue = captured_alpha + static_license_rent + physical_toll
    # Compliance & insurance cost scales with G and liability exposure E
    opex = (
        config.fixed_burn
        + 0.033 * f_cost_mult * st.F
        + 0.030 * energy_mult * st.P
        + 0.016 * st.D_owned
        + 0.022 * st.D_rented
        + 0.014 * st.G
        + 0.008 * st.E
        + 0.012 * st.R
    )
    return {
        "F_eff": F_eff,
        "fals_eff": fals_eff,
        "purity": purity,
        "R_eff": R_eff,
        "D_eff": D_eff,
        "revenue": revenue,
        "opex": opex,
        "utilization": utilization,
    }


def step_decomposed_assets(
    st: DecomposedAssetState,
    reinvest: np.ndarray,
    uP: np.ndarray,
    uL: np.ndarray,
    uF: np.ndarray,
    uK: np.ndarray,
    uD: np.ndarray,
    uR: np.ndarray,
    theta: np.ndarray,
    fals_eff: np.ndarray,
    purity: np.ndarray,
    R_eff: np.ndarray,
    p_scale_eff: np.ndarray,
    comp_mult: float,
    slop: float,
    leak_coeff: np.ndarray | float,
    l_erosion: np.ndarray | float,
    r_erosion_add: np.ndarray | float,
    d_erosion_add: np.ndarray | float,
    f_cost_mult: np.ndarray | float,
    shock_mask: np.ndarray,
    active: np.ndarray,
    rng: np.random.Generator,
    zero_shock: bool,
    config: ModelConfig,
) -> None:
    """Advance all 9 decomposed sub-assets in place for active trajectories."""
    n_mc = len(reinvest)

    # 1. Knowledge with separate technological obsolescence, competitive replication, and disclosure leakage
    raw_K = uK * reinvest * (comp_mult ** config.k_comp_exp)
    p_true = (
        config.p_true_base + config.p_true_fals_gain * fals_eff
        if config.enable_feedback_purity
        else np.full(n_mc, 0.72)
    )
    eps_pos = np.ones(n_mc) if zero_shock else rng.lognormal(0.0, 0.10, size=n_mc)
    eps_neg = np.ones(n_mc) if zero_shock else rng.lognormal(0.0, 0.12, size=n_mc)

    dKt = raw_K * p_true * eps_pos
    dKn = (raw_K * (1.0 - p_true) * eps_neg) if config.enable_knowledge_contamination else np.zeros(n_mc)

    moat_shield = (
        (1.15 * st.G + 1.05 * R_eff + 0.95 * st.D_owned + 0.35 * st.D_rented)
        / (0.75 + 1.15 * st.G + 1.05 * R_eff + 0.95 * st.D_owned + 0.35 * st.D_rented)
    )
    if config.enable_leakage:
        scraper_leak = leak_coeff * (theta ** config.k_leak_exp)
        comp_replication = 0.14 * (1.0 - moat_shield)
        k_leak = np.minimum(0.92, 0.010 + config.k_tech_obsolescence + scraper_leak + comp_replication)
    else:
        k_leak = np.full(n_mc, 0.010 + config.k_tech_obsolescence)

    st.Kt = np.where(active, np.maximum(0.01, st.Kt * (1.0 - k_leak) + dKt), st.Kt)
    st.Kn = np.where(active, np.maximum(0.00, st.Kn * (1.0 - 0.58 * fals_eff - 0.04) + dKn), st.Kn)

    # 2. Empirical Feedback
    st.F = np.where(
        active,
        np.maximum(0.01, st.F * config.f_retention + uF * reinvest * (config.f_gain / f_cost_mult)),
        st.F,
    )

    # 3. Owned vs. Rented Distribution & Relational Capital with referrals and trust scars
    cold_ad_eff = 0.25 / (1.0 + 0.40 * np.log1p(slop))
    if not config.enable_proof_cred:
        proof_cred = np.full(n_mc, 0.35)
    else:
        proof_cred = 3.2 * (theta ** 0.50) * ((1.0 - theta) ** 1.30) * (st.Kt ** 0.55) * (purity ** 1.50)

    rep_erosion = 0.22 * (1.0 - purity) * (0.20 + theta)
    rented_slop_decay = 0.085 + 0.080 * (slop / (slop + 5.0)) + 1.35 * d_erosion_add
    owned_slop_decay = 0.025 + 0.015 * (slop / (slop + 8.0)) + 0.20 * d_erosion_add

    uD_owned = config.d_owned_invest_share * uD
    uD_rented = (1.0 - config.d_owned_invest_share) * uD

    # Owned channels take more effort to build per dollar (1.45x vs 2.35x) but retain sustainably
    d_owned_in = uD_owned * reinvest * (0.12 + 1.45 * proof_cred) + 0.016 * proof_cred
    d_rented_in = uD_rented * reinvest * (cold_ad_eff + 2.35 * proof_cred) + 0.010 * proof_cred

    st.D_owned = np.where(
        active,
        np.maximum(0.005, st.D_owned * np.maximum(0.15, 1.0 - owned_slop_decay - 0.6 * rep_erosion) + d_owned_in),
        st.D_owned,
    )
    st.D_rented = np.where(
        active,
        np.maximum(0.005, st.D_rented * np.maximum(0.08, 1.0 - rented_slop_decay - 1.2 * rep_erosion) + d_rented_in),
        st.D_rented,
    )

    # Relational capital + high-purity referral network effect + post-shock trust scar decay
    referrals = config.r_referral_gain * R_eff * np.maximum(0.0, purity - 0.75)
    dR_in = (
        uR * reinvest * (0.22 + 1.75 * proof_cred)
        + 0.020 * proof_cred * (0.8 + 0.25 * np.minimum(st.G, 2.0))
        + referrals
    )
    st.trust_scar = np.where(shock_mask, np.minimum(0.60, st.trust_scar + 0.30), st.trust_scar * 0.78)
    st.R = np.where(
        active,
        np.maximum(0.01, st.R * np.maximum(0.10, config.r_retention - r_erosion_add - 0.50 * rep_erosion) + dR_in),
        st.R,
    )

    # 4. Institutional Legitimacy (G) vs. Liability Exposure (E)
    st.G = np.where(shock_mask, st.G * 0.70, st.G)
    st.D_owned = np.where(shock_mask, st.D_owned * 0.80, st.D_owned)
    st.D_rented = np.where(shock_mask, st.D_rented * 0.65, st.D_rented)

    st.G = np.where(active, np.maximum(0.01, st.G * (1.0 - l_erosion) + uL * reinvest * 0.96), st.G)
    # Liability exposure grows with institutional scope and operational scale, mitigated by insurance & purity
    target_E = 0.65 * st.G * (1.0 - config.l_insurance_mitigation) * (1.25 - 0.50 * purity)
    st.E = np.where(active, 0.75 * st.E + 0.25 * target_E, st.E)

    # 5. Physical Bottlenecks (P) with obsolescence and construction pipeline lag
    p_dep = (0.20 - 0.16 * ((p_scale_eff - 0.15) / 0.85)) + config.p_obsolescence_add
    p_build_eff = 0.20 + 0.85 * ((p_scale_eff - 0.15) / 0.85)
    p_inflow = uP * reinvest * p_build_eff
    if config.p_lead_quarters > 0:
        p_completed = st.p_pipeline.pop(0)
        st.p_pipeline.append(np.where(active, p_inflow, 0.0))
    else:
        p_completed = p_inflow
    st.P = np.where(active, np.maximum(0.0, st.P * np.maximum(0.10, 1.0 - p_dep) + p_completed), st.P)
