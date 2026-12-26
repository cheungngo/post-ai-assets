"""Typed state, allocation, configuration, YAML loading, and result structures for Post-AI Economy v5.0."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import yaml


ASSET_KEYS = ("P", "L", "F", "K", "D", "R")
ASSET_LABELS = (
    "Asset 1: Physical (P)",
    "Asset 2: Liability/Licensure (L)",
    "Asset 3: Empirical Feedback (F)",
    "Asset 4: Private Knowledge (K)",
    "Asset 5: Distribution (D)",
    "Asset 6: Relational Capital (R)",
)


@dataclass(frozen=True)
class Allocation:
    """Validated six-asset reinvestment allocation and public disclosure ratio."""

    physical: float
    institutional: float
    feedback: float
    knowledge: float
    distribution: float
    relational: float
    openness: float
    reinvest_rate: Optional[float] = None

    def __post_init__(self) -> None:
        weights = self.weights_tuple()
        if not all(isfinite(w) and w >= 0.0 for w in weights):
            raise ValueError(f"All allocation weights must be finite and non-negative; got {weights}")
        if not isclose(sum(weights), 1.0, abs_tol=1e-5):
            raise ValueError(f"Allocation weights must sum to 1.0; got {sum(weights):.8f}")
        if not isfinite(self.openness) or not (0.0 <= self.openness <= 1.0):
            raise ValueError(f"Openness (theta) must be in [0, 1]; got {self.openness}")
        if self.reinvest_rate is not None:
            if not isfinite(self.reinvest_rate) or not (0.0 <= self.reinvest_rate <= 1.0):
                raise ValueError(f"Reinvestment rate must be in [0, 1]; got {self.reinvest_rate}")

    def weights_tuple(self) -> Tuple[float, float, float, float, float, float]:
        return (
            self.physical,
            self.institutional,
            self.feedback,
            self.knowledge,
            self.distribution,
            self.relational,
        )

    def as_array(self) -> np.ndarray:
        return np.array(self.weights_tuple(), dtype=float)

    def to_dict(self) -> Dict[str, float]:
        return {
            "P": self.physical,
            "L": self.institutional,
            "F": self.feedback,
            "K": self.knowledge,
            "D": self.distribution,
            "R": self.relational,
            "theta": self.openness,
        }

    @classmethod
    def from_array(
        cls,
        weights: np.ndarray,
        openness: float,
        reinvest_rate: Optional[float] = None,
    ) -> "Allocation":
        w = np.asarray(weights, dtype=float)
        if w.shape != (6,):
            raise ValueError(f"Expected 6 asset weights, got shape {w.shape}")
        w = np.maximum(0.0, w)
        s = float(np.sum(w))
        if s <= 0.0:
            raise ValueError("Sum of weights must be positive")
        w = w / s
        return cls(
            physical=float(w[0]),
            institutional=float(w[1]),
            feedback=float(w[2]),
            knowledge=float(w[3]),
            distribution=float(w[4]),
            relational=float(w[5]),
            openness=float(np.clip(openness, 0.0, 1.0)),
            reinvest_rate=reinvest_rate,
        )


@dataclass(frozen=True)
class RegimeConfig:
    """Macroeconomic regime parameter specification."""

    name: str
    gamma_c: float = 0.10
    gamma_s: float = 0.065
    leak_open_coeff: float = 0.48
    l_erosion: float = 0.055
    energy_cost_mult: float = 1.0
    demand_mult: float = 1.0
    credit_spread: float = 0.02
    r_erosion_add: float = 0.0
    f_cost_mult: float = 1.0
    d_erosion_add: float = 0.0
    p_toll_mult: float = 1.0
    description: str = ""


REGIME_LIBRARY: Dict[str, RegimeConfig] = {
    "baseline": RegimeConfig(
        name="baseline",
        description="Reference post-AI baseline: 10%/qtr inference deflation, 6.5%/qtr slop growth.",
    ),
    "hyper_slop": RegimeConfig(
        name="hyper_slop",
        gamma_s=0.105,
        leak_open_coeff=0.68,
        description="Accelerated synthetic slop flood and aggressive model scraping.",
    ),
    "deregulation": RegimeConfig(
        name="deregulation",
        l_erosion=0.120,
        description="Rapid erosion of licensure and regulatory barriers.",
    ),
    "extreme_compute": RegimeConfig(
        name="extreme_compute",
        gamma_c=0.160,
        description="Accelerated inference cost deflation (+60% faster compute deflation).",
    ),
    "ai_plateau": RegimeConfig(
        name="ai_plateau",
        gamma_c=0.025,
        gamma_s=0.030,
        description="AI capability and cost deflation stall near current frontier.",
    ),
    "compute_scarcity": RegimeConfig(
        name="compute_scarcity",
        gamma_c=0.030,
        energy_cost_mult=1.35,
        p_toll_mult=1.30,
        description="Hardware/power bottlenecks slow inference deflation and raise physical rents.",
    ),
    "energy_shock": RegimeConfig(
        name="energy_shock",
        energy_cost_mult=1.75,
        p_toll_mult=0.90,
        description="Sustained energy cost spike increases physical operating burn.",
    ),
    "credit_crisis": RegimeConfig(
        name="credit_crisis",
        credit_spread=0.08,
        demand_mult=0.88,
        description="Tight financing conditions and mild demand contraction.",
    ),
    "trust_collapse": RegimeConfig(
        name="trust_collapse",
        r_erosion_add=0.06,
        d_erosion_add=0.05,
        gamma_s=0.090,
        description="Widespread deepfake fraud accelerates relational and distribution decay.",
    ),
    "data_restriction": RegimeConfig(
        name="data_restriction",
        f_cost_mult=1.60,
        description="Privacy rules and sensor scarcity raise empirical feedback acquisition costs.",
    ),
    "open_knowledge": RegimeConfig(
        name="open_knowledge",
        leak_open_coeff=0.85,
        description="Rapid distillation and employee mobility accelerate knowledge leakage.",
    ),
    "strong_ip": RegimeConfig(
        name="strong_ip",
        leak_open_coeff=0.22,
        l_erosion=0.030,
        description="Stronger IP enforcement and liability shields slow leakage and L erosion.",
    ),
    "platform_fragmentation": RegimeConfig(
        name="platform_fragmentation",
        d_erosion_add=0.08,
        description="Algorithmic churn and platform lock-in degrade rented distribution.",
    ),
    "infra_overcapacity": RegimeConfig(
        name="infra_overcapacity",
        p_toll_mult=0.55,
        description="Overbuilt data-center and energy capacity compresses physical tolls.",
    ),
    "demand_recession": RegimeConfig(
        name="demand_recession",
        demand_mult=0.75,
        description="Macroeconomic recession cuts gross revenue across all asset classes.",
    ),
    "combined_crisis": RegimeConfig(
        name="combined_crisis",
        gamma_s=0.100,
        leak_open_coeff=0.65,
        l_erosion=0.095,
        demand_mult=0.82,
        energy_cost_mult=1.30,
        r_erosion_add=0.03,
        description="Compound adverse shock: hyper-slop, deregulation, energy inflation, and recession.",
    ),
}


@dataclass(frozen=True)
class ModelConfig:
    """Complete structural parameter configuration for Post-AI Economy v5.0."""

    # Model family & structural switches
    # model_a_canonical | model_b_conservative | model_c_calibrated | model_d_decomposed
    model_family: str = "model_a_canonical"
    accounting_mode: str = "v4_explicit_cashflow"  # v4_explicit_cashflow | v3_legacy
    mes_mode: str = "absolute"  # absolute | relative
    mes_transition: str = "smooth"  # hard | smooth | continuous | none
    mes_sharpness: float = 1.2
    failure_mode: str = "absorbing"  # absorbing | recoverable | recapitalization | liquidation
    record_mode: str = "full"  # metrics_only | terminal_only | sample_paths | full
    enable_regime_switching: bool = False
    use_decomposed_assets: bool = False

    # Core structural parameters
    eta_compute: float = 0.26
    reinvest_rate: float = 0.22
    reinvest_exp: float = 0.72
    max_reinvest_cash_frac: float = 0.78
    working_capital_floor: float = 0.25
    borrowing_limit_ratio: float = 0.0
    risk_free_rate_annual: float = 0.03

    F_half: float = 0.38
    p_true_base: float = 0.12
    p_true_fals_gain: float = 0.85
    noise_penalty: float = 1.65
    mes_threshold: float = 5.0
    distress_threshold: float = 0.30
    bankruptcy_threshold: float = 0.05
    liquidation_recovery: float = 0.02

    # Asset transition & revenue parameters
    k_comp_exp: float = 0.46
    k_base_leak: float = 0.03
    k_moat_leak_coeff: float = 0.17
    k_leak_exp: float = 1.45
    f_retention: float = 0.91
    f_gain: float = 1.05
    r_retention: float = 0.93
    r_bandwidth_sat: float = 0.0
    p_lead_quarters: int = 0

    # Micro-decomposed sub-asset parameters (Section 3.2, active when use_decomposed_assets=True)
    d_owned_invest_share: float = 0.65  # share of u_D invested in owned vs rented channels
    l_insurance_mitigation: float = 0.35  # E&O insurance reduction of tail liability exposure E_t
    f_quality_diversity: float = 0.92  # Q_feedback * D_diversity factor
    f_latency_quarters: float = 0.15  # tau_latency penalty in F_eff = F*Q*D / (1 + tau)
    k_tech_obsolescence: float = 0.022  # quarterly technological obsolescence of K_true
    r_referral_gain: float = 0.035  # organic referral accretion from high-purity relational stock
    p_obsolescence_add: float = 0.015  # hardware generation obsolescence on P

    engine_scale: float = 1.88
    engine_comp_exp: float = 0.36
    engine_sat_coeff: float = 0.04
    static_license_scale: float = 0.058
    physical_toll_scale: float = 0.28
    physical_toll_comp_exp: float = 0.54
    fixed_burn: float = 0.038
    noise_vol: float = 0.022

    # Valuation unit prices for enterprise value V_t = B_t + sum(v_i * A_i) - Debt_t
    val_P: float = 0.45
    val_L: float = 0.20
    val_F: float = 0.22
    val_K: float = 0.25
    val_D: float = 0.15
    val_R: float = 0.22

    # Ablation switches (all True by default)
    enable_leakage: bool = True
    enable_proof_cred: bool = True
    enable_slop_growth: bool = True
    enable_feedback_purity: bool = True
    enable_relational_moat: bool = True
    enable_mes_threshold: bool = True
    enable_liability_shocks: bool = True
    enable_knowledge_contamination: bool = True
    enable_complementarity: bool = True
    enable_ai_cost_decline: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_model_family_config(family: str, **overrides: Any) -> ModelConfig:
    """Return canonical configuration for Model A, B, C, or D with optional overrides."""
    base: Dict[str, Any] = {}
    if family == "model_a_canonical":
        base = {
            "model_family": "model_a_canonical",
            "accounting_mode": "v4_explicit_cashflow",
            "mes_mode": "absolute",
            "mes_transition": "smooth",
            "failure_mode": "absorbing",
            "r_bandwidth_sat": 0.0,
            "p_lead_quarters": 0,
            "use_decomposed_assets": False,
        }
    elif family == "model_b_conservative":
        base = {
            "model_family": "model_b_conservative",
            "accounting_mode": "v4_explicit_cashflow",
            "mes_mode": "absolute",
            "mes_transition": "smooth",
            "failure_mode": "absorbing",
            "k_leak_exp": 1.0,
            "r_bandwidth_sat": 0.18,
            "p_lead_quarters": 1,
            "use_decomposed_assets": False,
        }
    elif family == "model_c_calibrated":
        base = {
            "model_family": "model_c_calibrated",
            "accounting_mode": "v4_explicit_cashflow",
            "mes_mode": "absolute",
            "mes_transition": "smooth",
            "failure_mode": "absorbing",
            "r_bandwidth_sat": 0.10,
            "p_lead_quarters": 2,
            "reinvest_rate": 0.25,
            "f_gain": 0.95,
            "engine_scale": 1.95,
            "use_decomposed_assets": False,
        }
    elif family == "model_d_decomposed":
        # Full micro-decomposed sub-asset engine (Section 3.2):
        # L = (G_t, E_t), D = D_owned + D_rented, F_eff latency/diversity, K obsolescence, R referrals & scar
        base = {
            "model_family": "model_d_decomposed",
            "accounting_mode": "v4_explicit_cashflow",
            "mes_mode": "absolute",
            "mes_transition": "smooth",
            "failure_mode": "absorbing",
            "r_bandwidth_sat": 0.16,
            "p_lead_quarters": 2,
            "reinvest_rate": 0.24,
            "engine_scale": 2.08,
            "use_decomposed_assets": True,
        }
    else:
        raise ValueError(
            f"Unknown model family '{family}'. Choose from model_a_canonical, "
            "model_b_conservative, model_c_calibrated, model_d_decomposed."
        )
    base.update(overrides)
    return ModelConfig(**base)


def load_yaml_scenario(path: Path) -> Tuple[ModelConfig, RegimeConfig]:
    """Load a versioned YAML scenario specifying ModelConfig and RegimeConfig."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    family = raw.get("model_family", "model_c_calibrated")
    cfg = get_model_family_config(family, **raw.get("config_overrides", {}))
    reg_name = raw.get("regime_name", path.stem)
    reg = RegimeConfig(name=reg_name, **raw.get("regime_overrides", {}))
    return cfg, reg


@dataclass
class SimulationResult:
    """Structured simulation output separating raw computational metrics from formatted tables."""

    raw_metrics: Dict[str, Any]
    formatted_metrics: Dict[str, Any]
    terminal_multipliers: np.ndarray
    ev_paths: Optional[np.ndarray] = None
    cash_paths: Optional[np.ndarray] = None
    survival_curve: Optional[np.ndarray] = None
    accounting_max_residual: float = 0.0
    accounting_ledger: Optional[Dict[str, float]] = None
    subasset_summary: Optional[Dict[str, float]] = None
