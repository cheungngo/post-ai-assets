"""Post-AI Six-Asset Economy v5.0 — Complete Micro-Founded, Competitive & Empirically Benchmarked Computational Economics Laboratory."""

from .types import (
    ASSET_KEYS,
    ASSET_LABELS,
    Allocation,
    ModelConfig,
    REGIME_LIBRARY,
    RegimeConfig,
    SimulationResult,
    get_model_family_config,
    load_yaml_scenario,
)
from .policies import AdaptivePolicy, EqualWeightPolicy, FixedPolicy, Policy, TwoStagePolicy
from .model import compute_mes_threshold, simulate_v3, simulate_v4, simulate_v5

__version__ = "5.0.0"

__all__ = [
    "__version__",
    "ASSET_KEYS",
    "ASSET_LABELS",
    "Allocation",
    "ModelConfig",
    "RegimeConfig",
    "REGIME_LIBRARY",
    "SimulationResult",
    "get_model_family_config",
    "load_yaml_scenario",
    "Policy",
    "FixedPolicy",
    "EqualWeightPolicy",
    "TwoStagePolicy",
    "AdaptivePolicy",
    "compute_mes_threshold",
    "simulate_v5",
    "simulate_v4",
    "simulate_v3",
]
