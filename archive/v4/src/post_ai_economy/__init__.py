"""Post-AI Six-Asset Economy v4.0 — Empirically Grounded, Robust Computational Economics Platform."""

from .types import (
    ASSET_KEYS,
    ASSET_LABELS,
    Allocation,
    ModelConfig,
    REGIME_LIBRARY,
    RegimeConfig,
    SimulationResult,
    get_model_family_config,
)
from .policies import AdaptivePolicy, EqualWeightPolicy, FixedPolicy, Policy, TwoStagePolicy
from .model import compute_mes_threshold, simulate_v3, simulate_v4

__version__ = "4.0.0"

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
    "Policy",
    "FixedPolicy",
    "EqualWeightPolicy",
    "TwoStagePolicy",
    "AdaptivePolicy",
    "compute_mes_threshold",
    "simulate_v4",
    "simulate_v3",
]
