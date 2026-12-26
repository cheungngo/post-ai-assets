"""Post-AI Six-Asset Economy: Stochastic Optimal Control & Monte Carlo Simulation."""

from .model import simulate_v3, ModelConfig, REGIME_PRESETS
from .archetypes import BALANCED_START, get_archetypes
from .optimization import optimize_kelly_portfolio, run_theta_sweep, run_regime_stress_test

__all__ = [
    "simulate_v3",
    "ModelConfig",
    "REGIME_PRESETS",
    "BALANCED_START",
    "get_archetypes",
    "optimize_kelly_portfolio",
    "run_theta_sweep",
    "run_regime_stress_test",
]
