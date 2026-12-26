"""Standardized strategic archetypes for the Post-AI 6-Asset Economy."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

BALANCED_START: Dict[str, float] = {
    "P": 0.0,
    "L": 0.28,
    "F": 0.35,
    "K_true": 0.35,
    "K_noise": 0.05,
    "D": 0.24,
    "R": 0.23,
}

ArchetypeSpec = Tuple[
    str,
    str,
    Optional[Tuple[float, float, float, float, float, float, float]],
    Dict[str, float],
    float,
    bool,
]


def get_archetypes(
    w_kelly: np.ndarray,
    theta_kelly: float,
) -> List[ArchetypeSpec]:
    """Return all 13 benchmark strategic archetypes (0-12) with equalized 1.50-unit endowments."""
    return [
        (
            "0. Unmoated Cognitive Worker (Standard Labor)",
            "fixed",
            None,
            BALANCED_START,
            1.0,
            True,
        ),
        (
            "1. Pure Private Vault (K Only -> Echo Chamber)",
            "fixed",
            (0.00, 0.02, 0.02, 0.88, 0.04, 0.04, 0.00),
            {"P": 0.0, "L": 0.05, "F": 0.05, "K_true": 1.20, "K_noise": 0.15, "D": 0.10, "R": 0.10},
            1.0,
            False,
        ),
        (
            "2. Pure Empirical Data (F Only -> Data Graveyard)",
            "fixed",
            (0.00, 0.04, 0.86, 0.02, 0.04, 0.04, 0.12),
            {"P": 0.0, "L": 0.10, "F": 1.20, "K_true": 0.05, "K_noise": 0.02, "D": 0.08, "R": 0.07},
            1.0,
            False,
        ),
        (
            "3. Pure Attention / Influencer (D Only -> Slop Decay)",
            "fixed",
            (0.00, 0.00, 0.02, 0.08, 0.82, 0.08, 0.75),
            {"P": 0.0, "L": 0.00, "F": 0.05, "K_true": 0.10, "K_noise": 0.10, "D": 1.20, "R": 0.15},
            1.0,
            False,
        ),
        (
            "4. Static License Rentier (L Only, No K/F Engine)",
            "fixed",
            (0.00, 0.82, 0.03, 0.03, 0.04, 0.08, 0.15),
            {"P": 0.0, "L": 1.20, "F": 0.05, "K_true": 0.08, "K_noise": 0.02, "D": 0.07, "R": 0.10},
            1.0,
            False,
        ),
        (
            "5. Sub-Scale Hardware Buyer (Small W0 Chasing P)",
            "fixed",
            (0.80, 0.04, 0.04, 0.04, 0.04, 0.04, 0.12),
            {"P": 1.10, "L": 0.05, "F": 0.10, "K_true": 0.10, "K_noise": 0.02, "D": 0.08, "R": 0.07},
            1.0,
            False,
        ),
        (
            "6. Open-Source / Unmoated R&D (K + F, Open=85%)",
            "fixed",
            (0.00, 0.02, 0.44, 0.44, 0.05, 0.05, 0.85),
            {"P": 0.0, "L": 0.05, "F": 0.65, "K_true": 0.65, "K_noise": 0.05, "D": 0.08, "R": 0.07},
            1.0,
            False,
        ),
        (
            "7. Silent Hermit Vault (K + F, Open=0%, Zero Proof)",
            "fixed",
            (0.00, 0.12, 0.37, 0.35, 0.08, 0.08, 0.00),
            BALANCED_START,
            1.0,
            False,
        ),
        (
            "8. Creator/Market Sovereign Triad (K + F + D + R)",
            "fixed",
            (0.00, 0.02, 0.34, 0.28, 0.22, 0.14, 0.12),
            {"P": 0.0, "L": 0.05, "F": 0.42, "K_true": 0.42, "K_noise": 0.05, "D": 0.38, "R": 0.23},
            1.0,
            False,
        ),
        (
            "9. Regulated/Clinical Sovereign Triad (K + F + L + R)",
            "fixed",
            (0.00, 0.18, 0.34, 0.28, 0.05, 0.15, 0.11),
            {"P": 0.0, "L": 0.42, "F": 0.42, "K_true": 0.42, "K_noise": 0.05, "D": 0.08, "R": 0.16},
            1.0,
            False,
        ),
        (
            "10. Kelly-Optimal Fixed Sovereign (u*, theta*)",
            "fixed",
            (
                float(w_kelly[0]),
                float(w_kelly[1]),
                float(w_kelly[2]),
                float(w_kelly[3]),
                float(w_kelly[4]),
                float(w_kelly[5]),
                float(theta_kelly),
            ),
            BALANCED_START,
            1.0,
            False,
        ),
        (
            "11. Two-Stage Sovereign (Stage 1 K+F+Moat -> Stage 2 P)",
            "phased_opt",
            None,
            BALANCED_START,
            1.0,
            False,
        ),
        (
            "12. Mega-Cap Infrastructure Baron (W0=20, Owns P + D)",
            "fixed",
            (0.52, 0.08, 0.10, 0.10, 0.12, 0.08, 0.16),
            {"P": 8.0, "L": 1.5, "F": 1.5, "K_true": 1.5, "K_noise": 0.2, "D": 4.0, "R": 2.0},
            20.0,
            False,
        ),
    ]
