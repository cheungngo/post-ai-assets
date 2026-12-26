"""Controlled benchmark suites (Suites A, B, C) for scientifically fair strategy comparisons.

Fixes v3 fairness issues:
- Suite A (Controlled Strategy Experiment): Identical W0=1.0 and identical BALANCED_START
  (exact 1.50 productive asset units) across all policies to isolate strategy effects.
- Suite B (Controlled Endowment Experiment): Identical policy across strictly equalized
  1.50-unit initial endowments to isolate initial-condition effects.
- Suite C (Realistic Archetype Experiment): Realistic differences in initial wealth and
  endowments (e.g. Mega-Cap Infrastructure Baron W0=20, Unmoated Cognitive Worker).
- Clearly distinguishes Pure (100%) vs. Concentrated (80-88%) strategies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from .policies import EqualWeightPolicy, FixedPolicy, Policy, TwoStagePolicy
from .types import Allocation


# Strictly equalized 1.50-unit initial productive endowments (P + L + F + K_true + K_noise + D + R = 1.50)
BALANCED_START: Dict[str, float] = {
    "P": 0.00,
    "L": 0.28,
    "F": 0.35,
    "K_true": 0.35,
    "K_noise": 0.05,
    "D": 0.24,
    "R": 0.23,
}

ENDOWMENT_PROFILES: Dict[str, Dict[str, float]] = {
    "Balanced (1.50u)": BALANCED_START,
    "Knowledge-Heavy (1.50u)": {"P": 0.00, "L": 0.05, "F": 0.05, "K_true": 1.10, "K_noise": 0.10, "D": 0.10, "R": 0.10},
    "Feedback-Heavy (1.50u)": {"P": 0.00, "L": 0.08, "F": 1.12, "K_true": 0.10, "K_noise": 0.02, "D": 0.09, "R": 0.09},
    "Distribution-Heavy (1.50u)": {"P": 0.00, "L": 0.02, "F": 0.05, "K_true": 0.10, "K_noise": 0.08, "D": 1.10, "R": 0.15},
    "Licensure-Heavy (1.50u)": {"P": 0.00, "L": 1.12, "F": 0.08, "K_true": 0.10, "K_noise": 0.02, "D": 0.08, "R": 0.10},
    "Relational-Heavy (1.50u)": {"P": 0.00, "L": 0.08, "F": 0.10, "K_true": 0.12, "K_noise": 0.02, "D": 0.08, "R": 1.10},
    "Physical-Heavy (1.50u)": {"P": 1.05, "L": 0.05, "F": 0.10, "K_true": 0.10, "K_noise": 0.02, "D": 0.09, "R": 0.09},
}


@dataclass(frozen=True)
class BenchmarkEntry:
    """Typed benchmark specification for Suites A, B, and C."""

    name: str
    policy: Optional[Policy]
    init_state: Dict[str, float]
    W0: float = 1.0
    is_worker: bool = False
    suite: str = "A"


def get_suite_a_controlled_strategies(
    kelly_40: Allocation,
    kelly_60: Allocation,
    optimized_two_stage: TwoStagePolicy,
    robust_alloc: Optional[Allocation] = None,
) -> List[BenchmarkEntry]:
    """Suite A: Identical W0=1.0 and identical BALANCED_START; only policy varies."""
    hardcoded_two_stage = TwoStagePolicy(
        stage1=Allocation(0.00, 0.18, 0.33, 0.27, 0.09, 0.13, 0.11),
        stage2=Allocation(0.35, 0.12, 0.20, 0.17, 0.07, 0.09, 0.10),
        switch_threshold=5.0,
        name="Hardcoded Two-Stage (v3 rule)",
    )
    entries = [
        BenchmarkEntry("A0. Equal-Weight Naive (1/6 each, theta=10%)", EqualWeightPolicy(0.10), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A1. Concentrated Private Vault (88% K, theta=0%)", FixedPolicy(Allocation(0.00, 0.02, 0.02, 0.88, 0.04, 0.04, 0.00)), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A2. Concentrated Feedback (86% F, theta=12%)", FixedPolicy(Allocation(0.00, 0.04, 0.86, 0.02, 0.04, 0.04, 0.12)), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A3. Concentrated Attention (82% D, theta=75%)", FixedPolicy(Allocation(0.00, 0.00, 0.02, 0.08, 0.82, 0.08, 0.75)), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A4. Concentrated Licensure (82% L, theta=15%)", FixedPolicy(Allocation(0.00, 0.82, 0.03, 0.03, 0.04, 0.08, 0.15)), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A5. Concentrated Sub-Scale Physical (80% P)", FixedPolicy(Allocation(0.80, 0.04, 0.04, 0.04, 0.04, 0.04, 0.12)), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A6. Open-Source R&D (44% K + 44% F, theta=85%)", FixedPolicy(Allocation(0.00, 0.02, 0.44, 0.44, 0.05, 0.05, 0.85)), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A7. Silent Hermit Vault (K + F, theta=0%)", FixedPolicy(Allocation(0.00, 0.12, 0.37, 0.35, 0.08, 0.08, 0.00)), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A8. Creator Triad (K + F + D + R)", FixedPolicy(Allocation(0.00, 0.02, 0.34, 0.28, 0.22, 0.14, 0.12)), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A9. Regulated/Clinical Triad (K + F + L + R)", FixedPolicy(Allocation(0.00, 0.18, 0.34, 0.28, 0.05, 0.15, 0.11)), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A10. Fixed Kelly (40q-optimized)", FixedPolicy(kelly_40, name="Fixed Kelly 40q"), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A11. Fixed Kelly (60q-optimized)", FixedPolicy(kelly_60, name="Fixed Kelly 60q"), BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A12. Hardcoded Two-Stage (v3 rule)", hardcoded_two_stage, BALANCED_START, 1.0, False, "A"),
        BenchmarkEntry("A13. Optimized Two-Stage (60q-optimized)", optimized_two_stage, BALANCED_START, 1.0, False, "A"),
    ]
    if robust_alloc is not None:
        entries.append(
            BenchmarkEntry("A14. Robust Maximin Policy (Multi-Regime)", FixedPolicy(robust_alloc, name="Robust Maximin"), BALANCED_START, 1.0, False, "A")
        )
    return entries


def get_suite_b_controlled_endowments(policy: Policy) -> List[BenchmarkEntry]:
    """Suite B: Identical policy across strictly equalized 1.50-unit initial endowments."""
    return [
        BenchmarkEntry(f"B. {label}", policy, state, 1.0, False, "B")
        for label, state in ENDOWMENT_PROFILES.items()
    ]


def get_suite_c_realistic_archetypes(
    kelly_40: Allocation,
    optimized_two_stage: TwoStagePolicy,
) -> List[BenchmarkEntry]:
    """Suite C: Realistic differences in capital scale and endowments."""
    return [
        BenchmarkEntry("C0. Unmoated Cognitive Worker (W0=1)", None, BALANCED_START, 1.0, True, "C"),
        BenchmarkEntry("C1. Sovereign Small Node (Kelly 40q, W0=1)", FixedPolicy(kelly_40), BALANCED_START, 1.0, False, "C"),
        BenchmarkEntry("C2. Scaling Sovereign (Opt Two-Stage, W0=1)", optimized_two_stage, BALANCED_START, 1.0, False, "C"),
        BenchmarkEntry(
            "C3. Mid-Market Regulated Firm (W0=5, L+F+K+R)",
            FixedPolicy(Allocation(0.05, 0.18, 0.32, 0.26, 0.04, 0.15, 0.10)),
            {"P": 0.50, "L": 1.20, "F": 1.10, "K_true": 1.00, "K_noise": 0.10, "D": 0.40, "R": 0.70},
            5.0,
            False,
            "C",
        ),
        BenchmarkEntry(
            "C4. Mega-Cap Infrastructure Baron (W0=20, P+D)",
            FixedPolicy(Allocation(0.52, 0.08, 0.10, 0.10, 0.12, 0.08, 0.16)),
            {"P": 8.0, "L": 1.5, "F": 1.5, "K_true": 1.5, "K_noise": 0.2, "D": 4.0, "R": 2.0},
            20.0,
            False,
            "C",
        ),
    ]
