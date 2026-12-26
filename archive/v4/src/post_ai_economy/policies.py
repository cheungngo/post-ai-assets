"""Policy interfaces for fixed, phased, adaptive, and robust resource allocation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from .types import Allocation


class Policy(ABC):
    """Abstract base class for portfolio allocation policies."""

    name: str = "UnnamedPolicy"

    @abstractmethod
    def allocate_vectorized(
        self,
        wealth: np.ndarray,
        quarter: int,
        horizon: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return vectorized (uP, uL, uF, uK, uD, uR, theta) arrays matching wealth.shape."""
        raise NotImplementedError


@dataclass(frozen=True)
class FixedPolicy(Policy):
    """Constant simplex allocation and openness ratio across all quarters."""

    allocation: Allocation
    name: str = "FixedPolicy"

    def allocate_vectorized(
        self,
        wealth: np.ndarray,
        quarter: int,
        horizon: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = wealth.shape
        return (
            np.full(n, self.allocation.physical),
            np.full(n, self.allocation.institutional),
            np.full(n, self.allocation.feedback),
            np.full(n, self.allocation.knowledge),
            np.full(n, self.allocation.distribution),
            np.full(n, self.allocation.relational),
            np.full(n, self.allocation.openness),
        )


@dataclass(frozen=True)
class EqualWeightPolicy(Policy):
    """Naive 1/6 equal-weight benchmark policy."""

    openness: float = 0.10
    name: str = "EqualWeightPolicy"

    def __post_init__(self) -> None:
        if not (0.0 <= self.openness <= 1.0):
            raise ValueError(f"Openness must be in [0, 1], got {self.openness}")

    def allocate_vectorized(
        self,
        wealth: np.ndarray,
        quarter: int,
        horizon: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = wealth.shape
        w = 1.0 / 6.0
        return (
            np.full(n, w),
            np.full(n, w),
            np.full(n, w),
            np.full(n, w),
            np.full(n, w),
            np.full(n, w),
            np.full(n, self.openness),
        )


@dataclass(frozen=True)
class TwoStagePolicy(Policy):
    """Parameterized wealth-threshold switching policy pi = (u1, u2, theta1, theta2, M)."""

    stage1: Allocation
    stage2: Allocation
    switch_threshold: float = 5.0
    name: str = "TwoStagePolicy"

    def __post_init__(self) -> None:
        if self.switch_threshold <= 0.0:
            raise ValueError(f"switch_threshold must be positive, got {self.switch_threshold}")

    def allocate_vectorized(
        self,
        wealth: np.ndarray,
        quarter: int,
        horizon: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        big = wealth >= self.switch_threshold
        return (
            np.where(big, self.stage2.physical, self.stage1.physical),
            np.where(big, self.stage2.institutional, self.stage1.institutional),
            np.where(big, self.stage2.feedback, self.stage1.feedback),
            np.where(big, self.stage2.knowledge, self.stage1.knowledge),
            np.where(big, self.stage2.distribution, self.stage1.distribution),
            np.where(big, self.stage2.relational, self.stage1.relational),
            np.where(big, self.stage2.openness, self.stage1.openness),
        )


@dataclass(frozen=True)
class AdaptivePolicy(Policy):
    """Smooth state-dependent policy that ramps physical allocation smoothly above scale."""

    base: Allocation
    mature: Allocation
    midpoint: float = 5.0
    steepness: float = 0.8
    name: str = "AdaptivePolicy"

    def allocate_vectorized(
        self,
        wealth: np.ndarray,
        quarter: int,
        horizon: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        blend = 1.0 / (1.0 + np.exp(-self.steepness * (wealth - self.midpoint)))
        return (
            (1.0 - blend) * self.base.physical + blend * self.mature.physical,
            (1.0 - blend) * self.base.institutional + blend * self.mature.institutional,
            (1.0 - blend) * self.base.feedback + blend * self.mature.feedback,
            (1.0 - blend) * self.base.knowledge + blend * self.mature.knowledge,
            (1.0 - blend) * self.base.distribution + blend * self.mature.distribution,
            (1.0 - blend) * self.base.relational + blend * self.mature.relational,
            (1.0 - blend) * self.base.openness + blend * self.mature.openness,
        )
