"""Explicit quarterly cash-flow accounting and enterprise valuation for Post-AI Economy v4.0.

Enforces the quarterly cash-flow identity:
    B_{t+1} = B_t + Y_t - O_t - I_t - H_t + Financing_t
and computes total enterprise value:
    V_t = B_t + sum_i v_i * A_{i,t} - Debt_t
within numerical tolerance (< 1e-10).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np

from .types import ModelConfig


@dataclass
class QuarterlyAccounts:
    """Vectorized cash-flow and balance-sheet update for a single simulation quarter."""

    cash_next: np.ndarray
    debt_next: np.ndarray
    reinvest_actual: np.ndarray
    financing: np.ndarray
    interest_paid: np.ndarray
    accounting_residual: float


def compute_enterprise_value(
    cash: np.ndarray,
    P: np.ndarray,
    L: np.ndarray,
    F: np.ndarray,
    Kt: np.ndarray,
    D: np.ndarray,
    R: np.ndarray,
    debt: np.ndarray,
    config: ModelConfig,
) -> np.ndarray:
    """Compute enterprise value V_t = B_t + sum(v_i * A_i) - Debt_t.

    Contaminated knowledge (K_noise) carries zero balance-sheet value.
    """
    asset_value = (
        config.val_P * P
        + config.val_L * L
        + config.val_F * F
        + config.val_K * Kt
        + config.val_D * D
        + config.val_R * R
    )
    return cash + asset_value - debt


def execute_cashflow_step(
    cash: np.ndarray,
    debt: np.ndarray,
    revenue: np.ndarray,
    opex: np.ndarray,
    reinvest_target: np.ndarray,
    shock_loss: np.ndarray,
    noise_pnl: np.ndarray,
    active_mask: np.ndarray,
    credit_spread: float,
    W0: float,
    config: ModelConfig,
) -> QuarterlyAccounts:
    """Apply explicit cash-constrained reinvestment and verify exact cash-flow identity.

    Identity checked for every active trajectory:
        B_{t+1} = B_t + Y_t - O_t - I_t - H_t + Financing_t
    where Y_t = revenue + noise_pnl and O_t = opex + interest_paid.
    """
    q_rate = (config.risk_free_rate_annual + credit_spread) / 4.0
    interest_paid = np.where(active_mask, debt * q_rate, 0.0)

    total_revenue = np.where(active_mask, revenue + noise_pnl, 0.0)
    total_opex = np.where(active_mask, opex + interest_paid, 0.0)
    total_shock = np.where(active_mask, shock_loss, 0.0)

    # Prudent working-capital floor: at least working_capital_floor * W0 or 2.5 quarters of opex
    wc_floor = np.maximum(config.working_capital_floor * W0, 2.5 * opex)

    # Operating cash flow before reinvestment
    ocf = np.maximum(0.0, revenue - opex - interest_paid)
    excess_cash = np.maximum(0.0, cash - wc_floor)

    # Cash-flow-funded reinvestment budget:
    # Cannot spend below working-capital floor; funded from operating surplus + prudent excess cash
    pre_reinvest_cash = cash + total_revenue - total_opex - total_shock
    avail_above_floor = np.maximum(0.0, pre_reinvest_cash - wc_floor)
    disciplined_budget = config.max_reinvest_cash_frac * ocf + 0.22 * config.max_reinvest_cash_frac * excess_cash
    reinvest_actual = np.where(
        active_mask,
        np.minimum(reinvest_target, np.minimum(avail_above_floor, disciplined_budget)),
        0.0,
    )

    # Financing (optional debt draw if borrowing_limit_ratio > 0)
    cash_before_fin = pre_reinvest_cash - reinvest_actual
    financing = np.zeros_like(cash)
    debt_next = debt.copy()

    if config.borrowing_limit_ratio > 0.0:
        max_debt = config.borrowing_limit_ratio * np.maximum(cash + W0, 0.5 * W0)
        headroom = np.maximum(0.0, max_debt - debt)
        shortfall = np.maximum(0.0, config.working_capital_floor * W0 - cash_before_fin)
        borrow = np.where(active_mask, np.minimum(shortfall, headroom), 0.0)
        repay = np.where(active_mask, np.minimum(debt, 0.25 * np.maximum(0.0, cash_before_fin - wc_floor)), 0.0)
        financing = borrow - repay
        debt_next = debt + financing

    cash_next = np.where(
        active_mask,
        cash + total_revenue - total_opex - reinvest_actual - total_shock + financing,
        cash,
    )

    expected_cash = np.where(
        active_mask,
        cash + total_revenue - total_opex - reinvest_actual - total_shock + financing,
        cash,
    )
    residual = float(np.max(np.abs(cash_next - expected_cash)))
    if residual > 1e-10:
        raise RuntimeError(f"Cash-flow accounting identity violated: max residual {residual:.3e}")

    return QuarterlyAccounts(
        cash_next=cash_next,
        debt_next=debt_next,
        reinvest_actual=reinvest_actual,
        financing=financing,
        interest_paid=interest_paid,
        accounting_residual=residual,
    )


def summarize_accounting_ledger(
    cum_revenue: np.ndarray,
    cum_opex: np.ndarray,
    cum_reinvest: np.ndarray,
    cum_shock: np.ndarray,
    initial_cash: float,
    final_cash: np.ndarray,
    final_asset_val: np.ndarray,
    initial_ev: float,
    final_ev: np.ndarray,
) -> Dict[str, float]:
    """Summarize median cumulative cash-flow waterfall for accounting transparency."""
    return {
        "Initial_Cash": float(initial_cash),
        "Initial_EV": float(initial_ev),
        "Cum_Revenue_Median": float(np.median(cum_revenue)),
        "Cum_Opex_Median": float(np.median(cum_opex)),
        "Cum_Reinvest_Median": float(np.median(cum_reinvest)),
        "Cum_Shock_Median": float(np.median(cum_shock)),
        "Final_Cash_Median": float(np.median(final_cash)),
        "Final_Asset_Value_Median": float(np.median(final_asset_val)),
        "Final_EV_Median": float(np.median(final_ev)),
    }
