"""Statistical, survival, and risk metrics with uncertainty quantification for v4.0.

Fixes v3 issues:
- Unrounded raw metrics for optimization (never round before returning to optimizer)
- Renames Log_Sharpe -> Terminal_Log_Return_to_Dispersion and returns None when std < 1e-9
- Separates Distress, Bankruptcy (absorbing), Recovery, Terminal Loss, and Capital Preservation
- Adds Certainty-Equivalent Multiplier, Annualized Sharpe/Sortino, CVaR-5%, Max Drawdown
- Adds bootstrap 95% CI for median wealth, MC SE for expected log wealth, and exact
  95% upper confidence bound when 0 bankruptcies are observed.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np


def compute_metrics(
    terminal_mults: np.ndarray,
    ev_paths: Optional[np.ndarray],
    distressed: np.ndarray,
    bankrupt: np.ndarray,
    time_to_failure: np.ndarray,
    purity: np.ndarray,
    T_hor: int,
    risk_free_annual: float = 0.03,
    compute_bootstrap: bool = False,
    bootstrap_seed: int = 12345,
    n_bootstrap: int = 400,
) -> Dict[str, Any]:
    """Compute full-precision unrounded metrics from Monte Carlo outcomes."""
    n_mc = int(len(terminal_mults))
    yrs = T_hor / 4.0

    p10, p25, p50, p75, p90 = [float(x) for x in np.percentile(terminal_mults, [10, 25, 50, 75, 90])]
    mean_mult = float(np.mean(terminal_mults))
    cagr = ((max(p50, 1e-6) ** (1.0 / yrs)) - 1.0) * 100.0

    # Log-wealth objective and Certainty-Equivalent Multiplier
    log_ret = np.log(np.maximum(terminal_mults, 1e-6))
    exp_log_w = float(np.mean(log_ret))
    log_w_se = float(np.std(log_ret, ddof=1) / np.sqrt(n_mc)) if n_mc > 1 else 0.0
    ce_mult = float(np.exp(exp_log_w))

    # Fixed terminal dispersion metric (replaces misleading v3 Log_Sharpe)
    log_std = float(np.std(log_ret, ddof=1)) if n_mc > 1 else 0.0
    term_log_disp: Optional[float] = (exp_log_w / log_std) if log_std > 1e-9 else None

    # Annualized periodic risk metrics (when paths are available)
    ann_arith_ret: Optional[float] = None
    ann_vol: Optional[float] = None
    ann_sharpe: Optional[float] = None
    sortino: Optional[float] = None
    max_dd_median: Optional[float] = None

    if ev_paths is not None and ev_paths.shape[1] > 1:
        # Quarterly simple returns on positive wealth paths
        prev = np.maximum(ev_paths[:, :-1], 1e-6)
        q_rets = (ev_paths[:, 1:] - prev) / prev
        # Cross-path average periodic return and volatility
        mean_q = float(np.mean(q_rets))
        std_q = float(np.std(q_rets))
        rf_q = risk_free_annual / 4.0
        ann_arith_ret = mean_q * 4.0 * 100.0
        ann_vol = std_q * 2.0 * 100.0
        if std_q > 1e-9:
            ann_sharpe = ((mean_q - rf_q) / std_q) * 2.0
        downside = np.minimum(q_rets - rf_q, 0.0)
        down_std = float(np.sqrt(np.mean(downside ** 2)))
        if down_std > 1e-9:
            sortino = ((mean_q - rf_q) / down_std) * 2.0

        running_peak = np.maximum.accumulate(ev_paths, axis=1)
        drawdowns = (running_peak - ev_paths) / np.maximum(running_peak, 1e-6)
        max_dd_per_path = np.max(drawdowns, axis=1)
        max_dd_median = float(np.median(max_dd_per_path) * 100.0)

    # Tail risk (CVaR at 5%)
    cutoff = max(1, int(np.floor(0.05 * n_mc)))
    sorted_mults = np.sort(terminal_mults)
    cvar_5 = float(np.mean(sorted_mults[:cutoff]))

    # Separated failure & survival metrics
    distress_count = int(np.sum(distressed))
    bankrupt_count = int(np.sum(bankrupt))
    distress_prob = 100.0 * distress_count / n_mc
    bankrupt_prob = 100.0 * bankrupt_count / n_mc

    # Exact one-sided 95% upper confidence bound on failure probability
    if bankrupt_count == 0:
        bankrupt_95_upper = float((1.0 - (0.05 ** (1.0 / n_mc))) * 100.0)
    else:
        # Wilson upper bound (z = 1.96)
        p_hat = bankrupt_count / n_mc
        z = 1.959963984540054
        denom = 1.0 + z * z / n_mc
        center = (p_hat + z * z / (2.0 * n_mc)) / denom
        half = (z * np.sqrt((p_hat * (1.0 - p_hat) + z * z / (4.0 * n_mc)) / n_mc)) / denom
        bankrupt_95_upper = float(min(1.0, center + half) * 100.0)

    # Recovery probability among distressed paths
    if distress_count > 0:
        recovered = distressed & (~bankrupt) & (terminal_mults >= 0.50)
        recovery_prob = float(100.0 * np.sum(recovered) / distress_count)
    else:
        recovery_prob = 100.0

    # Mean time to bankruptcy among failed paths
    if bankrupt_count > 0:
        mean_ttf: Optional[float] = float(np.mean(time_to_failure[bankrupt]))
    else:
        mean_ttf = None

    terminal_loss_prob = float(100.0 * np.mean(terminal_mults < 1.0))
    capital_pres_prob = float(100.0 * np.mean(terminal_mults >= 1.0))

    raw: Dict[str, Any] = {
        "N_mc": n_mc,
        "Horizon_Qtr": T_hor,
        "Median_Mult": p50,
        "Mean_Mult": mean_mult,
        "P10_Mult": p10,
        "P25_Mult": p25,
        "P75_Mult": p75,
        "P90_Mult": p90,
        "CVaR_5_Mult": cvar_5,
        "CE_Mult": ce_mult,
        "Expected_Log_W": exp_log_w,
        "Expected_Log_W_SE": log_w_se,
        "CAGR_%": cagr,
        "Terminal_Log_Return_to_Dispersion": term_log_disp,
        "Annualized_Arith_Return_%": ann_arith_ret,
        "Annualized_Vol_%": ann_vol,
        "Annualized_Sharpe": ann_sharpe,
        "Sortino_Ratio": sortino,
        "Max_Drawdown_Median_%": max_dd_median,
        "Distress_Prob_%": distress_prob,
        "Bankruptcy_Prob_%": bankrupt_prob,
        "Bankruptcy_Count": bankrupt_count,
        "Bankruptcy_95_Upper_%": bankrupt_95_upper,
        "Recovery_Prob_%": recovery_prob,
        "Mean_Time_to_Failure_Qtr": mean_ttf,
        "Terminal_Loss_Prob_%": terminal_loss_prob,
        "Capital_Preservation_%": capital_pres_prob,
        "End_Purity": float(np.mean(purity)),
    }

    if compute_bootstrap and n_mc >= 20:
        rng = np.random.default_rng(bootstrap_seed)
        idx = rng.integers(0, n_mc, size=(n_bootstrap, n_mc))
        boot_medians = np.median(terminal_mults[idx], axis=1)
        ci_lo, ci_hi = np.percentile(boot_medians, [2.5, 97.5])
        raw["Median_CI95_Low"] = float(ci_lo)
        raw["Median_CI95_High"] = float(ci_hi)

    return raw


def format_metrics(raw: Dict[str, Any], decimals: int = 4) -> Dict[str, Any]:
    """Format raw metrics for reporting without mutating computational outputs."""
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        if v is None or isinstance(v, (bool, int, str)):
            out[k] = v
        elif isinstance(v, float):
            if np.isfinite(v):
                out[k] = round(v, decimals)
            else:
                out[k] = None
        else:
            out[k] = v
    return out
