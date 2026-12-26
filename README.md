# Post-AI Six-Asset Economy (`v5.0.0`)

An open-source computational economics laboratory investigating how **Physical Infrastructure ($P$)**, **Institutional Protection & Liability ($L = (G_t, E_t)$)**, **Real-World Empirical Feedback ($F_{\text{eff}}$)**, **Private Refined Knowledge ($K^+/K^-$)**, **Distribution ($D = D^{\text{owned}} + D^{\text{rented}}$)**, and **High-Trust Relational Capital ($R$)** interact, compound, and compete under declining AI inference costs and rising synthetic information abundance.

> **Research Status Disclaimer:** This repository presents an exploratory computational model of a hypothetical post-AI economy. Numerical outcomes are conditional on the specified equations, assumptions, parameter values, and simulation design. They are not empirical forecasts, guaranteed returns, or individualized investment recommendations.

## Major Milestones Implemented in `v5.0.0`

1. **Exact Quarterly Cash-Flow Accounting & Independent Valuation (`accounting.py`):** Enforces $B_{t+1} = B_t + Y_t - O_t - I_t - H_t + \text{Financing}_t$ (`0.00e+00` max residual across all trajectories) and $V_t = B_t + \sum v_i A_{i,t} - \text{Debt}_t$, with absorbing bankruptcy, Kaplan-Meier survival curves, and archived `archive/v3/` and `archive/v4/` baselines.
2. **Micro-Founded Sub-Asset Decompositions (`assets.py`, Model D):** Separates Institutional Legitimacy ($G_t$) from Liability Exposure ($E_t$) with E&O insurance mitigation; splits Owned Direct Channels ($D^{\text{owned}}$) from Rented Algorithmic Platforms ($D^{\text{rented}}$); discounts Empirical Feedback by quality, diversity, and latency ($F_{\text{eff}}$); models technological obsolescence + competitive replication on $K^+$; and incorporates relational referrals and multi-quarter post-shock trust scars.
3. **24-Firm Multi-Agent Competitive Economy (`competition.py`):** Replaces passive exogenous demand with endogenous market clearing across $M = 24$ competing firms (concave aggregate demand pool, endogenous feedback congestion cost, public-disclosure knowledge spillovers, physical bottleneck scarcity pricing, HHI concentration, and Wealth Gini).
4. **Formal 3-Stage Out-of-Sample Protocol & 6-Algorithm Benchmark (`optimization.py`):** Strict Train (`101..103`) $\to$ Validation (`201..203`) $\to$ Untouched Final Test (`301..305`, **50,000 test trajectories per policy**), benchmarking `Powell`, `COBYLA`, `SLSQP`, `L-BFGS-B`, `Differential Evolution`, and `Random Simplex Search`, plus a 201-point openness surface.
5. **Variance-Based Sobol Indices & SMM Empirical Calibration (`experiments.py`, `calibration.py`):** Computes Saltelli/Jansen first-order ($S_i$) and total-order ($S_{Ti}$) Sobol indices, 10 counterfactual ablations, 16-regime + Markov stress tests, $N=50,000$ convergence, and Simulated Method of Moments (SMM) calibration on `M1–M4` with held-out validation on `M5–M8` (`4/4` held-out moments within `±1.22 SD`, `Validation RMSE_Z = 0.932`).
6. **Interactive Browser Lab (`dashboard/index.html`) & `postai` CLI:** Open `dashboard/index.html` in any browser to run interactive client-side Monte Carlo fan charts, or invoke `postai {optimize,simulate,ablation,sobol,competition,calibrate,optimizers,convergence}`.

## Headline `v5.0.0` Quantitative Discoveries

- **50,000-Path Untouched Out-of-Sample Verification:** Multi-start Kelly (`45.4% F / 26.1% K / 28.5% R`, $\theta^* = 10.15\%$) achieves **`32.84×` CE** at 10 years and **`208.78×` CE** at 15 years (`60q-opt`), corroborated within `0.7%` across `Powell` (`32.84×`), `COBYLA` (`32.74×`), `SLSQP` (`32.72×`), and `L-BFGS-B` (`32.61×`).
- **Invariance Across 4 Competing Structural Models (A, B, C, D) & Owned-Channel Revival:** Across Canonical (`32.81×` CE, $\theta^*=10.14\%$), Conservative (`13.00×`, $\theta^*=7.46\%$), Calibrated (`27.36×`, $\theta^*=9.67\%$), and Micro-Decomposed Model D (`22.30×`, $\theta^*=8.50\%$, `49.0% F / 22.2% K / 19.8% R / 9.0% L`), the interior disclosure optimum and $F$-led triad hold. Under tight relational bandwidth (`professional_services`), **Distribution re-enters at `12.9%` (`83.4%` accumulated in durable $D^{\text{owned}}$ stocks)**.
- **Horizon-Matched 15-Year Paired Bootstrap Verdict:** Hardcoded v3 Two-Stage (`M=5, P=35%`) loses to 60q Fixed Kelly (`142.12×` vs. `208.75×` CE; beats Kelly in only `14.88%` of paired worlds). Directly optimized 60q Two-Stage (`M*=15.0, P=78.8%`) reaches **`423.04×` CE** (`CVaR-5% = 238.69×`, Sharpe `2.93`), beating Fixed Kelly in **`99.98%`** of paired worlds (`Δ ln W = +0.706`, 95% CI `[+0.700, +0.713]`).
- **The Multi-Agent Competitive Crowding Discovery ($M=24$ Firms, 15 Years):**
  - *Heterogeneous Market:* 12 of 24 firms survive; industry concentration surges to **`HHI = 0.3000`** (`Gini = 0.7910`), with the 2 Two-Stage Sovereigns capturing **`75.01%` of industry revenue** (`359.16×` CE) while Fixed Kelly compresses from `208.8×` (isolated) to **`33.43×` CE**.
  - *All-Kelly Clone Crowding (24 identical Kelly firms):* Feedback congestion inflates **`2.30×`**, physical scarcity hits **`2.40×`**, and **each Kelly clone's 15-year CE collapses by 95.6% (`208.8× -> 9.17×`)**.
  - *Strategic Defection in a Crowded Market:* Defecting into physical assets prematurely (`M = 3.0`) fails (`0.67×` CE, `11.1%` bankruptcy), whereas **Scaled Physical Defectors (`M = 5.2`, right above MES)** become bottleneck landlords to the 20 asset-light Kelly clones, capturing **`62.34%` of market revenue** and **`121.00×` CE (`11.4×` higher than the crowded Kelly clones' `10.60×` CE)**!
- **Sobol Interaction Dominance:** Saltelli/Jansen Sobol indices prove the economy is overwhelmingly interaction-driven: `F_half` ($S_i = 0.279, S_{Ti} = 0.725$, interaction `0.447`) and `noise_penalty` ($S_i = 0.000, S_{Ti} = 0.445$, interaction `0.445`) govern terminal variance almost entirely through nonlinear coupling rather than additive main effects.

## Quickstart

```bash
pip install -r requirements.txt && pip install -e .
pytest -v
python3 scripts/run_all.py
```

See also: [Traditional Chinese README (`README.zh-Hant.md`)](README.zh-Hant.md) · [Interactive Lab (`dashboard/index.html`)](dashboard/index.html) · [Full 19-Section Manuscript (`manuscript/manuscript.md`)](manuscript/manuscript.md)
