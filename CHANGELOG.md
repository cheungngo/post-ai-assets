# Changelog

## [5.0.0] - 2026-12-26
### Major Scientific & Architectural Milestones
- **Archived v4.0 baseline** in `archive/v4/` alongside `archive/v3/`.
- **Micro-Founded Sub-Asset Engine (`assets.py`, Model D)**: Decomposed $L_t = (G_t, E_t)$ (legitimacy vs. liability exposure with E&O mitigation), $D_t = D_t^{\text{owned}} + D_t^{\text{rented}}$ (owned direct vs. rented algorithmic channels), $F_{\text{eff}}$ (quality, diversity, latency), $K^+$ tech obsolescence + competitive replication, and $R_t$ referrals + post-shock trust scars.
- **24-Firm Multi-Agent Competitive Economy (`competition.py`)**: Endogenous concave industry demand clearing, feedback congestion costs, public knowledge commons spillovers, physical bottleneck scarcity tolls, HHI concentration, and Wealth Gini across Heterogeneous, All-Kelly Crowding, and Contrarian Defector markets.
- **3-Stage Out-of-Sample Protocol & 6-Algorithm Benchmark (`optimization.py`)**: Strict Train $\to$ Validation $\to$ Untouched Final Test (50,000 trajectories per policy), comparing `Powell`, `COBYLA`, `SLSQP`, `L-BFGS-B`, `Differential Evolution`, and `Random Simplex Search`, plus 201-point openness surface.
- **Saltelli/Jansen Sobol Variance Decomposition & N=50,000 Convergence (`experiments.py`)**: First-order ($S_i$) and total-order ($S_{Ti}$) Sobol indices, 2D Stage-Transition response surface, and Kaplan-Meier survival curves.
- **Empirical SMM Calibration & Held-Out Validation (`calibration.py`)**: Two-split SMM fitting on `M1–M4` with held-out evaluation on `M5–M8` (`4/4` held-out moments within `±1.22 SD`, `Validation RMSE_Z = 0.932`), plus YAML sector configs (`configs/industries/*.yaml`) and `data/parameter_provenance.csv`.
- **Interactive Browser Simulator & 12 Publication Figures**: Added `dashboard/index.html`, 12 300-DPI figures, expanded `postai` CLI, `Makefile`, `CONTRIBUTING.md`, 22/22 passing `pytest` tests, and complete 19-section academic manuscript.

## [4.0.0] - 2026-12-26
- Explicit quarterly cash-flow accounting (`0.00e+00` residual), absorbing bankruptcy, controlled Suites A/B/C, Models A/B/C, 10 ablations, LHS sensitivity, and 16 stress regimes + Markov switching.
