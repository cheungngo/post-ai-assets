# Scarcity, Complementarity, and Strategic Crowding in a Post-AI Economy: A Stochastic Six-Asset Model of Knowledge, Feedback, Trust, and Infrastructure (`v5.0.0`)

**Author:** Ngo Cheung (`cheungngo/post-ai-assets`)  
**Release:** v5.0.0 — Micro-Founded, Multi-Agent Competitive & Empirically Benchmarked Platform  
**Date:** December 26, 2026

---

## Abstract

As artificial intelligence commoditizes cognitive production and floods public channels with synthetic content, economic value migrates toward scarce, complementary, and defensible assets. We present **v5.0.0** of the Post-AI Six-Asset Computational Economics Laboratory, modeling Physical Infrastructure ($P$), Institutional Protection & Liability ($L = (G_t, E_t)$), Real-World Empirical Feedback ($F_{\text{eff}}$), Private Refined Knowledge ($K^+/K^-$), Distribution ($D = D^{\text{owned}} + D^{\text{rented}}$), and Relational Capital ($R$). Enforcing exact quarterly cash-flow accounting ($B_{t+1} = B_t + Y_t - O_t - I_t - H_t + \text{Financing}_t$, max residual `0.00e+00`) and a three-stage out-of-sample protocol (50,000 untouched test trajectories per policy), we evaluate controlled suites, four competing structural models (A–D), six optimization algorithms, 201-point openness profiles, 10 counterfactual ablations, Saltelli/Jansen Sobol indices, 16 macro shocks plus Markov switching, Simulated Method of Moments (SMM) empirical calibration, and a 24-firm multi-agent competitive economy. We establish five core findings: (1) deducting unbilled reinvestment bankrupts unmodified v3 parameters, proving cash-flow discipline is foundational; (2) the $F+K+R$ triad (`45%–49% F`, `22%–26% K`, `20%–28% R`) and interior disclosure optimum (`7.46%–10.15%`, 5% CE band `[8.0%, 12.0%]`) persist across all four structural models, while owned distribution ($D^{\text{owned}}$) revives (`12.9%`) under relational bandwidth caps; (3) paired bootstrap tests on 5,000 untouched paths refute v3's hardcoded Two-Stage rule (`142.1×` vs. `208.8×` CE for 60q Fixed Kelly) while confirming that an optimized Two-Stage policy (`M*=15.0, P=78.8%`) doubles Fixed Kelly (`423.0×` CE, winning `99.98%` of paired worlds); (4) Sobol total-order indices reveal that variance is dominated by nonlinear interactions (`F_half` $S_{Ti}=0.725$, `noise_penalty` $S_{Ti}=0.445$); and (5) in a 24-firm competitive market, universal adoption of the asset-light Kelly strategy ("All-Kelly Crowding") inflates feedback costs `2.30×` and erodes CE by **95.6%** (`208.8× -> 9.17×`), whereas scaled physical bottleneck defectors (`M = 5.2`) capture **62.34%** of industry revenue (`121.0×` CE).

---

## 1. Introduction
Declining AI inference costs reduce the marginal price of generic analysis, code, and content toward energy and hardware floors, while synthetic information ("slop") degrades cold public signaling. Rather than treating capital as a homogeneous stock $K$, enterprises must coordinate epistemic validation, legal accountability, trusted distribution, and physical bottlenecks.

## 2. Research Questions and Contributions
1. Which strategies survive when reinvestment is strictly self-financed out of earned operating cash flow?
2. Do the asset-light $F+K+R$ allocation and interior public disclosure optimum survive competing functional forms and sub-asset micro-foundations?
3. Under horizon-matched 15-year evaluation, does dynamic physical transition outperform fixed asset-light compounding?
4. What happens in general/competitive equilibrium when every enterprise adopts the single-agent Kelly portfolio?

## 3. Related Economic Literature
Our framework bridges intangible capital complementarities (Brynjolfsson, Rock & Syverson 2021), information disclosure vs. expropriation (Arrow 1962), logarithmic growth-optimal portfolios (Kelly 1956; Cover & Thomas 2006), variance-based sensitivity analysis (Saltelli et al. 2010), and Schumpeterian multi-agent industry dynamics (Nelson & Winter 1982).

## 4. The Micro-Founded Six-Asset Framework (`assets.py`)
Model D decomposes aggregate stocks into nine micro-founded state variables:
- **Physical ($P_t$):** Subject to construction pipeline lead times (`p_lead_quarters`), endogenous utilization $u_{\text{cap}} \in [0.35, 1.0]$, energy costs, and hardware obsolescence.
- **Institutional Legitimacy vs. Liability ($L_t = (G_t, E_t)$):** Separates entry-barrier protection $G_t$ from liability exposure $E_t$ (mitigated by E&O insurance `l_insurance_mitigation = 0.35`).
- **Effective Empirical Feedback ($F_{\text{eff}}$):** $F_{\text{eff},t} = F_t Q_{\text{fb}} D_{\text{div}} / (1 + \tau_{\text{lat}})$, penalizing delayed or low-diversity telemetry.
- **Private Knowledge ($K_t^+, K_t^-$):** Separates technological obsolescence, competitive replication, disclosure leakage, and falsification-pruned hallucination/noise stock $K_t^-$.
- **Owned vs. Rented Distribution ($D_t = D_t^{\text{owned}} + D_t^{\text{rented}}$):** Owned channels resist algorithmic churn and slop decay (`2.5%` base decay vs. `8.5%+` on rented platforms).
- **Relational Capital ($R_t$):** Incorporates human bandwidth saturation, purity-gated referrals, and multi-quarter post-shock trust scars.

## 5. Economic Accounting and Budget Constraints (`accounting.py`)
Every active trajectory enforces:
$$B_{t+1} = B_t + Y_t - O_t - I_t - H_t + \text{Financing}_t, \qquad V_t = B_t + \sum_{i} v_i A_{i,t} - D_t^{\text{debt}}$$
with working-capital floor $B_{\text{floor}} = \max(0.25 W_0, 2.5 O_t)$ and absorbing bankruptcy ($B_t \le 0$ or $V_t \le 0.05 V_0$). Across all v5.0 runs, maximum numerical accounting residual is `0.00e+00`.

## 6. Stochastic State-Space Model
The state vector $X_t = (B_t, P_t, G_t, E_t, F_t, K_t^+, K_t^-, D_t^{\text{owned}}, D_t^{\text{rented}}, R_t, D_t^{\text{debt}}, Z_t)$ evolves under control $a_t = (u_P, u_L, u_F, u_K, u_D, u_R, \theta) \in \Delta^5 \times [0,1]$ and exogenous or Markov-switched regime $Z_t$.

## 7. Asset Complementarity and Knowledge Quality
Signal purity $\rho_t = K_t^+ / (K_t^+ + 1.65 K_t^- + 10^{-6})$ links empirical falsification directly to production output ($\propto \rho_t^{1.35}$), reputation decay, and malpractice shock arrival ($0.10(1-\rho_t)^{1.25}$).

## 8. Public Disclosure and Knowledge Leakage
Across a 201-point grid (`np.linspace(0, 1, 201)`), fixed-weight CE peaks at **10.0%** (`33.0×` CE) with a 5% near-optimal band spanning **`[8.0%, 12.0%]`** (2% band `[9.0%, 11.0%]`). Reoptimizing weights at $\theta=0\%$ shifts `46.1%` into $L$ to avoid immediate bankruptcy (`0.64×` CE) but fails to compound; above $\theta=25\%$, distillation triggers a sharp bankruptcy cliff (`100%` bankruptcy by $\theta=50\%$).

## 9. Infrastructure Scale and Dynamic Allocation
Evaluating 8 combinations of `mes_mode` (`absolute`, `relative`) and `mes_transition` (`hard`, `smooth`, `continuous`, `none`) plus a 25-cell $(M \times u_{P,2})$ grid confirms that waiting until `M* = 15.0` before pivoting `78.8%` into $P$ yields **`423.04×` CE** vs. **`208.75×` CE** for 60q Fixed Kelly (`p = 0.9998` paired bootstrap dominance).

## 10. Calibration and Parameter Identification (`calibration.py`)
Two-split SMM calibration on corporate survival and operating ratios (`M1–M4`) yields **`7/8` total moments and `4/4` held-out validation moments (`M5–M8`) within `±1.22 SD`** (`Held-Out Validation RMSE_Z = 0.932`, `Overall Chi2/df = 3.312`).

## 11. Optimization Methodology (`optimization.py`)
Comparing six algorithms on untouched out-of-sample trajectories (`N=10,000` across independent test seeds `301, 302`) shows tight convergence across `Powell` (`32.838×` CE), `COBYLA` (`32.739×`), `SLSQP` (`32.722×` in `2.71s`, 68 evals), and `L-BFGS-B` (`32.612×`), outperforming coarse `Differential Evolution` (`26.410×`) and `Random Simplex` (`5.475×`).

## 12. Monte Carlo Experimental Design
Training uses seed `101`, policy selection uses independent validation seeds `201..203`, and final metrics report untouched test seeds `301..305` (50,000 trajectories). Convergence up to $N=50,000$ stabilizes median wealth at `34.98×` (95% CI `[34.92×, 35.06×]`, `SE(LogW) = 0.00145`) and pins rare tail bankruptcy at `0.004%` (95% upper bound `0.0146%`).

## 13. Baseline Controlled Results (Suites A, B, C)
In Suite A (`N=5,000`, `seed=301`), concentrated single-asset, 85% open-source, 0% silent hermit, and naive 1/6 equal-weight strategies suffer `97.1%–100.0%` bankruptcy. Coupled Triads (`7.98×–13.42×` CE at 10yr; `74.37×–124.98×` at 15yr), Fixed Kelly (`32.82×` at 10yr; `208.75×` at 15yr), Robust Maximin (`31.47×` at 10yr; `202.86×` at 15yr, highest 10yr Sharpe `2.27` and highest 10yr CVaR-5% `14.97×`), and Optimized Two-Stage (`423.04×` at 15yr, CVaR-5% `238.69×`) dominate. Suite B proves balanced initial seed endowments are critical under self-financing constraints.

## 14. Global Sensitivity (Sobol & LHS) and Ablations
Saltelli/Jansen Sobol decomposition reveals extreme interaction structure: `F_half` ($S_i = 0.279, S_{Ti} = 0.725$), `noise_penalty` ($S_i = 0.000, S_{Ti} = 0.445$), and `reinvest_rate` ($S_i = 0.073, S_{Ti} = 0.225$) lead total variance. Counterfactual ablations show `No Relational Moat` causes total collapse (`Δ LogW = -7.41`), while `No AI Cost Decline` cuts CE by `89.9%` (`32.99× -> 3.35×`).

## 15. Alternative Structural Specifications & Sector Calibrations
Across Models A (`32.81×` CE, $\theta^*=10.14\%$), B Conservative (`13.00×`, $\theta^*=7.46\%$), C Calibrated (`27.36×`, $\theta^*=9.67\%$), and D Micro-Decomposed (`22.30×`, $\theta^*=8.50\%$, `9.0% L`), core qualitative rankings hold. Under Model D sector calibrations, **Professional Services allocates `12.9%` to Distribution (`83.4%` retained in $D^{\text{owned}}$)** and `7.4%` to Licensure; **Healthcare** allocates `9.2%` to Licensure and `3.4%` to Distribution (`42.49×` CE); while **Digital Media** stagnates (`0.90×` CE, `7.80%` bankruptcy).

## 16. Multi-Agent Competitive Economy (`competition.py`)
In a 24-firm market with concave demand expansion and endogenous congestion:
- **Heterogeneous Ecology:** 12/24 firms survive (`HHI = 0.3000`, `Gini = 0.7910`); Two-Stage Sovereigns capture `75.01%` of revenue (`359.16×` CE), while Fixed Kelly drops to `33.43×` CE.
- **All-Kelly Clone Crowding:** 24 identical Kelly firms inflate feedback costs `2.30×`, push physical scarcity to `2.40×`, and compress per-firm 15-year CE by **95.6%** (`208.75× -> 9.17×`).
- **Strategic Defection:** Premature physical pivots (`M=3.0`) fail (`0.67×` CE, `11.1%` bankruptcy), whereas **Scaled Physical Defectors (`M=5.2`)** capture **`62.34%` of market revenue** and **`121.00×` CE** (`11.4×` above crowded Kelly clones).

## 17. Strategic Implications
1. Build an asset-light $F+K+R$ cash engine first, exposing ~`8%–11%` verified public proof while keeping ~`90%` proprietary.
2. Invest distribution budgets primarily into **owned direct channels ($D^{\text{owned}}$)** rather than rented algorithmic feeds, especially once founder/partner relational bandwidth saturates.
3. Monitor competitor crowding: in an uncrowded niche, stay asset-light until `~12–15×` initial scale; in a crowded AI-native market where everyone chases feedback loops, pivot into scarce physical/compute/regulatory bottlenecks as soon as Minimum Efficient Scale (`~5×`) is cleared.

## 18. Limitations and Falsification Conditions
- **Existential Macro Vulnerabilities:** Across 17 stress environments, asset-light strategies survive `hyper_slop`, `deregulation`, `ai_plateau`, and `markov_switching`, but fail under `trust_collapse`, `data_restriction`, `demand_recession`, and `combined_crisis` without external credit facilities.
- **Falsification Criteria:** Empirical panel evidence showing (a) durable margins for uncoupled single-asset specialists, (b) open-core ecosystems capturing complementary rents faster than distillation at $\theta > 50\%$, or (c) commoditized cloud overcapacity permanently eliminating physical bottleneck rents would falsify the corresponding hypotheses.

## 19. Conclusion
When cognitive intelligence becomes abundant, economic rents shift first to **coupled empirical validation and trusted relationships**, and ultimately—as competitors crowd those asset-light loops—to **owned channels, institutional shields, and scarce physical bottlenecks**.

---

## Appendices
- **Appendix A (Complete Equations):** Implemented in `src/post_ai_economy/accounting.py`, `assets.py`, `model.py`, and `competition.py`.
- **Appendix B (Parameter Registry):** Machine-readable provenance in `configs/parameters.yaml` and `data/parameter_provenance.csv`.
- **Appendix C (Numerical Algorithms):** 6-algorithm optimizer suite and Saltelli/Jansen Sobol estimator in `optimization.py` and `experiments.py`.
- **Appendix D (Complete Result Tables):** Exported in `results/*.csv` and `results/run_summary.json`.
- **Appendix E (Reproduction Instructions):** Run `pytest -v && python3 scripts/run_all.py` (manifest recorded in `results/manifest.json`).
- **Appendix F (Calibration History):** `v0 -> v2` (`scripts/legacy_iterations/`), `v3.0` (`archive/v3/`), `v4.0` (`archive/v4/`), and `v5.0` (`src/post_ai_economy/`).
