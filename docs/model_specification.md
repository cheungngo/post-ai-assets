# Mathematical Model Specification & Calibration Changelog

## 1. Exogenous Macro Dynamics
Over discrete quarterly steps $t \in \{0, 1, \dots, T\}$ ($T = 40$ for 10-year baseline; $T = 60$ for 15-year long-horizon analysis):

- **Inference Cost Deflation:** $c(t) = \exp(-\gamma_c t)$
- **Sub-linear Compute Leverage Multiplier:** $\Lambda_c(t) = c(t)^{-\eta}$ with $\eta = 0.26$
- **Synthetic Slop & Clone Flood:** $S(t) = \exp(\gamma_s t)$

| Regime | $\gamma_c$ (qtr$^{-1}$) | $\gamma_s$ (qtr$^{-1}$) | $\kappa_{\text{scrape}}$ | $\delta_L$ (qtr$^{-1}$) |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` | 0.10 | 0.065 | 0.48 | 0.055 |
| `hyper_slop` | 0.10 | 0.105 | 0.68 | 0.055 |
| `deregulation` | 0.10 | 0.065 | 0.48 | 0.120 |
| `extreme_compute` | 0.16 | 0.065 | 0.48 | 0.055 |

## 2. State Vector & Reinvestment Control
Each agent maintains seven state variables $\mathbf{x}_t = (P_t, L_t, F_t, K_t^+, K_t^-, D_t, R_t)$ plus enterprise capital $W_t$, controlled by simplex weights $\mathbf{u} = (u_P, u_L, u_F, u_K, u_D, u_R) \in \Delta^5$ and Two-Tier public surface exposure $\theta \in [0, 1]$.

Quarterly reinvestment capacity scales sub-linearly with enterprise wealth:
$$I_t = 0.22 \cdot \max(W_t, 0.08)^{0.72}$$

## 3. Coupled Asset Transition Equations
1. **Empirical Falsification Filter ($F_t$):**
   $$\phi(F_t) = \frac{F_t}{F_t + 0.38}, \qquad F_{t+1} = \max\big(0.01,\; 0.91 F_t + 1.05 u_F I_t\big)$$
2. **Private Refined Knowledge ($K_t^+, K_t^-$) & Signal Purity ($\rho_t$):**
   $$R_K = u_K I_t \Lambda_c(t)^{0.46}, \qquad p_{\text{true}}(F_t) = 0.12 + 0.85 \phi(F_t)$$
   $$M_t = \frac{1.10 L_t + 1.05 R_t + 0.80 D_t}{0.75 + 1.10 L_t + 1.05 R_t + 0.80 D_t}, \qquad \delta_{\text{leak}}(\theta, M_t) = \min\big(0.90,\; 0.03 + \kappa_{\text{scrape}} \theta^{1.45} + 0.17(1 - M_t)\big)$$
   $$K_{t+1}^+ = \max\big(0.01,\; (1 - \delta_{\text{leak}}) K_t^+ + R_K p_{\text{true}} \varepsilon_t^+\big), \quad \varepsilon_t^+ \sim \text{LogNormal}(0, 0.10^2)$$
   $$K_{t+1}^- = \max\big(0.00,\; (1 - 0.58 \phi(F_t) - 0.04) K_t^- + R_K (1 - p_{\text{true}}) \varepsilon_t^-\big), \quad \varepsilon_t^- \sim \text{LogNormal}(0, 0.12^2)$$
   $$\rho_t = \frac{K_t^+}{K_t^+ + 1.65 K_t^- + 10^{-6}}$$
3. **Proof-Seeded Trust ($D_t$) & Relational Capital ($R_t$):**
   $$\Psi_t = 3.2\, \theta^{0.50} (1 - \theta)^{1.30} (K_t^+)^{0.55} \rho_t^{1.50}$$
   $$D_{t+1} = \max\Big(0.01,\; D_t\big(1 - \delta_S(S_t) - \delta_{\text{rep}}(\rho_t, \theta)\big) + u_D I_t \big(e_{\text{cold}}(S_t) + 1.85 \Psi_t\big) + 0.025 \Psi_t\Big)$$
   $$R_{t+1} = \max\Big(0.01,\; R_t\big(0.93 - 0.50 \delta_{\text{rep}}(\rho_t, \theta)\big) + u_R I_t \big(0.22 + 1.75 \Psi_t\big) + 0.020 \Psi_t\big(0.8 + 0.25\min(L_t, 2)\big)\Big)$$
4. **Liability & Licensure ($L_t$) with Malpractice Tail Risk:**
   Stochastic shock arrives with probability $0.10 (1 - \rho_t)^{1.25}$, inflicting capital loss $(0.14 + 0.25 \min(L_t, 1.5)) W_t (1 - \rho_t)$ and penalizing $L_t \leftarrow 0.70 L_t$, $D_t \leftarrow 0.72 D_t$.
5. **Physical Bottlenecks ($P_t$) with Minimum Efficient Scale ($W_{\text{MES}} = 5.0$):**
   Above $W_{\text{MES}}$, depreciation is $4\%/\text{qtr}$ with full toll efficiency (`1.0`); below $W_{\text{MES}}$, sub-scale depreciation is $20\%/\text{qtr}$ with `0.15` toll efficiency.

## 4. Calibration Audit Trail (v0 $\to$ v3)
- **v0 (Scalar Prototype):** Uncalibrated fixed overhead caused premature ruin across all small-node strategies; confirmed baseline overhead scaling issue.
- **v1 (Calibrated Baseline):** Established equilibrium $t=0$ cash-flow parity; revealed excess standalone advantage for $L$ when $D$ lacked curation revenue.
- **v2 (Vectorized Proof-Surface Model):** Vectorized $N=2,500$ runs (~2 ms/strategy); introduced convex scraper leakage $\theta^{1.45}$ and slop-decayed cold marketing; uncovered the interior Two-Tier optimum ($\theta^* \approx 9.2\%$) but still granted free organic $D$/$R$ accrual without active reinvestment ($u_D, u_R = 0$).
- **v3 (Canonical Production Engine):** Coupled proof credibility multiplicatively with active $u_D, u_R$ effort, added coordination saturation $1/(1 + 0.04(K_t^+ + F_t))$ on asset-light engines, and extended the horizon to 60 quarters—revealing both the **90/10 Two-Tier Theorem ($\theta^* = 9.34\%$)** and the **15-Year Stage-2 Physical Lock-In Crossover**.
