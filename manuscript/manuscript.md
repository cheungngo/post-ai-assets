# After Compute Becomes Cheaper Than Water and Electricity: Stochastic Optimal Control, Asymmetric Asset Coupling, and the Two-Tier Theorem in the Post-AI Six-Asset Economy

**Working Paper / Computational Economics Manuscript (v3.0)**  
**Date:** December 26, 2026  
**Repository:** `post-ai-six-assets` (`src/post_ai_economy`, `scripts/run_all.py`)

---

## Abstract

When the marginal cost of general-purpose cognitive inference collapses toward zero, economic value does not merely scale linearly with efficiency; instead, markets undergo a structural **re-pricing of scarcity**. Standard cognitive labor—historically protected by biological replication limits—compresses from a K-shaped distribution into an **i-shaped bifurcation** dominated by a small set of leveraged sovereign nodes. While frontier model training, grid-scale energy infrastructure, and global consumer distribution platforms remain concentrated among hyperscale incumbents, individuals and small-to-mid-sized teams require a formal framework identifying which **non-dilutable means of production** remain viable and how they must be combined.

We formalize a six-asset post-AI taxonomy—Physical Bottlenecks ($P$), Liability & Licensure ($L$), Real-World Empirical Feedback Loops ($F$), Private Refined Knowledge ($K$, decomposed into verified signal $K^+$ and unfalsified noise $K^-$), High-Trust Distribution ($D$), and High-Trust Relational Capital ($R$)—as a coupled stochastic dynamical system driven by exponential inference deflation ($c(t) = e^{-\gamma_c t}$) and synthetic noise flooding ($S(t) = e^{\gamma_s t}$). Using vectorized Monte Carlo simulation ($N = 2,500$ trajectories across 40-quarter and 60-quarter horizons), Powell Kelly log-wealth optimization, and four macroeconomic regime stress tests (`baseline`, `hyper_slop`, `deregulation`, `extreme_compute`), we establish five core results:

1. **Single-Asset Collapse:** Every isolated single-asset strategy—Pure Private Vault (Echo Chamber, terminal purity $\rho_T = 0.03$), Pure Empirical Data (Data Graveyard, $\rho_T = 0.82$), Pure Attention Influencer, Static License Rentier, Sub-Scale Hardware Buyer, and Unmoated Open-Source R&D—suffers **100.0% ruin** (`0.02×` terminal wealth) over 10 years, whereas unmoated cognitive workers experience steady wage compression to **`0.71×`** (`-3.3%` CAGR).
2. **Kelly-Optimal Asset-Light Allocation ($\mathbf{u}^*$):** For an asset-light sovereign node ($W_0 = 1.0$), expected log-wealth maximization converges to **38.75% Real-World Feedback Loops ($F$)**, **30.25% Private Refined Knowledge ($K$)**, **27.11% Relational Capital ($R$)**, **3.90% Liability/Licensure ($L$)**, and **0.00% Physical Infrastructure ($P$)**, achieving **`6.33×`** over 10 years (`+20.3%` CAGR, `0.0%` ruin, $\rho_T = 0.91$).
3. **The 90/10 Two-Tier Split Theorem ($\theta^* = 9.34\%$):** Sweeping the public surface exposure ratio $\theta \in [0, 0.85]$ reveals a sharp interior optimum. Full secrecy ($\theta = 0\%$, the **Silent Hermit Trap**) collapses to **`0.05×`** (`87.4%` ruin) because unverified claims cannot penetrate synthetic slop, whereas openness $\theta \ge 40\%$ collapses to **`0.02×`** (`93.5%–100%` ruin) via scraper distillation.
4. **Institutional vs. Feed-Based Moats Under Stress:** Under a Hyper-Slop shock, the Regulated/Clinical Triad ($K+F+L+R$) preserves **`3.36×`** (`0.1%` ruin), outperforming the mass-distribution Creator Triad ($K+F+D+R$, **`1.24×`**, `5.6%` ruin).
5. **The 15-Year Physical Lock-In Phase Transition:** Extending the horizon to 60 quarters reverses the ranking: once enterprise wealth crosses Minimum Efficient Scale ($W \ge 5.0 W_0$), recycling 35% of reinvestment into Physical Bottlenecks ($P$) propels the **Two-Stage Sovereign** to **`42.41×`** (P90: `58.98×`), overtaking the pure asset-light Kelly strategy (`40.82×`) and approaching the Mega-Cap Infrastructure Baron (`44.98×`).

We conclude by subjecting the framework to four theoretical stress tests—actuarial liability displacement ("Liability Sponge" compression), reinforcement-learning self-play rediscovery in verifiable domains, AI-agent intermediation of distribution, and unmodeled agency/provenance scarcity—and distilling an actionable **Two-Stage Sovereign Master Playbook**.

**Keywords:** Post-AI Economics, Stochastic Optimal Control, Kelly Criterion, Asymmetric Asset Coupling, Two-Tier Knowledge Architecture, Synthetic Slop, Monte Carlo Simulation.

---

## 1. Introduction: From the GPU Arms Race to the Re-Pricing of Scarcity

Public discourse surrounding artificial intelligence remains heavily anchored to the visible hardware arms race: cluster sizes, parameter counts, token latency, and benchmark leaderboards. Yet from the perspective of microeconomic rent capture, compute benchmarks represent a transient surface competition. As marginal inference costs fall along an exponential trajectory—analogous to the historical commoditization of electrical power and bandwidth—the central economic phenomenon is not a uniform rise in productivity, but a **re-pricing of scarcity**.

For centuries, professional classes and knowledge workers commanded durable wage premia because general analytical cognition was biologically rivalrous: it was locked inside human skulls and could neither be copied at zero marginal cost nor scaled instantaneously. Once foundation models turn average-to-above-average analytical synthesis into a metered utility cheaper than water and electricity, the economic distribution shifts from a **K-shaped divergence** (skilled vs. unskilled labor) toward an **i-shaped bifurcation**: a narrow upper dot of capital- and leverage-bearing sovereign nodes separated by a structural chasm from a commoditized cognitive base whose bargaining power is continuously diluted.

A naive corollary of this thesis claims that "compute is no longer a moat." In reality, the compute stack itself bifurcates: **inference** commoditizes rapidly, while **frontier pre-training, grid-scale energy infrastructure, and hyperscale consumer distribution** consolidate into natural oligopolies. Because individuals and small-to-medium teams cannot out-spend hyperscalers on gigawatt data centers or trillion-parameter training runs, the central strategic question of the post-AI decade is precise:

> *Which non-dilutable means of production remain accessible to small and mid-sized actors, why do isolated single-asset defenses collapse, and what mathematically optimal capital allocation and disclosure policy maximizes long-run geometric wealth compounding?*

To answer these questions rigorously, we translate the qualitative six-asset framework (*「算力平過水電之後：後 AI 時代嘅『終極生產資料』全地圖」*, archived in `docs/original_essay_cantonese.md`) into a formal stochastic optimal-control model and evaluate 13 strategic archetypes across 2,500 Monte Carlo trajectories and four macroeconomic stress regimes.

---

## 2. Taxonomy of the Six Non-Dilutable Means of Production

Decomposing the post-AI economic stack yields six distinct asset classes grouped into three structural layers:

### Layer I: Hard Physical and Institutional Walls
1. **Physical Bottlenecks & Energy ($P$, Asset 1):** Bits replicate at near-zero marginal cost; atoms do not. Electrical generation, grid interconnects, prime physical real estate, specialized wet-lab or manufacturing capacity, and constrained logistics nodes act as physical tollbooths taxing the expansion of digital compute. However, Asset 1 exhibits steep **Minimum Efficient Scale (MES)** and capital lumpiness, placing it largely out of reach for under-capitalized entrants.
2. **Liability, Licensure & Legal Authority ($L$, Asset 2):** Software cannot be imprisoned, disbarred, stripped of a medical license, or held personally liable for fiduciary malpractice. In high-stakes regulated domains (medicine, law, finance, civil engineering), statutory sign-off authority and legally enforceable accountability (*skin in the game*) create an institutional barrier that raw model accuracy alone cannot dissolve.

### Layer II: Cognitive-Empirical Interfaces (The Sovereign Engine)
3. **Real-World Empirical Feedback Loops ($F$, Asset 3):** Large language models are fundamentally statistical interpolation engines trained on historical corpora; they cannot directly touch physical reality. Control over an active empirical ground-truth interface—clinical cohorts, wet-lab verification pipelines, proprietary hardware telemetry, or live market execution feedback—provides the falsification mechanism required to convert cheap AI hypothesis generation into real-world alpha.
4. **Private Refined Knowledge ($K$, Asset 4):** As web crawlers exhaust public corpora and smooth consensus into model weights, genuine upstream scarcity concentrates in high-purity, non-consensus **seed crystals**: structured conjecture graphs, domain-specific failure ledgers, and problem formulations that models either never observed or filtered out as statistical outliers. Crucially, this asset retains scarcity only while protected from full public absorption.

### Layer III: Trust and Filtering Gates
5. **High-Trust Distribution & Attention ($D$, Asset 5):** When the marginal cost of generating text, code, and media drops to zero, markets transition from supply scarcity to **filtering scarcity**. Flooded by synthetic noise (*AI Slop*), consumers and decision-makers pay a premium for time-tested human filters and direct distribution channels.
6. **High-Trust Relational Capital ($R$, Asset 6):** The highest-value economic transactions—off-market deal flow, regulatory dialogue, institutional procurement, and high-trust peer coalitions—depend on repeated games, reciprocal vouching, and aligned incentives. Relational capital cannot be scraped by crawlers or synthesized by automated outreach.

### The Failure of Isolated Single Assets
A central qualitative claim of the framework is that **holding any single asset in isolation is dynamically unstable**:
- **$K$ without $F$ (Echo Chamber):** Most non-consensus outliers are noise rather than breakthroughs. Pouring cheap compute into private conjectures without ruthless empirical falsification amplifies confirmation bias and hallucination risk.
- **$F$ without $K$ (Data Graveyard):** Collecting continuous clinical, sensor, or operational data without high signal-to-noise problem framing turns empirical infrastructure into an unmonetized storage and maintenance burn.
- **$K + F$ without $L, D,$ or $R$ (Distillation Harvest):** High-quality empirical outputs released without institutional sign-off protection or trusted distribution are rapidly distilled and commoditized by larger incumbents.

The hypothesized remedy is **Asymmetric Coupling**: binding a private knowledge seed ($K$) to an empirical falsification loop ($F$) and shielding commercialization behind a trust or legal moat ($L, D, R$), operated under a **Two-Tier Split** (a thin public proof surface paired with a thick private engine).

---

## 3. Mathematical Model and Stochastic Optimal Control Formulation

We formalize these mechanisms in discrete quarterly time $t \in \{0, 1, \dots, T\}$ ($T = 40$ quarters for the 10-year baseline; $T = 60$ quarters for the 15-year phase-transition study). Because real-world cost structures vary across industries, the model is parameterized as a **stylized structural laboratory** normalized to initial capital $W_0 = 1.0$ for individual/small-team nodes and $W_0 = 20.0$ for mega-cap infrastructure incumbents.

### 3.1 Exogenous Macroeconomic Shocks
Two exponential forcing functions characterize the post-AI transition:
$$c(t) = e^{-\gamma_c t}, \qquad \Lambda_c(t) = c(t)^{-\eta}, \qquad S(t) = e^{\gamma_s t}$$
In the baseline regime ($\gamma_c = 0.10/\text{qtr}$, $\eta = 0.26$, $\gamma_s = 0.065/\text{qtr}$), marginal inference cost declines by $\sim 98.2\%$ over 40 quarters, cognitive throughput leverage expands from $1.0\times$ to $2.83\times$ (year 5) and $7.99\times$ (year 10), and synthetic market noise/cloning pressure grows $13.5\times$ over 10 years.

### 3.2 State Vector, Control Policy, and Signal Purity
An active agent manages seven asset stocks $\mathbf{x}_t = (P_t, L_t, F_t, K_t^+, K_t^-, D_t, R_t)$ and enterprise wealth $W_t$. Each quarter, operating reinvestment capacity scales sub-linearly with wealth ($I_t = 0.22 \cdot \max(W_t, 0.08)^{0.72}$) to reflect organizational coordination friction at small-to-mid scale. The agent chooses simplex reinvestment weights $\mathbf{u}_t = (u_P, u_L, u_F, u_K, u_D, u_R) \in \Delta^5$ and a **Two-Tier Public Exposure Ratio** $\theta_t \in [0, 1]$.

To model the Echo Chamber mechanism explicitly, Asset 4 is partitioned into **verified signal ($K_t^+$)** and **unfalsified outlier noise ($K_t^-$)**, defining **Signal Purity**:
$$\rho_t = \frac{K_t^+}{K_t^+ + \lambda_{\text{err}} K_t^- + \epsilon}, \qquad \lambda_{\text{err}} = 1.65$$

### 3.3 Coupled Asset Transition Equations

1. **Empirical Falsification Filter ($F_t$):** Empirical bandwidth acts as a saturating Michaelis–Menten filter $\phi(F_t) = \frac{F_t}{F_t + 0.38}$, decaying at $9\%/\text{qtr}$ without active laboratory/cohort upkeep:
   $$F_{t+1} = \max\big(0.01,\; 0.91 F_t + 1.05\, u_F I_t\big)$$

2. **Private Knowledge Accumulation and Scraper Distillation ($K_t^+, K_t^-$):** Cheap compute expands raw conjecture flow $R_K = u_K I_t \Lambda_c(t)^{0.46}$, of which only $p_{\text{true}}(F_t) = 0.12 + 0.85 \phi(F_t)$ represents valid signal; the remainder accumulates as plausible hallucination noise unless actively purged by $F_t$:
   $$K_{t+1}^+ = \max\big(0.01,\; (1 - \delta_{\text{leak}}(\theta_t, M_t)) K_t^+ + R_K\, p_{\text{true}}(F_t)\, \varepsilon_t^+\big)$$
   $$K_{t+1}^- = \max\big(0.00,\; (1 - 0.58\phi(F_t) - 0.04) K_t^- + R_K\big(1 - p_{\text{true}}(F_t)\big) \varepsilon_t^-\big)$$
   where $\varepsilon_t^+ \sim \text{LogNormal}(0, 0.10^2)$ and $\varepsilon_t^- \sim \text{LogNormal}(0, 0.12^2)$. Leakage is convex in public openness $\theta_t$ (exposing thin summaries leaks little architecture, whereas exposing deep internals enables graph reconstruction) and attenuated by institutional/trust moats $M_t$:
   $$M_t = \frac{1.10 L_t + 1.05 R_t + 0.80 D_t}{0.75 + 1.10 L_t + 1.05 R_t + 0.80 D_t}, \qquad \delta_{\text{leak}}(\theta_t, M_t) = \min\Big(0.90,\; 0.03 + \kappa_{\text{scrape}} \theta_t^{1.45} + 0.17(1 - M_t)\Big)$$

3. **Proof-Seeded Trust and Relational Capital ($D_t, R_t$):** Under synthetic slop flooding $S(t)$, cold marketing efficiency degrades logarithmically ($e_{\text{cold}}(S_t) = 0.25 / (1 + 0.40 \ln(1 + S_t))$). Building durable trust requires **verifiable public proof-of-work** $\Psi_t = 3.2\, \theta_t^{0.50}(1 - \theta_t)^{1.30} (K_t^+)^{0.55} \rho_t^{1.50}$ coupled with active channel/relational investment ($u_D, u_R$). Shipping low-purity noise inflicts reputational erosion $\delta_{\text{rep}}(\rho_t, \theta_t) = 0.22(1 - \rho_t)(0.20 + \theta_t)$:
   $$D_{t+1} = \max\Big(0.01,\; D_t\big(1 - \delta_S(S_t) - \delta_{\text{rep}}\big) + u_D I_t\big(e_{\text{cold}}(S_t) + 1.85\Psi_t\big) + 0.025\Psi_t\Big)$$
   $$R_{t+1} = \max\Big(0.01,\; R_t\big(0.93 - 0.50\delta_{\text{rep}}\big) + u_R I_t\big(0.22 + 1.75\Psi_t\big) + 0.020\Psi_t\big(0.8 + 0.25\min(L_t, 2)\big)\Big)$$

4. **Liability, Licensure, and Tail Malpractice Risk ($L_t$):** Licensure depreciates at $\delta_L$ (`0.055/qtr` baseline; `0.12/qtr` under deregulation) and carries asymmetric tail risk: with probability $0.10(1 - \rho_t)^{1.25}$, an unverified error triggers a malpractice/regulatory blowup $\xi_{\text{shock}} = (0.14 + 0.25\min(L_t, 1.5)) W_t (1 - \rho_t)$ alongside a 30% licensure slash and 28% distribution shock.

5. **Physical Bottlenecks and Minimum Efficient Scale ($P_t$):** Physical capital faces a hard scale threshold $W_{\text{MES}} = 5.0 W_0$. Above $W_{\text{MES}}$, physical assets depreciate at $4\%/\text{qtr}$ and collect full toll efficiency ($e_P = 1.0$); below $W_{\text{MES}}$, sub-scale hardware depreciates at $20\%/\text{qtr}$ with $e_P = 0.15$.

### 3.4 Value Production, Capture, and Wealth Evolution
Quarterly wealth change combines the coupled cognitive-empirical engine (which faces mild coordination saturation $1/(1 + 0.04(K_t^+ + F_t))$ at scale), slop-filtered market reach, moat-protected pricing margins, decaying static sign-off rents, and physical toll revenues:
$$\Delta W_t = E_t \cdot G_t \cdot \Pi_t + 0.042 L_t^{0.60} e^{-0.028 t} + 0.165\, e_P P_t^{0.95} \Lambda_c(t)^{0.54} - C_{\text{burn}}(\mathbf{x}_t) - \xi_{\text{shock}} + \sigma_W \eta_t$$
where:
$$E_t = \frac{0.48\, \Lambda_c(t)^{0.36} (K_t^+)^{0.48} F_t^{0.44}}{1 + 0.04(K_t^+ + F_t)} \rho_t^{1.35}, \quad G_t = \frac{1.10 D_t + 1.25 R_t + 0.15 L_t}{1.10 D_t + 1.25 R_t + 0.15 L_t + 0.35 S_t^{0.36}}$$
$$\Pi_t = 0.14 + 0.86 \frac{1.15 L_t + 0.85 D_t + 1.05 R_t}{0.65 + 1.15 L_t + 0.85 D_t + 1.05 R_t}$$
and $C_{\text{burn}} = 0.038 + 0.033 F_t + 0.030 P_t + 0.019 D_t + 0.017 L_t + 0.012 R_t$. Ruin is defined as hitting a permanent drawdown floor $W_t \le 0.30 W_0$.

As a labor baseline (Strategy 0), an **Unmoated Cognitive Worker** earns a routine cognitive wage compressing toward a physical subsistence floor: $w_t = 0.058 c(t)^{0.55} + 0.022$ against fixed living costs of $0.052/\text{qtr}$.

### 3.5 Model Calibration Provenance (`v0` $\to$ `v3`)
The canonical `v3` engine reflects three documented calibration refinements (detailed in `docs/model_specification.md`):
- **v0 $\to$ v1:** Corrected uncalibrated baseline overhead that caused premature collapse at $t=0$ equilibrium.
- **v1 $\to$ v2:** Vectorized simulation across $N = 2,500$ trajectories, introduced convex scraper leakage ($\theta^{1.45}$) and slop-decayed cold marketing, and identified the interior Two-Tier optimum ($\theta^* \approx 9.2\%$).
- **v2 $\to$ v3:** Removed uncoupled "free" organic trust accrual (making proof credibility multiplicative with active $u_D, u_R$ investment), added realistic scale saturation to asset-light engines, and extended the horizon to 60 quarters to expose the Stage-2 physical lock-in phase transition.

---

## 4. Experimental Design

To ensure an unbiased head-to-head comparison, all small-to-mid strategies (Archetypes 0–11) start with identical capital ($W_0 = 1.0$) and identical total initial asset endowment ($1.50$ units distributed according to each archetype's strategic specialization), benchmarked against a Mega-Cap Infrastructure Baron (Archetype 12, $W_0 = 20.0$, initial $P_0 = 8.0, D_0 = 4.0$).

1. **Kelly Log-Wealth Optimization:** Using Powell derivative-free optimization (`seed = 101`, $N = 1,500$), we solve $\max_{\mathbf{u} \in \Delta^5, \theta \in [0,1]} \mathbb{E}[\ln(W_{40} / W_0)]$ from a balanced endowment (`BALANCED_START`) to discover the unconstrained optimal asset-light portfolio $(\mathbf{u}^*, \theta^*)$.
2. **10-Year & 15-Year Monte Carlo Benchmarks:** All 13 archetypes are evaluated over $T = 40$ and $T = 60$ quarters (`N = 2,500`, `seed = 42`), reporting median wealth multiple, P10–P90 bands, implied CAGR, Log-Sharpe ratio ($\mathbb{E}[\ln(W_T/W_0)] / \text{SD}[\ln(W_T/W_0)]$), ruin probability, and terminal signal purity $\rho_T$.
3. **Two-Tier Openness Sweep:** Holding $\mathbf{u}^*$ fixed, we sweep $\theta \in \{0\%, 3\%, 6\%, 9.3\%, 12\%, 18\%, 25\%, 40\%, 65\%, 85\%\}$.
4. **Macroeconomic Regime Stress Tests:** Top strategies are evaluated across four regimes (`N = 1,500`): `baseline`, `hyper_slop` ($\gamma_s = 0.105, \kappa_{\text{scrape}} = 0.68$), `deregulation` ($\delta_L = 0.12$), and `extreme_compute` ($\gamma_c = 0.16$).

---

## 5. Quantitative Results

### 5.1 10-Year Benchmark: Single-Asset Collapse vs. Asymmetric Coupling

Table 1 reports the exact 10-year (40-quarter) Monte Carlo results generated by `scripts/run_all.py` (`results/benchmark_10yr.csv`), visualized in **Figure 1A** (`figures/fig1_wealth_trajectories_10yr_15yr.png`).

| Strategy Archetype | 10-Yr Median | P10–P90 Range | CAGR | Log-Sharpe | Ruin Prob. | Purity ($\rho_T$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Unmoated Cognitive Worker** (Standard Labor) | **0.71×** | 0.65× – 0.77× | -3.3% | -4.78 | 0.0% | 0.50 |
| **1. Pure Private Vault** ($K$ Only $\to$ Echo Chamber) | **0.02×** | 0.02× – 0.02× | -32.4% | Collapse | 100.0% | **0.03** |
| **2. Pure Empirical Data** ($F$ Only $\to$ Data Graveyard) | **0.02×** | 0.02× – 0.02× | -32.4% | Collapse | 100.0% | 0.82 |
| **3. Pure Attention / Influencer** ($D$ Only $\to$ Slop Decay) | **0.02×** | 0.02× – 0.02× | -32.4% | Collapse | 100.0% | 0.09 |
| **4. Static License Rentier** ($L$ Only, No $K/F$ Engine) | **0.02×** | 0.02× – 0.02× | -32.4% | Collapse | 100.0% | 0.23 |
| **5. Sub-Scale Hardware Buyer** (Small $W_0$ Chasing $P$) | **0.02×** | 0.02× – 0.02× | -32.4% | Collapse | 100.0% | 0.22 |
| **6. Open-Source / Unmoated R&D** ($K+F$, $\theta=85\%$) | **0.02×** | 0.02× – 0.02× | -32.4% | Collapse | 100.0% | 0.20 |
| **7. Silent Hermit Vault** ($K+F$, $\theta=0\%$, Zero Proof) | **0.24×** | 0.02× – 0.58× | -13.2% | -1.50 | 60.2% | 0.82 |
| **8. Creator/Market Sovereign Triad** ($K+F+D+R$) | **3.50×** | 2.04× – 5.10× | +13.3% | 3.09 | 0.0% | 0.87 |
| **9. Regulated/Clinical Sovereign Triad** ($K+F+L+R$) | **6.26×** | 4.38× – 8.01× | +20.1% | **7.15** | 0.0% | **0.91** |
| **10. Kelly-Optimal Fixed Sovereign** ($\mathbf{u}^*, \theta^*$) | **6.33×** | 4.25× – 8.38× | **+20.3%** | 6.26 | 0.0% | **0.91** |
| **11. Two-Stage Sovereign** (Stage 1 $K+F+\text{Moat} \to P$) | **4.53×** | 2.92× – 6.29× | +16.3% | 4.56 | 0.0% | 0.89 |
| **12. Mega-Cap Infrastructure Baron** ($W_0=20$, $P+D$) | **14.61×** | 13.33× – 15.99× | +30.8% | 37.14 | 0.0% | 0.98 |

Three structural dynamics stand out immediately:
- **Asymmetric Ruin Between Labor and Uncoupled Capital:** Unmoated cognitive workers bleed gradually (`0.71×`, `-3.3%` CAGR, `0.0%` ruin) as wages compress toward subsistence, whereas isolated single-asset enterprises (Archetypes 1–6) suffer **100.0% ruin** because fixed empirical, hardware, or compliance burn outstrips uncoupled revenue.
- **Purity Is Necessary but Insufficient (Figure 4):** Comparing Archetype 1 (Echo Chamber, $\rho_T = 0.03$), Archetype 2 (Data Graveyard, $\rho_T = 0.82$), and Archetype 7 (Silent Hermit, $\rho_T = 0.82$) proves that high signal purity alone does not generate compounding. Without an active conjecture seed (Archetype 2) or a public proof channel to unlock $R/D$ (Archetype 7), high-purity nodes still fail.
- **Triadic Coupling Unlocks Compounding:** Only strategies binding all three legs—$K \times F$ paired with $L/D/R$—achieve `0.0%` ruin and double-digit compounding (`+13.3%` to `+20.3%` CAGR).

### 5.2 Kelly-Optimal Portfolio Allocation ($\mathbf{u}^*$)

Powell optimization over the 6-asset simplex converges (`optimizer_success = true`, `results/kelly_optimal_allocation.json`) to an unambiguous asset-light hierarchy (**Figure 3A**):

- **Asset 3 — Real-World Empirical Feedback Loops ($F$): `38.75%`**
- **Asset 4 — Private Refined Knowledge ($K$): `30.25%`**
- **Asset 6 — High-Trust Relational Capital ($R$): `27.11%`**
- **Asset 2 — Liability & Licensure ($L$): `3.90%`** *(maintenance flow on top of the balanced $L_0 = 0.28$ baseline)*
- **Asset 1 — Physical Infrastructure ($P$): `0.00%`**
- **Asset 5 — Mass Distribution ($D$): `0.00%`**
- **Optimal Public Surface Ratio ($\theta^*$): `9.34%` Public / `90.66%` Private Vault**

Notably, **empirical falsification ($38.75\%$) claims a larger budget share than private conjecture generation ($30.25\%$)**. Because cheap inference scales candidate hypothesis generation almost effortlessly, falsification bandwidth becomes the binding rate-limiting constraint of the entire system.

### 5.3 Proof of the 90/10 Two-Tier Split Theorem ($\theta^* = 9.34\%$)

Holding $\mathbf{u}^*$ fixed and sweeping $\theta$ from `0.0%` to `85.0%` (`results/two_tier_theta_sweep.csv`, **Figure 2**) confirms a sharp inverted-U relationship between public disclosure and 10-year wealth compounding:

| Public Exposure ($\theta$) | Strategic Regime | 10-Yr Median | P10–P90 Band | CAGR | Ruin Prob. | Purity ($\rho_T$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0.0%** | Silent Hermit Trap | **0.05×** | 0.02× – 0.34× | -25.6% | **87.4%** | 0.79 |
| **3.0%** | Ultra-Stealth | **4.15×** | 2.53× – 5.84× | +15.3% | 0.1% | 0.90 |
| **6.0%** | Conservative Two-Tier | **5.86×** | 3.89× – 7.83× | +19.3% | 0.0% | 0.91 |
| **9.3%** | **Optimal Two-Tier ($\theta^*$)** | **6.33×** | **4.25× – 8.38×** | **+20.3%** | **0.0%** | **0.91** |
| **12.0%** | Proof-Forward Two-Tier | **6.13×** | 4.03× – 8.15× | +19.9% | 0.0% | 0.91 |
| **18.0%** | Moderately Open | **4.61×** | 2.79× – 6.51× | +16.5% | 0.1% | 0.89 |
| **25.0%** | Leakage Zone | **2.36×** | 1.05× – 3.91× | +9.0% | 1.4% | 0.83 |
| **40.0%** | Semi-Open Academic | **0.02×** | 0.02× – 0.21× | -32.4% | **93.5%** | 0.54 |
| **65.0%** | Mostly Open | **0.02×** | 0.02× – 0.02× | -32.4% | **100.0%** | 0.25 |
| **85.0%** | Full Open-Source | **0.02×** | 0.02× – 0.02× | -32.4% | **100.0%** | 0.19 |

This theorem resolves a major blind spot in pure secrecy strategies: **total opacity ($\theta = 0\%$) is nearly as fatal as total openness ($\theta \ge 40\%$)**. Optimal sovereign nodes expose roughly **6%–12%** of their output as verifiable, timestamped terminal proofs—sufficient to anchor relational and institutional credibility—while keeping **88%–94%** of the upstream conjecture graph, filtering heuristics, and negative-result priors strictly vaulted.

### 5.4 Macroeconomic Regime Stress Tests

Table 3 (`results/regime_stress_test.csv`, **Figure 3B**) evaluates how top strategies withstand structural regime shifts over 10 years:

| Strategy Archetype | Baseline | Hyper-Slop | Deregulation | Extreme Compute |
| :--- | :---: | :---: | :---: | :---: |
| **7. Silent Hermit Vault** ($\theta=0\%$) | 0.25× (57.8% ruin) | 0.02× (97.1% ruin) | 0.02× (99.9% ruin) | 0.58× (21.1% ruin) |
| **8. Creator/Market Triad** ($K+F+D+R$) | 3.56× (0.1% ruin) | **1.24×** (5.6% ruin) | 3.07× (0.2% ruin) | 7.52× (0.0% ruin) |
| **9. Regulated/Clinical Triad** ($K+F+L+R$) | 6.33× (0.0% ruin) | **3.36×** (0.1% ruin) | 3.79× (0.1% ruin) | 11.32× (0.0% ruin) |
| **10. Kelly-Optimal Sovereign** ($\mathbf{u}^*, \theta^*$) | **6.45×** (0.0% ruin) | **3.48×** (0.2% ruin) | **4.62×** (0.1% ruin) | **12.28×** (0.0% ruin) |
| **11. Two-Stage Sovereign** ($\to P$) | 4.62× (0.0% ruin) | 2.22× (0.3% ruin) | 2.78× (0.2% ruin) | 9.42× (0.0% ruin) |
| **12. Mega-Cap Infra Baron** ($P+D$) | 14.64× (0.0% ruin) | 14.60× (0.0% ruin) | 14.67× (0.0% ruin) | 20.46× (0.0% ruin) |

Two insights emerge: (1) Under **Hyper-Slop**, mass-attention distribution ($D$) suffers severe crowding, cutting the Creator Triad by 65% (`3.56×` $\to$ `1.24×`), whereas $R$- and $L$-anchored triads preserve `3.36×–3.48×` with near-zero ruin; (2) under **Extreme Compute Deflation** ($\gamma_c = 0.16$), coupled sovereign engines nearly double their 10-year returns (`11.32×–12.28×`), confirming that cheap compute acts as a tailwind **only** for nodes possessing verified empirical filters and capture moats.

### 5.5 The 15-Year Phase Transition: Stage-2 Physical Bottleneck Crossover

Extending the horizon from 40 to 60 quarters (`results/benchmark_15yr.csv`, **Figure 1B**) uncovers a nonlinear phase transition:

| Strategy Archetype (15-Year Horizon) | 15-Yr Median | P10–P90 Band | 15-Yr CAGR | Log-Sharpe | Ruin Prob. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **7. Silent Hermit Vault** | 0.02× | 0.02× – 0.02× | -23.0% | -14.01 | 99.6% |
| **8. Creator/Market Triad** ($K+F+D+R$) | 22.93× | 12.37× – 31.65× | +23.2% | 5.46 | 0.2% |
| **9. Regulated/Clinical Triad** ($K+F+L+R$) | 36.17× | 27.43× – 43.68× | +27.0% | 17.28 | 0.0% |
| **10. Kelly-Optimal Asset-Light** ($\mathbf{u}^*, \theta^*$) | 40.82× | 31.03× – 48.99× | +28.1% | 14.02 | 0.0% |
| **11. Two-Stage Sovereign** (Stage 1 $\to$ Stage 2 $P$) | **42.41×** | **24.14× – 58.98×** | **+28.4%** | 8.61 | **0.0%** |
| **12. Mega-Cap Infrastructure Baron** ($P+D$) | 44.98× | 40.49× – 49.78× | +28.9% | 47.02 | 0.0% |

Over 10 years, early physical capex drags compounding (`4.53×` vs. `6.33×`). By year 15, however, as asset-light engines hit organizational coordination saturation, **Strategy 11**—which waits until $W \ge 5.0 W_0$ and then recycles 35% of reinvestment into physical bottlenecks ($P$)—overtakes the fixed asset-light optimum (`42.41×` vs. `40.82×`, with P90 upside of `58.98×`), converting transient cognitive alpha into permanent physical tollbooths.

---

## 6. Critical Stress-Tests, Limitations, and Theoretical Extensions

While our simulation validates the core asymmetric-coupling thesis, rigorous economic analysis requires probing four structural boundary conditions that are simplified or exogenous in the v3 model (see also `docs/stress_test_critique_cantonese.md`):

### 6.1 The "Liability Sponge" Risk and Actuarial Insurance Displacement (Asset 2)
The baseline thesis assumes statutory licensure ($L$) remains a high-margin moat because software cannot bear legal liability. Historically, however, when automation reduces error rates by an order of magnitude, institutional regimes transition from **individual professional liability** to **corporate product liability backed by actuarial insurance** (analogous to autonomous fleet underwriting versus licensed human drivers). Even where regulations retain a mandatory human signature, if AI performs 99% of the diagnostic or legal synthesis, standalone signers risk compression into low-margin **"liability sponges"**—absorbing residual tail risk without pricing power. Our simulation already reflects the extreme case of this trap: Static License Rentiers (Archetype 4) experience 100% ruin without a $K \times F$ engine. Future extensions should endogenize $\delta_L$ as a function of the accuracy gap between automated and human workflows.

### 6.2 Autonomous Self-Play Rediscovery in Verifiable Domains (Asset 4)
Our scraper leakage equation $\delta_{\text{leak}}(\theta, M_t)$ assumes that private knowledge leaks primarily via public exposure or reverse-engineering. In **verifiable in-silico domains** (formal mathematics, software optimization, deterministic game trees, certain molecular docking tasks), frontier models equipped with reinforcement learning and self-play do not need to scrape a private vault—they can **independently rediscover** non-consensus seed crystals via brute-force search. Consequently, secrecy alone buys only a finite lead time; durable Asset 4 moats must be anchored to **non-simulable physical or clinical friction** (Asset 3), where ground truth cannot be synthesized inside silicon.

### 6.3 AI Agent Intermediation and Machine-Verifiable Reputation (Assets 5 & 6)
When synthetic noise floods open channels, two second-order shifts occur: (a) extreme **incumbency bias** raises cold-start costs for new entrants, and (b) consumer and enterprise procurement increasingly delegates selection to **personal AI agents**. In an agent-intermediated market, emotional brand resonance matters less than **cryptographically timestamped, machine-verifiable track records** and structured API reputation—reinforcing our model's finding that $R$ (verified institutional coalitions) outperforms open-feed $D$ under Hyper-Slop stress.

### 6.4 Unmodeled Scarcity Dimensions: Accountable Agency and Physical Presence
Two orthogonal economic scarcities merit explicit state variables in future v4 extensions:
1. **Accountable Agency and Taste:** As execution cost approaches zero, deciding *which* non-consensus problem deserves a decade of risk-bearing commitment becomes an independent factor of production distinct from analytical conjecture generation.
2. **Verifiable Human Presence and Provenance:** In cultural, luxury, live-event, and high-touch service markets, buyers pay specifically for non-replicable human time, ritual, and physical co-presence—a psychological scarcity mechanism distinct from Asset 5's information-filtering function.

---

## 7. Strategic Implementation: The Two-Stage Sovereign Master Playbook

Synthesizing the optimal-control trajectory, the 90/10 Two-Tier Theorem, and the 15-year phase transition yields a concrete two-stage operational playbook for individuals and small-to-mid teams:

### Stage I: Asset-Light Asymmetric Forging ($W < 5\times$ Baseline Scale, Years 1–8)
1. **Maintain Zero Physical Infrastructure Capex ($u_P = 0\%$):** Rent commoditized inference like electricity; never deploy sub-scale capital into depreciating hardware clusters.
2. **Over-Index on Empirical Falsification ($u_F \approx 35\text{–}40\%$) Coupled with Private Conjectures ($u_K \approx 30\%$):** Treat proprietary ground-truth interfaces (clinical cohorts, wet-lab validation, hardware telemetry, live execution feedback) as the primary bottleneck preventing AI-accelerated ideation from degenerating into an Echo Chamber.
3. **Anchor Monetization on Relational Capital and Regulated Authority ($u_R + u_L \approx 30\%$):** Route commercial capture through institutional alliances ($R$) and legally accountable sign-off ($L$) rather than competing for open-feed social attention ($D$) against infinite synthetic slop.
4. **Enforce the 90/10 Two-Tier Split ($\theta^* \approx 9\text{–}12\%$):** Publish high-rigor, timestamped terminal proofs and clinical/empirical outcomes to compound external trust, while strictly air-gapping upstream conjecture graphs, filtering heuristics, and negative-result ledgers.

### Stage II: Hard-Asset Lock-In ($W \ge 5\times$ Scale, Years 8–15)
Once enterprise capital clears Minimum Efficient Scale, systematically recycle **30%–35%** of excess cash flows from the cognitive-empirical engine into **Physical Bottlenecks ($P$)**—specialized wet-lab or clinical facilities, constrained supply-chain nodes, or energy-backed physical interfaces. This phase transition converts saturating cognitive alpha into durable physical tollbooths that compound alongside macroeconomic compute demand.

---

## 8. Conclusion and Reproducibility

When general cognitive inference becomes cheaper than water and electricity, economic survival is governed neither by raw compute ownership nor by isolated intellectual hoarding. Our stochastic optimal-control model demonstrates that single-asset strategies collapse deterministically under post-AI macro shocks, whereas **asymmetric triadic coupling** ($K \times F \times \text{Moat}$), governed by the **90/10 Two-Tier Split Theorem** ($\theta^* = 9.34\%$) and a **Stage-2 Physical Lock-In** transition above Minimum Efficient Scale, enables small and mid-sized sovereign nodes to achieve zero-ruin compounding competitive with hyperscale incumbents.

**Reproducibility Statement:** All tables, JSON ledgers, and 300-DPI figures in this manuscript are deterministically reproduced from `scripts/run_all.py` (`seed = 42` for Monte Carlo benchmarks; `seed = 101` for Powell Kelly optimization) and verified by automated structural invariant tests in `tests/test_model.py` (`pytest -q`).

---

## References

1. Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal*, 35(4), 917–926.
2. Brynjolfsson, E., & McAfee, A. (2014). *The Second Machine Age: Work, Progress, and Prosperity in a Time of Brilliant Technologies*. W. W. Norton & Company.
3. Acemoglu, D., & Restrepo, P. (2019). Automation and new tasks: How technology displaces and reinstates labor. *Journal of Economic Perspectives*, 33(2), 3–30.
4. Agrawal, A., Gans, J., & Goldfarb, A. (2018). *Prediction Machines: The Simple Economics of Artificial Intelligence*. Harvard Business Review Press.
5. Powell, M. J. D. (1964). An efficient method for finding the minimum of a function of several variables without calculating derivatives. *The Computer Journal*, 7(2), 155–162.
6. Original Cantonese Source Essay (2026). *算力平過水電之後：後 AI 時代嘅「終極生產資料」全地圖* (`docs/original_essay_cantonese.md`).
