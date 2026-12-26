# Post-AI Six-Asset Economy: Stochastic Optimal Control, Monte Carlo Verification & Strategic Manuscript

A reproducible computational economics repository formalizing the **Post-AI Six-Asset Means of Production** framework (*「算力平過水電之後：後 AI 時代嘅『終極生產資料』全地圖」*) as a coupled stochastic dynamical system solved via vectorized Monte Carlo simulation ($N = 2,500$ trajectories over 40–60 quarters) and Kelly log-wealth optimization.

## Repository Structure

```text
post-ai-six-assets/
├── README.md                                   # Repository overview & quickstart
├── LICENSE                                     # MIT License
├── pyproject.toml                              # Package metadata
├── requirements.txt                            # Python dependencies
├── src/post_ai_economy/
│   ├── model.py                                # Canonical vectorized v3 dynamical-systems engine
│   ├── archetypes.py                           # 13 standardized strategic archetypes (0–12)
│   ├── optimization.py                         # Kelly optimizer (Powell), theta sweep, regime stress tests
│   └── plotting.py                             # 4 publication-grade 300-DPI matplotlib figures
├── scripts/
│   ├── run_all.py                              # Master reproducible pipeline (generates results/ & figures/)
│   └── legacy_iterations/                      # Calibration audit trail (v0 -> v2)
├── tests/
│   └── test_model.py                           # Deterministic reproducibility & structural invariant tests
├── results/
│   ├── kelly_optimal_allocation.json           # Exact Kelly-optimal fixed portfolio (u*, theta*)
│   ├── benchmark_10yr.csv                      # 10-year (40-quarter) Monte Carlo benchmark
│   ├── benchmark_15yr.csv                      # 15-year (60-quarter) phase-transition benchmark
│   ├── two_tier_theta_sweep.csv                # Public openness ratio sweep (0% to 85%)
│   ├── regime_stress_test.csv                  # 4-regime macroeconomic stress test
│   └── run_summary.json                        # Consolidated machine-readable ledger
├── figures/
│   ├── fig1_wealth_trajectories_10yr_15yr.png  # 10-yr K-to-i bifurcation & 15-yr Stage-2 crossover
│   ├── fig2_two_tier_theta_theorem.png         # The 90/10 Two-Tier Split inverted-U optimum
│   ├── fig3_kelly_portfolio_and_stress.png     # Kelly weights & 4-regime stress test
│   └── fig4_purity_vs_wealth_phase_space.png   # Signal purity vs. capital compounding phase space
├── docs/
│   ├── original_essay_cantonese.md             # Original Hong Kong Cantonese essay
│   ├── stress_test_critique_cantonese.md       # 4 theoretical stress tests & extensions (Cantonese)
│   ├── model_specification.md                  # Full mathematical equations & calibration history
│   └── executive_playbook.md                   # Actionable Two-Stage Master Playbook
└── manuscript/
    ├── manuscript.md                           # Full publication-grade manuscript (Markdown + LaTeX math)
    └── manuscript.tex                          # LaTeX manuscript source (arXiv / journal-ready)
```

## Quickstart

```bash
pip install -r requirements.txt
python3 scripts/run_all.py
pytest -q
```

## Headline Quantitative Findings (`seed=42`, `N=2,500`)

1. **Single-Asset Collapse vs. Asymmetric Coupling:** All single-asset strategies (Pure Private Vault, Data Graveyard, Pure Influencer, Static License Rentier, Sub-Scale Hardware Buyer, and Unmoated Open-Source R&D) experience **100.0% ruin** (`0.02×` terminal wealth) over 10 years, while unmoated cognitive labor compresses to **`0.71×`** (`-3.3%` CAGR).
2. **Kelly-Optimal Asset-Light Portfolio ($\mathbf{u}^*$):** For a small-to-mid sovereign node ($W_0 = 1.0$), maximizing expected log-wealth converges to **38.8% Real-World Feedback Loops ($F$)**, **30.3% Private Refined Knowledge ($K$)**, **27.1% High-Trust Relational Capital ($R$)**, **3.9% Liability/Licensure ($L$)**, and **0.0% Physical Infrastructure ($P$)**, delivering **`6.33×`** over 10 years (`+20.3%` CAGR, `0.0%` ruin, `0.91` signal purity).
3. **The 90/10 Two-Tier Split Theorem ($\theta^* = 9.3\%$):** Exposing `0%` (Silent Hermit) collapses to **`0.05×`** (`87.4%` ruin) due to zero public proof in an AI-slop flood, while exposing `≥40%` collapses to **`0.02×`** (`93.5%–100%` ruin) via scraper distillation. An interior optimum peaks sharply at **`θ* = 9.3%` public proof / `90.7%` private vault**.
4. **Regime Resilience:** Under a Hyper-Slop shock, the Regulated/Clinical Triad ($K+F+L+R$) retains **`3.36×`** (`0.1%` ruin) versus **`1.24×`** (`5.6%` ruin) for the mass-distribution Creator Triad ($K+F+D+R$).
5. **15-Year Phase Transition (Stage-2 Physical Lock-In):** Extending the horizon to 60 quarters reverses the leaderboard: once capital crosses Minimum Efficient Scale ($W \ge 5.0 W_0$), recycling 35% of reinvestment into Physical Bottlenecks ($P$) propels the **Two-Stage Sovereign** to **`42.41×`** (P90: `58.98×`), overtaking the pure asset-light Kelly strategy (`40.82×`) and approaching the Mega-Cap Infrastructure Baron (`44.98×`).
