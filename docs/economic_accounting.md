# Economic Accounting Specification (`v4.0.0`)

## 1. The v3 Accounting Ambiguity & Audit Discovery
In v3.0, quarterly reinvestment $I_t = 0.22 W_t^{0.72}$ increased productive asset stocks without being deducted from enterprise wealth $W_t$. When v4.0 enforces strict cash-flow deduction on unmodified v3 parameters (`engine_scale = 0.48`), initial operating cash flow ($Y_1 - O_1 \approx 0.009/\text{qtr}$) is $24\times$ smaller than the target reinvestment ($0.22/\text{qtr}$), causing **100% bankruptcy across every strategy**. This confirms that v3's headline multiples depended on unbilled capital injection.

## 2. v4.0 Explicit Cash-Flow & Valuation Identities
Every active simulation quarter enforces the exact cash-flow identity (verified to `< 1e-10` max residual; observed `0.00e+00`):
$$B_{t+1} = B_t + Y_t - O_t - I_t - H_t + \text{Financing}_t$$
where:
- $B_t$: Liquid cash balance.
- $Y_t$: Gross operating revenue plus stochastic operating noise.
- $O_t$: Operating expenditure (fixed burn + asset upkeep + interest expense).
- $I_t$: Cash-constrained reinvestment funded strictly from earned operating cash flow ($0.78 \max(0, Y_t - O_t)$) plus prudent excess cash ($0.18 \max(0, B_t - B_{\text{floor}})$), capped so cash never voluntarily breaches the working-capital floor $B_{\text{floor}} = \max(0.25 W_0, 2.5 O_t)$.
- $H_t$: Stochastic liability / malpractice shock losses.

Total enterprise value is computed independently of cash flow:
$$V_t = B_t + \sum_{i \in \{P,L,F,K^+,D,R\}} v_i A_{i,t} - D_t^{\text{debt}}$$
Contaminated knowledge ($K_t^-$) is valued at zero ($v_{K^-} = 0$).

## 3. Absorbing Failure vs. Distress Semantics
- **Distress:** $V_t \le 0.30 V_0$ (trajectory may recover).
- **Absorbing Bankruptcy:** $B_t \le 0$ or $V_t \le 0.05 V_0$. Productive assets are liquidated at salvage recovery (`0.02 * V_0`) and the trajectory freezes permanently.
