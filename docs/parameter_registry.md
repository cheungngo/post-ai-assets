# Parameter Provenance Registry (`v4.0.0`)

Every structural parameter in `post-ai-assets` v4.0 is explicitly classified by provenance and empirical validation status. The full machine-readable registry lives in [`configs/parameters.yaml`](../configs/parameters.yaml).

| Parameter | Baseline | Provenance Class | Exploration Range | LHS Spearman $\rho$ | Validation Status |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `F_half` | `0.38` | Exploratory assumption | `[0.12, 0.90]` | `-0.6563` | High-sensitivity, unvalidated |
| `noise_penalty` | `1.65` | Exploratory assumption | `[0.60, 2.80]` | `-0.5001` | High-sensitivity, unvalidated |
| `gamma_c` | `0.10` | Literature-calibrated | `[0.03, 0.20]` | `+0.2276` | Partially grounded |
| `eta_compute` | `0.26` | Exploratory assumption | `[0.08, 0.50]` | `+0.2166` | Unvalidated |
| `reinvest_rate` | `0.22` | Cash-flow calibrated | `[0.08, 0.40]` | `+0.1779` | Cash-flow consistent |
| `l_erosion` | `0.055` | Exploratory assumption | `[0.01, 0.15]` | `-0.1420` | Unvalidated |
| `leak_open_coeff` | `0.48` | Exploratory assumption | `[0.05, 0.90]` | `-0.1199` | Unvalidated |
| `mes_threshold` | `5.0` | Exploratory assumption | `[2.0, 12.0]` | `-0.0837` | Sensitivity-tested |
| `reinvest_exp` | `0.72` | Exploratory assumption | `[0.45, 0.95]` | `+0.0509` | Unvalidated |
| `gamma_s` | `0.065` | Exploratory assumption | `[0.01, 0.15]` | `-0.0035` | Unvalidated |
| `engine_scale` | `1.88` | Cash-flow calibrated | `[1.40, 2.40]` | — | Cash-flow consistent |
| `working_capital_floor` | `0.25` | Corporate finance rule | `[0.10, 0.50]` | — | Accounting invariant |

## Empirical Proxy Mapping (Future v5/v6 Calibration)
- **Physical ($P$):** Capex, energy/compute utilization, facility capacity.
- **Institutional/Liability ($L$):** Regulatory approvals, compliance spend, malpractice/E&O insurance.
- **Empirical Feedback ($F$):** Proprietary field trials, customer telemetry, closed-loop error logs.
- **Private Knowledge ($K^+/K^-$):** Validated R&D pipelines, proprietary weights/playbooks, defect rates.
- **Distribution ($D$):** Owned direct traffic vs. rented algorithmic CAC and channel churn.
- **Relational Capital ($R$):** Net dollar retention, contract duration, referral conversion, founder bandwidth.
