# Contributing to `post-ai-assets`

We welcome contributions across economic modeling, empirical proxy calibration, multi-agent market dynamics, and numerical optimization!

## Scientific & Engineering Standards
1. **Cash-Flow Accounting Integrity:** Every state transition or revenue/cost modification must preserve exact quarterly cash-flow accounting (`max_accounting_residual < 1e-10`). Run `pytest -v` to verify `tests/test_accounting.py`.
2. **Separate Assumptions from Discoveries:** New functional forms should be added as competing specifications or configurable switches rather than hard-coding desired conclusions.
3. **Out-of-Sample Discipline:** Never tune policy parameters or hyperparameters on the untouched final evaluation seeds (`301..305`).
4. **Parameter Provenance:** Document every new structural parameter in `configs/parameters.yaml` and `data/parameter_provenance.csv` with explicit provenance status (`measured`, `calibrated_to_moments`, or `exploratory_assumption`).
