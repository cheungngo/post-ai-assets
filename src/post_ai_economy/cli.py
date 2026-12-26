"""Command-line interface (`postai`) for Post-AI Economy v5.0."""

from __future__ import annotations

import argparse
import json

from .archetypes import BALANCED_START
from .calibration import evaluate_empirical_calibration
from .competition import run_competitive_ecology_experiments
from .experiments import run_mc_convergence, run_mechanism_ablations, run_sobol_sensitivity
from .model import simulate_v5
from .optimization import benchmark_six_optimizers, optimize_kelly_multistart, optimize_two_stage_policy
from .policies import FixedPolicy
from .types import Allocation, get_model_family_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="postai", description="Post-AI Six-Asset Economy v5.0 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_opt = sub.add_parser("optimize", help="Run 3-stage out-of-sample multi-start Kelly optimization")
    p_opt.add_argument("--years", type=int, default=10)
    p_opt.add_argument("--family", type=str, default="model_a_canonical")
    p_opt.add_argument("--n-mc", type=int, default=1000)

    p_sim = sub.add_parser("simulate", help="Simulate a fixed allocation")
    p_sim.add_argument("--years", type=int, default=10)
    p_sim.add_argument("--regime", type=str, default="baseline")
    p_sim.add_argument("--family", type=str, default="model_d_decomposed")
    p_sim.add_argument("--n-mc", type=int, default=2500)

    p_ab = sub.add_parser("ablation", help="Run 10-mechanism ablation study")
    p_ab.add_argument("--n-mc", type=int, default=2000)

    p_sob = sub.add_parser("sobol", help="Run Saltelli/Jansen Sobol global sensitivity indices")
    p_sob.add_argument("--n-base", type=int, default=64)

    p_comp = sub.add_parser("competition", help="Run 24-firm multi-agent competitive economy experiments")
    p_comp.add_argument("--years", type=int, default=15)

    p_cal = sub.add_parser("calibrate", help="Run empirical stylized-facts calibration & validation")

    p_alg = sub.add_parser("optimizers", help="Benchmark 6 optimization algorithms out-of-sample")

    p_conv = sub.add_parser("convergence", help="Run Monte Carlo convergence up to N=50,000")
    p_conv.add_argument("--years", type=int, default=10)

    args = parser.parse_args()

    if args.cmd == "optimize":
        cfg = get_model_family_config(args.family)
        alloc, diag = optimize_kelly_multistart(N_mc_train=args.n_mc, T_hor=args.years * 4, config=cfg)
        print(json.dumps({"allocation": alloc.to_dict(), "diagnostics": diag.__dict__}, indent=2))
    elif args.cmd == "simulate":
        cfg = get_model_family_config(args.family)
        alloc = Allocation(0.0, 0.04, 0.43, 0.27, 0.02, 0.24, 0.10)
        res = simulate_v5(FixedPolicy(alloc), BALANCED_START, W0=1.0, N_mc=args.n_mc, regime=args.regime, T_hor=args.years * 4, config=cfg, compute_bootstrap=True)
        print(json.dumps({"metrics": res.formatted_metrics, "subassets": res.subasset_summary}, indent=2))
    elif args.cmd == "ablation":
        alloc = Allocation(0.0, 0.0, 0.45, 0.27, 0.0, 0.28, 0.10)
        print(run_mechanism_ablations(FixedPolicy(alloc), N_mc=args.n_mc).to_string(index=False))
    elif args.cmd == "sobol":
        alloc = Allocation(0.0, 0.0, 0.45, 0.27, 0.0, 0.28, 0.10)
        print(run_sobol_sensitivity(FixedPolicy(alloc), n_base=args.n_base).to_string(index=False))
    elif args.cmd == "competition":
        alloc = Allocation(0.0, 0.0, 0.45, 0.27, 0.0, 0.28, 0.10)
        ts, _ = optimize_two_stage_policy(alloc, N_mc=600, T_hor=args.years * 4)
        df, macros, _ = run_competitive_ecology_experiments(alloc, ts, T_hor=args.years * 4)
        print(df.to_string(index=False))
        print(json.dumps(macros, indent=2))
    elif args.cmd == "calibrate":
        df, diag = evaluate_empirical_calibration()
        print(df.to_string(index=False))
        print(json.dumps(diag, indent=2))
    elif args.cmd == "optimizers":
        print(benchmark_six_optimizers().to_string(index=False))
    elif args.cmd == "convergence":
        alloc = Allocation(0.0, 0.0, 0.45, 0.27, 0.0, 0.28, 0.10)
        print(run_mc_convergence(FixedPolicy(alloc), T_hor=args.years * 4).to_string(index=False))


if __name__ == "__main__":
    main()
