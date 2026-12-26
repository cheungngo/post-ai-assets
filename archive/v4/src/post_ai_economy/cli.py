"""Command-line interface (`postai`) for Post-AI Economy v4.0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .archetypes import BALANCED_START
from .experiments import run_mechanism_ablations, run_mc_convergence
from .model import simulate_v4
from .optimization import optimize_kelly_multistart, run_fine_openness_sweep
from .policies import FixedPolicy
from .types import Allocation, get_model_family_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="postai", description="Post-AI Six-Asset Economy v4.0 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_opt = sub.add_parser("optimize", help="Run multi-start Kelly optimization")
    p_opt.add_argument("--years", type=int, default=10)
    p_opt.add_argument("--family", type=str, default="model_a_canonical")
    p_opt.add_argument("--n-mc", type=int, default=1200)

    p_sim = sub.add_parser("simulate", help="Simulate a fixed allocation")
    p_sim.add_argument("--years", type=int, default=10)
    p_sim.add_argument("--regime", type=str, default="baseline")
    p_sim.add_argument("--family", type=str, default="model_a_canonical")
    p_sim.add_argument("--n-mc", type=int, default=2500)

    p_ab = sub.add_parser("ablation", help="Run 10-mechanism ablation study")
    p_ab.add_argument("--n-mc", type=int, default=1500)

    p_conv = sub.add_parser("convergence", help="Run Monte Carlo convergence study")
    p_conv.add_argument("--years", type=int, default=10)

    args = parser.parse_args()

    if args.cmd == "optimize":
        cfg = get_model_family_config(args.family)
        alloc, diag = optimize_kelly_multistart(N_mc=args.n_mc, T_hor=args.years * 4, config=cfg)
        print(json.dumps({"allocation": alloc.to_dict(), "diagnostics": diag.__dict__}, indent=2))
    elif args.cmd == "simulate":
        cfg = get_model_family_config(args.family)
        alloc = Allocation(0.0, 0.04, 0.39, 0.30, 0.0, 0.27, 0.095)
        res = simulate_v4(FixedPolicy(alloc), BALANCED_START, W0=1.0, N_mc=args.n_mc, regime=args.regime, T_hor=args.years * 4, config=cfg, compute_bootstrap=True)
        print(json.dumps(res.formatted_metrics, indent=2))
    elif args.cmd == "ablation":
        alloc = Allocation(0.0, 0.04, 0.39, 0.30, 0.0, 0.27, 0.095)
        df = run_mechanism_ablations(FixedPolicy(alloc), N_mc=args.n_mc)
        print(df.to_string(index=False))
    elif args.cmd == "convergence":
        alloc = Allocation(0.0, 0.04, 0.39, 0.30, 0.0, 0.27, 0.095)
        df = run_mc_convergence(FixedPolicy(alloc), T_hor=args.years * 4)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
