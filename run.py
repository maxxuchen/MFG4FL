#!/usr/bin/env python3
"""
Entry point for all MFPG experiments.

Usage
-----
  # run every experiment
  python run.py

  # run a specific experiment
  python run.py --exp 2

  # customise FL parameters
  python run.py --exp 1 --num_clients 10 --num_rounds 15 --device cpu

Available experiments
---------------------
  1  Quadratic model  (all four methods, analytical ground truth)
  2  Logistic regression on synthetic data
  3  MNIST classification
  4  MFNE equilibrium analysis
  5  Privacy-utility trade-off curve
"""

import argparse
import os
import sys
import time

import torch

# Ensure project root is on sys.path when run directly
sys.path.insert(0, os.path.dirname(__file__))

from mfpg.config import Config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='MFPG experiments')
    p.add_argument('--exp', default='all',
                   choices=['1', '2', '3', '4', '5', 'all'],
                   help='Which experiment to run (default: all)')
    p.add_argument('--num_clients', type=int,   default=10)
    p.add_argument('--num_rounds',  type=int,   default=20)
    p.add_argument('--local_epochs',type=int,   default=2)
    p.add_argument('--lr',          type=float, default=0.01)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--n_samples',   type=int,   default=1000)
    p.add_argument('--d',           type=int,   default=10)
    p.add_argument('--eps_global',  type=float, default=1.0)
    p.add_argument('--device',      type=str,   default='cpu')
    p.add_argument('--results_dir', type=str,   default='results')
    p.add_argument('--seed',        type=int,   default=42)
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    cfg.num_clients  = args.num_clients
    cfg.num_rounds   = args.num_rounds
    cfg.local_epochs = args.local_epochs
    cfg.lr           = args.lr
    cfg.batch_size   = args.batch_size
    cfg.n_samples    = args.n_samples
    cfg.d            = args.d
    cfg.eps_global   = args.eps_global
    cfg.device       = args.device
    cfg.results_dir  = args.results_dir
    cfg.seed         = args.seed
    return cfg


def main() -> None:
    args = parse_args()
    cfg = build_config(args)

    torch.manual_seed(cfg.seed)

    os.makedirs(cfg.results_dir, exist_ok=True)
    t0 = time.time()

    # Late imports keep startup fast when only one experiment is selected.
    from experiments import (
        exp1_quadratic,
        exp2_logistic,
        exp3_mnist,
        exp4_mfne,
        exp5_tradeoff,
    )

    exp_map = {
        '1': ('Exp 1: Quadratic model',           exp1_quadratic.run),
        '2': ('Exp 2: Logistic regression',        exp2_logistic.run),
        '3': ('Exp 3: MNIST classification',       exp3_mnist.run),
        '4': ('Exp 4: MFNE equilibrium analysis',  exp4_mfne.run),
        '5': ('Exp 5: Privacy-utility tradeoff',   exp5_tradeoff.run),
    }

    keys = list(exp_map.keys()) if args.exp == 'all' else [args.exp]

    for key in keys:
        label, fn = exp_map[key]
        print(f"\n{'='*60}")
        print(f"  {label}")
        print(f"{'='*60}")
        fn(cfg)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s.  Results saved to: {cfg.results_dir}/")


if __name__ == '__main__':
    main()
