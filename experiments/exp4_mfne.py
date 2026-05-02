"""
Experiment 4: Mean-Field Nash Equilibrium analysis.

Shows how the equilibrium ε̄* and its associated δ* vary with the
privacy-preference parameter β, and visualises the heterogeneous
equilibrium distribution for a realistic client population.
"""

import copy
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from mfpg.config import Config
from mfpg.methods.mfpg import find_mfne
from mfpg.privacy import mfep_delta_bound
from experiments.plot_utils import save_fig


def run(cfg: Config) -> None:
    cfg = copy.copy(cfg)
    d = 100
    alpha_lsi = 1.0 / cfg.sigma_prior ** 2

    # --- Sweep β and compute equilibrium ε* and δ* ---
    beta_values = np.linspace(0.1, 5.0, 50)
    eps_stars, delta_stars = [], []

    for beta in beta_values:
        betas = [float(beta)] * cfg.num_clients
        eps_bar, _ = find_mfne(cfg, betas, G=0.5, d=d, rnd=10)
        eps_stars.append(eps_bar)
        delta = mfep_delta_bound(
            eps_bar, alpha_lsi, cfg.lambda_var, 0.5, 10,
            cfg.jko_tau, cfg.num_clients, d,
        )
        delta_stars.append(delta)

    # --- Heterogeneous client population ---
    betas_hetero = [cfg.beta * (0.5 + k / max(cfg.num_clients - 1, 1))
                    for k in range(cfg.num_clients)]
    eps_bar_hetero, eps_k_hetero = find_mfne(cfg, betas_hetero, G=0.5, d=d, rnd=10)

    # --- Plot ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Exp 4 — Mean-Field Nash Equilibrium Analysis', fontsize=13)

    axes[0].plot(beta_values, eps_stars, 'k-', linewidth=2)
    axes[0].set_xlabel('Privacy preference β')
    axes[0].set_ylabel('Equilibrium ε̄*')
    axes[0].set_title('MFNE: ε̄* vs β')
    axes[0].grid(True, alpha=0.3)

    deltas_arr = np.clip(np.array(delta_stars), 1e-12, 1.0)
    axes[1].semilogy(beta_values, deltas_arr, 'b-', linewidth=2)
    axes[1].set_xlabel('Privacy preference β')
    axes[1].set_ylabel('δ* at equilibrium')
    axes[1].set_title('Privacy Guarantee at MFNE')
    axes[1].grid(True, alpha=0.3)

    axes[2].hist(eps_k_hetero, bins=len(cfg.eps_grid), color='steelblue', edgecolor='black')
    axes[2].axvline(eps_bar_hetero, color='r', linestyle='--',
                    label=f'ε̄* = {eps_bar_hetero:.2f}')
    axes[2].set_xlabel('ε_k*')
    axes[2].set_ylabel('Client count')
    axes[2].set_title('Heterogeneous Equilibrium Distribution')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    save_fig(fig, f'{cfg.results_dir}/exp4_mfne.png')
