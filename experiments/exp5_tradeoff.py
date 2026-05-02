"""
Experiment 5: Privacy-utility trade-off curve.

Sweeps the target privacy budget ε across a grid and plots test accuracy
vs ε for DP-SGD, MFEP, and MFPG.  A curve further to the right (higher
accuracy for the same ε) indicates a better privacy-utility Pareto front.
"""

import copy
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from mfpg.config import Config
from mfpg.data import make_logistic_data
from mfpg.methods import DPSGD, MFEP, MFPGPrivacy
from mfpg.models import build_model
from experiments.plot_utils import save_fig

EPS_LEVELS = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]


def run(cfg: Config) -> None:
    cfg = copy.copy(cfg)
    cfg.dataset = 'logistic'
    cfg.num_rounds = 15
    cfg.n_samples = 600
    cfg.d = 10

    client_data = make_logistic_data(cfg.n_samples, cfg.d, cfg.num_clients)
    test_ds = make_logistic_data(200, cfg.d, num_clients=1, seed=77)[0]
    test_loader = DataLoader(test_ds, batch_size=64)

    dpsgd_accs, mfep_accs, mfpg_accs = [], [], []

    for eps in EPS_LEVELS:
        print(f"  ε = {eps}")
        cfg_e = copy.copy(cfg)
        cfg_e.eps_global = eps
        factory = lambda: build_model(cfg_e)

        h = DPSGD(cfg_e, client_data, factory, test_loader).run()
        dpsgd_accs.append(h['test_acc'][-1] if h['test_acc'] else 0.0)

        cfg_e.entropic_eps = eps * 0.1
        h = MFEP(cfg_e, client_data, factory, test_loader, eps_reg=eps * 0.1).run()
        mfep_accs.append(h['test_acc'][-1] if h['test_acc'] else 0.0)

        h = MFPGPrivacy(cfg_e, client_data, factory, test_loader).run()
        mfpg_accs.append(h['test_acc'][-1] if h['test_acc'] else 0.0)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(EPS_LEVELS, dpsgd_accs, 'r--o', label='DP-SGD',      linewidth=2)
    ax.plot(EPS_LEVELS, mfep_accs,  'b-.s', label='MFEP',        linewidth=2)
    ax.plot(EPS_LEVELS, mfpg_accs,  'k-D',  label='MFPG (ours)', linewidth=2)
    ax.set_xlabel('Privacy Budget ε')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Exp 5 — Privacy-Utility Trade-off')
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_fig(fig, f'{cfg.results_dir}/exp5_tradeoff.png')
