"""Experiment 3: MNIST classification with an MLP."""

import copy
from typing import Dict

from mfpg.config import Config
from mfpg.data import make_mnist_data, make_mnist_test_loader
from mfpg.methods import DPSGD, MFEP, MFPGPrivacy
from mfpg.models import build_model
from experiments.plot_utils import plot_loss_acc_delta, print_summary, write_summary_csv


def run(cfg: Config) -> Dict[str, dict]:
    cfg = copy.copy(cfg)
    cfg.dataset = 'mnist'
    cfg.lr = 0.005  # lower LR for stable MLP training

    client_data = make_mnist_data(cfg.num_clients, n_total=2000)
    test_loader = make_mnist_test_loader(n=1000, batch_size=128)
    factory = lambda: build_model(cfg)

    # MAPG-DP is omitted on MNIST: the per-sample best-response is expensive
    # and does not add new insight beyond the logistic experiment.
    results = {}
    for name, Cls in [
        ('DP-SGD', DPSGD),
        ('MFEP',   MFEP),
        ('MFPG',   MFPGPrivacy),
    ]:
        print(f"  [{name}]")
        results[name] = Cls(cfg, client_data, factory, test_loader).run()

    plot_loss_acc_delta(
        results,
        title='Exp 3 — MNIST Classification',
        save_path=f'{cfg.results_dir}/exp3_mnist.png',
    )
    print_summary(results)
    write_summary_csv('exp3_mnist', results,
                      f'{cfg.results_dir}/full_benchmark.csv')
    return results
