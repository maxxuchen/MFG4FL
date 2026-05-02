"""Experiment 2: Binary logistic regression on synthetic data."""

import copy
from typing import Dict

from torch.utils.data import DataLoader

from mfpg.config import Config
from mfpg.data import make_logistic_data
from mfpg.methods import DPSGD, GAMEPrivacy, MFEP, MFPGPrivacy
from mfpg.models import build_model
from experiments.plot_utils import plot_loss_acc_delta, print_summary, write_summary_csv


def run(cfg: Config) -> Dict[str, dict]:
    cfg = copy.copy(cfg)
    cfg.dataset = 'logistic'

    client_data = make_logistic_data(cfg.n_samples, cfg.d, cfg.num_clients)
    test_ds = make_logistic_data(200, cfg.d, num_clients=1, seed=99)[0]
    test_loader = DataLoader(test_ds, batch_size=64)
    factory = lambda: build_model(cfg)

    results = {}
    for name, Cls in [
        ('DP-SGD',  DPSGD),
        ('MFEP',    MFEP),
        ('MAPG-DP', GAMEPrivacy),
        ('MFPG',    MFPGPrivacy),
    ]:
        print(f"  [{name}]")
        results[name] = Cls(cfg, client_data, factory, test_loader).run()

    plot_loss_acc_delta(
        results,
        title='Exp 2 — Logistic Regression (Synthetic)',
        save_path=f'{cfg.results_dir}/exp2_logistic.png',
    )
    print_summary(results)
    write_summary_csv('exp2_logistic', results,
                      f'{cfg.results_dir}/full_benchmark.csv')
    return results
