"""Experiment 1: Quadratic model — analytical ground truth, all four methods."""

import copy
from typing import Dict

from mfpg.config import Config
from mfpg.data import make_quadratic_data
from mfpg.methods import DPSGD, GAMEPrivacy, MFEP, MFPGPrivacy
from mfpg.models import build_model
from experiments.plot_utils import plot_loss_eps_delta, print_summary, write_summary_csv


def run(cfg: Config) -> Dict[str, dict]:
    cfg = copy.copy(cfg)
    cfg.dataset = 'quadratic'

    client_data = make_quadratic_data(cfg.n_samples, cfg.d, cfg.num_clients)
    factory = lambda: build_model(cfg)

    results = {}
    for name, Cls in [
        ('DP-SGD',  DPSGD),
        ('MFEP',    MFEP),
        ('MAPG-DP', GAMEPrivacy),
        ('MFPG',    MFPGPrivacy),
    ]:
        print(f"  [{name}]")
        results[name] = Cls(cfg, client_data, factory).run()

    plot_loss_eps_delta(
        results,
        title='Exp 1 — Quadratic Model',
        save_path=f'{cfg.results_dir}/exp1_quadratic.png',
    )
    print_summary(results)
    write_summary_csv('exp1_quadratic', results,
                      f'{cfg.results_dir}/full_benchmark.csv')
    return results
