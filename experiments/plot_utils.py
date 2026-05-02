"""Shared plotting and reporting helpers."""

import csv
import os
from typing import Dict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Consistent style across all experiments
STYLES = {
    'DP-SGD':  dict(color='#e41a1c', linestyle='--', marker='o', label='DP-SGD'),
    'MFEP':    dict(color='#377eb8', linestyle='-.', marker='s', label='MFEP'),
    'MAPG-DP': dict(color='#4daf4a', linestyle=':',  marker='^', label='MAPG-DP'),
    'MFPG':    dict(color='#000000', linestyle='-',  marker='D', label='MFPG (ours)'),
}


def _style(name: str) -> dict:
    return STYLES.get(name, dict(label=name))


def save_fig(fig: plt.Figure, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_loss_eps_delta(
    results: Dict[str, dict],
    title: str,
    save_path: str,
) -> None:
    """Three-panel plot: train loss | cumulative ε | δ decay."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title, fontsize=13)

    for name, hist in results.items():
        s = _style(name)
        rounds = hist['round']

        axes[0].plot(rounds, hist['train_loss'], linewidth=2, **s)
        axes[1].plot(rounds, hist['eps_dp'], linewidth=2, **s)

        deltas = np.clip(np.array(hist['delta_dp']), 1e-12, 1.0)
        axes[2].semilogy(rounds, deltas, linewidth=2, **s)

    for ax, ylabel, title_ in zip(
        axes,
        ['Train Loss', 'Privacy Budget ε', 'Privacy δ (log)'],
        ['Training Loss', 'Cumulative Privacy Cost', 'Privacy Delta Decay'],
    ):
        ax.set_xlabel('Round')
        ax.set_ylabel(ylabel)
        ax.set_title(title_)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    save_fig(fig, save_path)


def plot_loss_acc_delta(
    results: Dict[str, dict],
    title: str,
    save_path: str,
) -> None:
    """Three-panel plot: train loss | test accuracy | δ decay."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title, fontsize=13)

    for name, hist in results.items():
        s = _style(name)
        rounds = hist['round']

        axes[0].plot(rounds, hist['train_loss'], linewidth=2, **s)
        if hist.get('test_acc'):
            axes[1].plot(rounds, hist['test_acc'], linewidth=2, **s)

        deltas = np.clip(np.array(hist['delta_dp']), 1e-12, 1.0)
        axes[2].semilogy(rounds, deltas, linewidth=2, **s)

    axes[0].set_xlabel('Round'); axes[0].set_ylabel('Train Loss')
    axes[0].set_title('Training Loss'); axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Round'); axes[1].set_ylabel('Test Accuracy')
    axes[1].set_title('Test Accuracy'); axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel('Round'); axes[2].set_ylabel('Privacy δ (log)')
    axes[2].set_title('Privacy Delta Decay'); axes[2].legend(fontsize=9); axes[2].grid(True, alpha=0.3)

    save_fig(fig, save_path)


def print_summary(results: Dict[str, dict]) -> None:
    print("\n" + "=" * 72)
    print(f"{'Method':<12} {'Final Loss':>12} {'Final Acc':>12} {'Final ε':>12} {'Final δ':>14}")
    print("-" * 72)
    for name, hist in results.items():
        loss  = hist['train_loss'][-1] if hist['train_loss'] else float('nan')
        acc   = hist['test_acc'][-1]   if hist.get('test_acc') else float('nan')
        eps   = hist['eps_dp'][-1]     if hist['eps_dp'] else float('nan')
        delta = hist['delta_dp'][-1]   if hist['delta_dp'] else float('nan')
        print(f"{name:<12} {loss:>12.4f} {acc:>12.4f} {eps:>12.4f} {delta:>14.2e}")
    print("=" * 72 + "\n")


def write_summary_csv(
    experiment: str,
    results: Dict[str, dict],
    csv_path: str,
) -> None:
    """Append final metrics for each method to a single source-of-truth CSV.

    Columns: experiment, method, final_loss, final_acc, final_eps, final_delta.
    Existing rows for the same (experiment, method) pair are overwritten.
    """
    rows: Dict[tuple, dict] = {}
    if os.path.exists(csv_path):
        with open(csv_path, 'r') as f:
            for r in csv.DictReader(f):
                rows[(r['experiment'], r['method'])] = r

    for name, hist in results.items():
        loss  = hist['train_loss'][-1] if hist['train_loss'] else float('nan')
        acc   = hist['test_acc'][-1]   if hist.get('test_acc') else float('nan')
        eps   = hist['eps_dp'][-1]     if hist['eps_dp'] else float('nan')
        delta = hist['delta_dp'][-1]   if hist['delta_dp'] else float('nan')
        rows[(experiment, name)] = dict(
            experiment=experiment, method=name,
            final_loss=f'{loss:.6f}',
            final_acc=f'{acc:.6f}',
            final_eps=f'{eps:.6f}',
            final_delta=f'{delta:.6e}',
        )

    os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=[
            'experiment', 'method',
            'final_loss', 'final_acc', 'final_eps', 'final_delta',
        ])
        w.writeheader()
        for key in sorted(rows.keys()):
            w.writerow(rows[key])
    print(f"  CSV: {csv_path}")
