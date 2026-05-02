"""Dataset builders for all three experimental settings."""

from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# Synthetic datasets
# ---------------------------------------------------------------------------

def make_quadratic_data(
    n: int, d: int, num_clients: int, seed: int = 0
) -> List[TensorDataset]:
    """
    Quadratic regression: L(w) = ½ ‖Aw - b‖²
    Each client has its own (A_k, b_k) generated from a distinct true weight.
    """
    rng = np.random.default_rng(seed)
    n_each = n // num_clients
    client_data = []
    for _ in range(num_clients):
        A = rng.standard_normal((n_each, d)).astype(np.float32)
        w_true = rng.standard_normal(d).astype(np.float32)
        b = A @ w_true + 0.05 * rng.standard_normal(n_each).astype(np.float32)
        client_data.append(
            TensorDataset(torch.from_numpy(A), torch.from_numpy(b))
        )
    return client_data


def make_logistic_data(
    n: int, d: int, num_clients: int, seed: int = 0
) -> List[TensorDataset]:
    """
    Binary logistic regression with a shared (noisy) true weight vector.
    Client data distributions are i.i.d. Gaussian features.
    """
    rng = np.random.default_rng(seed)
    n_each = n // num_clients
    w_true = rng.standard_normal(d).astype(np.float32)
    client_data = []
    for _ in range(num_clients):
        X = rng.standard_normal((n_each, d)).astype(np.float32)
        logits = X @ w_true + 0.5 * rng.standard_normal(n_each).astype(np.float32)
        y = (logits > 0).astype(np.float32)
        client_data.append(
            TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        )
    return client_data


# ---------------------------------------------------------------------------
# MNIST
# ---------------------------------------------------------------------------

def make_mnist_data(
    num_clients: int, n_total: int = 5000, data_dir: str = './data'
) -> List[Subset]:
    """
    Partition a random subset of MNIST across clients (IID split).
    Falls back to synthetic logistic data if MNIST is unavailable.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    try:
        full = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    except Exception:
        print("[warn] MNIST unavailable — falling back to logistic data (d=784)")
        return make_logistic_data(n_total, 784, num_clients)

    indices = torch.randperm(len(full))[:n_total].tolist()
    n_each = n_total // num_clients
    return [
        Subset(full, indices[k * n_each: (k + 1) * n_each])
        for k in range(num_clients)
    ]


def make_mnist_test_loader(
    n: int = 1000, data_dir: str = './data', batch_size: int = 128
) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    try:
        test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
        return DataLoader(Subset(test_ds, list(range(n))), batch_size=batch_size)
    except Exception:
        return None
