"""Model definitions and per-task loss / accuracy helpers."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mfpg.config import Config


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------

class LinearModel(nn.Module):
    """Single linear layer for quadratic regression."""

    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Linear(d, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w(x).squeeze(-1)


class LogisticModel(nn.Module):
    """Logistic regression for binary classification."""

    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Linear(d, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.w(x).squeeze(-1))


class MLP(nn.Module):
    """Two-hidden-layer MLP for MNIST."""

    def __init__(self, d_in: int = 784, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d_in, 128), nn.ReLU(),
            nn.Linear(128, 64),   nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_model(cfg: Config) -> nn.Module:
    if cfg.dataset == 'quadratic':
        return LinearModel(cfg.d)
    elif cfg.dataset == 'logistic':
        return LogisticModel(cfg.d)
    elif cfg.dataset == 'mnist':
        return MLP()
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset!r}")


# ---------------------------------------------------------------------------
# Task-specific loss and accuracy
# ---------------------------------------------------------------------------

def compute_loss(
    model: nn.Module, dataset: str, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    out = model(x)
    if dataset == 'quadratic':
        return nn.functional.mse_loss(out, y)
    elif dataset == 'logistic':
        return nn.functional.binary_cross_entropy(out, y)
    elif dataset == 'mnist':
        return nn.functional.cross_entropy(out, y.long())
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")


def compute_accuracy(
    model: nn.Module, loader: DataLoader, dataset: str, device: str
) -> float:
    """Returns accuracy in [0, 1], or NaN for regression tasks."""
    if dataset == 'quadratic':
        return float('nan')

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            out = model(x)
            if dataset == 'logistic':
                pred = (out > 0.5).float()
                correct += (pred == y).sum().item()
            else:  # mnist
                pred = out.argmax(dim=1)
                correct += (pred == y.long()).sum().item()
            total += y.shape[0]
    return correct / total if total > 0 else 0.0
