"""Core federated learning primitives shared by all methods."""

from typing import List

import torch
import torch.nn as nn


def get_params(model: nn.Module) -> List[torch.Tensor]:
    """Return a deep copy of all model parameters as a list."""
    return [p.data.clone() for p in model.parameters()]


def set_params(model: nn.Module, params: List[torch.Tensor]) -> None:
    """Overwrite model parameters in-place from a list."""
    with torch.no_grad():
        for p, val in zip(model.parameters(), params):
            p.copy_(val)


def fedavg(
    global_params: List[torch.Tensor],
    client_updates: List[List[torch.Tensor]],
    weights: List[float],
) -> List[torch.Tensor]:
    """
    Weighted FedAvg aggregation.

    Args:
        global_params: current global parameter list (used only for shape).
        client_updates: list of per-client parameter lists.
        weights: aggregation weights, must sum to 1.

    Returns:
        New aggregated parameter list.
    """
    new_params = [torch.zeros_like(p) for p in global_params]
    for w, params in zip(weights, client_updates):
        for agg, local in zip(new_params, params):
            agg.add_(w * local)
    return new_params


def clip_gradients(model: nn.Module, clip_norm: float) -> None:
    """Clip gradient norm of all parameters in-place."""
    nn.utils.clip_grad_norm_(list(model.parameters()), clip_norm)


def uniform_weights(num_clients: int) -> List[float]:
    return [1.0 / num_clients] * num_clients
