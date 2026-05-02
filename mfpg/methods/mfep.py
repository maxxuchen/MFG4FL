"""
Baseline: Mean-Field Entropic Privacy (MFEP) with a fixed regularisation ε.

Reference: "Mean-Field Entropic Privacy (MFEP): A Unified Dynamics Framework
for Private Federated Learning" (Paper 2).
"""

from typing import List

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from mfpg.federated import clip_gradients, fedavg, get_params, set_params, uniform_weights
from mfpg.methods.base import FLMethod, History
from mfpg.models import build_model, compute_accuracy, compute_loss
from mfpg.privacy import mfep_delta_bound


class ParticleSinkhornStep:
    """
    One JKO step of the MFEP Fokker-Planck flow (Algorithm 1, Paper 2):

        x'_i = x_i - τ·[∇L(x_i) + (ε/σ²)·x_i + λ·(x_i - x̄)] + √(2ετ)·z_i

    followed by a Sinkhorn barycentric projection to push the particle cloud
    toward the optimal transport plan.
    """

    def __init__(
        self,
        eps: float,
        sigma2: float,
        lambda_var: float,
        tau: float,
        sinkhorn_reg: float,
    ):
        self.eps = eps
        self.sigma2 = sigma2
        self.lambda_var = lambda_var
        self.tau = tau
        self.sinkhorn_reg = sinkhorn_reg

    def step(
        self,
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        updated = []
        for p, g in zip(params, grads):
            x_bar = p.mean()
            drift = g + (self.eps / self.sigma2) * p + self.lambda_var * (p - x_bar)
            noise = torch.randn_like(p) * np.sqrt(2.0 * self.eps * self.tau)
            updated.append(p - self.tau * drift + noise)
        return self._sinkhorn_project(updated)

    # Maximum parameter-tensor size for which Sinkhorn projection is applied.
    # Tensors larger than this (e.g. the 784×128 weight matrix of an MLP) are
    # passed through unchanged to avoid an O(n²) memory allocation.
    _SINKHORN_MAX_N = 512

    def _sinkhorn_project(self, params: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Barycentric projection via two Sinkhorn iterations.
        Applied element-wise within each parameter tensor; skipped when
        the tensor has more than _SINKHORN_MAX_N elements.
        """
        projected = []
        for p in params:
            flat = p.flatten()
            n = len(flat)
            if n < 2 or n > self._SINKHORN_MAX_N:
                projected.append(p)
                continue
            C = (flat.unsqueeze(0) - flat.unsqueeze(1)) ** 2
            K = torch.exp(-C / self.sinkhorn_reg)
            u = torch.ones(n) / n
            for _ in range(2):
                v = (torch.ones(n) / n) / (K.t() @ u + 1e-8)
                u = (torch.ones(n) / n) / (K @ v + 1e-8)
            P = torch.diag(u) @ K @ torch.diag(v)
            projected.append((P @ flat).reshape(p.shape))
        return projected


class MFEP(FLMethod):
    """
    MFEP baseline: all clients use the *same* fixed entropic strength ε_reg.

    Privacy is certified via the log-Sobolev exponential decay bound
    (Corollary 1 of Paper 2).
    """

    def __init__(self, cfg, client_datasets, model_factory, test_loader=None,
                 eps_reg: float = None):
        super().__init__(cfg, client_datasets, model_factory, test_loader)
        self.eps_reg = eps_reg if eps_reg is not None else cfg.entropic_eps
        self.alpha_lsi = 1.0 / cfg.sigma_prior ** 2
        self.ps = ParticleSinkhornStep(
            self.eps_reg,
            cfg.sigma_prior ** 2,
            cfg.lambda_var,
            cfg.jko_tau,
            cfg.sinkhorn_reg,
        )

    def run(self) -> History:
        cfg = self.cfg
        model = self.factory()
        global_params = get_params(model)
        weights = uniform_weights(cfg.num_clients)
        d = sum(p.numel() for p in model.parameters())
        history = self._empty_history()

        for rnd in range(cfg.num_rounds):
            client_updates, round_loss, total_grad_norm = [], 0.0, 0.0

            for ds in self.datasets:
                loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
                local = self.factory()
                set_params(local, global_params)

                for _ in range(cfg.local_epochs):
                    for x, y in loader:
                        x, y = x.to(cfg.device), y.to(cfg.device)
                        local.zero_grad()
                        loss = compute_loss(local, cfg.dataset, x, y)
                        loss.backward()
                        clip_gradients(local, cfg.clip_norm)

                        grads = [
                            p.grad.data.clone() if p.grad is not None
                            else torch.zeros_like(p.data)
                            for p in local.parameters()
                        ]
                        total_grad_norm += sum(g.norm().item() for g in grads)

                        updated = self.ps.step(get_params(local), grads)
                        set_params(local, updated)
                        round_loss += loss.item()

                client_updates.append(get_params(local))

            global_params = fedavg(global_params, client_updates, weights)
            set_params(model, global_params)

            G = total_grad_norm / (cfg.num_clients * cfg.local_epochs + 1e-8)
            delta = mfep_delta_bound(
                self.eps_reg, self.alpha_lsi, cfg.lambda_var,
                G, rnd + 1, cfg.jko_tau, cfg.num_clients, d,
            )
            # Linear ε schedule (budget spread evenly across rounds)
            eps_consumed = cfg.eps_global * (rnd + 1) / cfg.num_rounds

            history['round'].append(rnd)
            history['train_loss'].append(round_loss / cfg.num_clients)
            history['eps_dp'].append(eps_consumed)
            history['delta_dp'].append(delta)
            if self.test_loader:
                history['test_acc'].append(
                    compute_accuracy(model, self.test_loader, cfg.dataset, cfg.device)
                )

        return history
