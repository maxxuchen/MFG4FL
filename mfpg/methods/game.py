"""
Baseline: Multi-Agent Privacy Game with parameter perturbation (MAPG-DP).

Each client k solves:
    min_{w_k, δ_k}  L_k(w) − β_k ‖δ_k‖²
    s.t.            w = Σ_j p_j (w_j + δ_j)

The static Nash equilibrium best-response for δ_k is approximated via
KKT: δ_k ∝ (loss gradient direction) / (2 β_k). The display name reported
in the CSV and figure legends is ``MAPG-DP``; the Python class is
GAMEPrivacy for backward compatibility.
"""

from typing import List

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from mfpg.federated import clip_gradients, fedavg, get_params, set_params, uniform_weights
from mfpg.methods.base import FLMethod, History
from mfpg.models import compute_accuracy, compute_loss
from mfpg.privacy import PrivacyAccountant


class GAMEPrivacy(FLMethod):
    """
    Static MAPG with heterogeneous privacy preferences.

    Clients have different β_k (privacy-accuracy trade-offs), yielding
    personalised equilibrium perturbation magnitudes.
    """

    def __init__(self, cfg, client_datasets, model_factory, test_loader=None):
        super().__init__(cfg, client_datasets, model_factory, test_loader)
        # Heterogeneous β_k: linearly spaced from 0.5·β to 1.5·β
        self.betas: List[float] = [
            cfg.beta * (0.5 + k / max(cfg.num_clients - 1, 1))
            for k in range(cfg.num_clients)
        ]
        n_local = cfg.n_samples // cfg.num_clients
        sample_rate = cfg.batch_size / max(n_local, 1)
        self.accountant = PrivacyAccountant(
            cfg.clip_norm, cfg.clip_norm, sample_rate, cfg.delta_dp
        )

    def run(self) -> History:
        cfg = self.cfg
        model = self.factory()
        global_params = get_params(model)
        weights = uniform_weights(cfg.num_clients)
        history = self._empty_history()
        history['perturbation_norm'] = []

        for rnd in range(cfg.num_rounds):
            client_updates, round_loss, total_pert_norm = [], 0.0, 0.0

            for ds, beta_k in zip(self.datasets, self.betas):
                loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
                local = self.factory()
                set_params(local, global_params)
                opt = optim.SGD(local.parameters(), lr=cfg.lr)

                for _ in range(cfg.local_epochs):
                    for x, y in loader:
                        x, y = x.to(cfg.device), y.to(cfg.device)
                        opt.zero_grad()
                        loss = compute_loss(local, cfg.dataset, x, y)
                        loss.backward()
                        clip_gradients(local, cfg.clip_norm)
                        opt.step()
                        self.accountant.step()
                        round_loss += loss.item()

                local_params = get_params(local)

                # Best-response δ_k*: KKT gives δ_k ∝ (w_k - w_global) / (2 β_k)
                # (the loss gradient flows through the aggregation constraint)
                deltas = []
                for lp, gp in zip(local_params, global_params):
                    grad_dir = (lp - gp).detach()
                    delta = (grad_dir / (2.0 * beta_k + 1e-8)).clamp(
                        -cfg.clip_norm, cfg.clip_norm
                    )
                    deltas.append(delta)
                    total_pert_norm += delta.norm().item()

                client_updates.append([lp + d for lp, d in zip(local_params, deltas)])

            global_params = fedavg(global_params, client_updates, weights)
            set_params(model, global_params)

            avg_pert = total_pert_norm / cfg.num_clients
            eps_consumed = avg_pert * np.sqrt(2.0 * np.log(1.25 / cfg.delta_dp))

            history['round'].append(rnd)
            history['train_loss'].append(round_loss / cfg.num_clients)
            history['eps_dp'].append(eps_consumed)
            history['delta_dp'].append(cfg.delta_dp)
            history['perturbation_norm'].append(avg_pert)
            if self.test_loader:
                history['test_acc'].append(
                    compute_accuracy(model, self.test_loader, cfg.dataset, cfg.device)
                )

        return history
