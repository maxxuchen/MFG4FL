"""Baseline: Federated DP-SGD with Gaussian mechanism."""

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from mfpg.federated import clip_gradients, fedavg, get_params, set_params, uniform_weights
from mfpg.methods.base import FLMethod, History
from mfpg.models import build_model, compute_accuracy, compute_loss
from mfpg.privacy import PrivacyAccountant


class DPSGD(FLMethod):
    """
    Federated DP-SGD (Abadi et al. 2016).

    Each local gradient step clips per-sample gradients and adds calibrated
    Gaussian noise.  Privacy cost is tracked via a simplified Rényi DP
    moments accountant.
    """

    def __init__(self, cfg, client_datasets, model_factory, test_loader=None):
        super().__init__(cfg, client_datasets, model_factory, test_loader)
        # σ calibrated to achieve (ε_global, δ)-DP for the full training run.
        self.sigma = (
            cfg.clip_norm
            * np.sqrt(2.0 * np.log(1.25 / cfg.delta_dp))
            / cfg.eps_global
        )
        n_local = cfg.n_samples // cfg.num_clients
        sample_rate = cfg.batch_size / max(n_local, 1)
        self.accountant = PrivacyAccountant(
            cfg.clip_norm, self.sigma, sample_rate, cfg.delta_dp
        )

    def run(self) -> History:
        cfg = self.cfg
        model = self.factory()
        global_params = get_params(model)
        weights = uniform_weights(cfg.num_clients)
        history = self._empty_history()

        for rnd in range(cfg.num_rounds):
            client_updates, round_loss = [], 0.0

            for ds in self.datasets:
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
                        with torch.no_grad():
                            for p in local.parameters():
                                p.grad.add_(
                                    torch.randn_like(p.grad) * self.sigma
                                )
                        opt.step()
                        self.accountant.step()
                        round_loss += loss.item()

                client_updates.append(get_params(local))

            global_params = fedavg(global_params, client_updates, weights)
            set_params(model, global_params)

            history['round'].append(rnd)
            history['train_loss'].append(round_loss / cfg.num_clients)
            history['eps_dp'].append(self.accountant.get_epsilon())
            history['delta_dp'].append(cfg.delta_dp)
            if self.test_loader:
                history['test_acc'].append(
                    compute_accuracy(model, self.test_loader, cfg.dataset, cfg.device)
                )

        return history
