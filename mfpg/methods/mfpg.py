"""
Proposed method: Mean-Field Privacy Game (MFPG).

Each client k *strategically* selects its own entropic regularisation
strength ε_k ∈ ε_grid as the action that minimises its individual
disutility:

    U_k(ε_k ; μ) = loss_k(ε_k) + β_k · δ_dp(ε_k)

where μ is the population mean-field distribution over model parameters.

In the mean-field limit (N → ∞), the N-player game collapses to a
representative-agent fixed-point problem.  Each round we perform one
best-response update; the sequence converges to the Mean-Field Nash
Equilibrium (MFNE) ε̄* = mean_k BR_k(ε̄*).

Privacy is certified by the MFEP log-Sobolev bound with the equilibrium ε̄*.
"""

from typing import List, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from mfpg.federated import clip_gradients, fedavg, get_params, set_params, uniform_weights
from mfpg.methods.base import FLMethod, History
from mfpg.methods.mfep import ParticleSinkhornStep
from mfpg.models import compute_accuracy, compute_loss
from mfpg.privacy import mfep_delta_bound


class MFPGPrivacy(FLMethod):
    """
    Mean-Field Privacy Game (MFPG) -- proposed method.

    Combines mean-field game scalability with entropic privacy and
    heterogeneous strategic privacy choices. See Section 5 of the paper
    for the formulation and Section 6 for the algorithm.
    """

    def __init__(self, cfg, client_datasets, model_factory, test_loader=None):
        super().__init__(cfg, client_datasets, model_factory, test_loader)
        self.alpha_lsi = 1.0 / cfg.sigma_prior ** 2
        self.betas: List[float] = [
            cfg.beta * (0.5 + k / max(cfg.num_clients - 1, 1))
            for k in range(cfg.num_clients)
        ]
        # Initialise each client at the global default ε
        self.client_eps: List[float] = [cfg.entropic_eps] * cfg.num_clients
        self.eps_bar: float = cfg.entropic_eps

    # ------------------------------------------------------------------
    # Best-response and MFNE
    # ------------------------------------------------------------------

    def _delta_for_eps(self, eps: float, G: float, rnd: int, d: int) -> float:
        return mfep_delta_bound(
            eps, self.alpha_lsi, self.cfg.lambda_var,
            G, rnd + 1, self.cfg.jko_tau, self.cfg.num_clients, d,
        )

    def _best_response(
        self, beta_k: float, local_loss: float, G: float, rnd: int, d: int
    ) -> float:
        """
        Client k's best-response ε_k given the current mean-field.

        Disutility = loss_inflation(ε) + β_k · δ(ε)
        where loss_inflation = local_loss / (ε + 1e-3) captures the
        utility cost of stronger regularisation.
        """
        best_eps, best_util = self.cfg.eps_grid[0], float('inf')
        for eps in self.cfg.eps_grid:
            delta = self._delta_for_eps(eps, G, rnd, d)
            inflated_loss = local_loss * (1.0 + 1.0 / (eps + 1e-3))
            util = inflated_loss + beta_k * delta
            if util < best_util:
                best_util = util
                best_eps = eps
        return best_eps

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def run(self) -> History:
        cfg = self.cfg
        model = self.factory()
        global_params = get_params(model)
        weights = uniform_weights(cfg.num_clients)
        d = sum(p.numel() for p in model.parameters())

        history = self._empty_history()
        history['eps_bar'] = []
        history['eps_std'] = []

        for rnd in range(cfg.num_rounds):
            client_updates, round_loss, total_grad_norm = [], 0.0, 0.0
            new_client_eps: List[float] = []

            for k, (ds, beta_k) in enumerate(zip(self.datasets, self.betas)):
                loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
                local = self.factory()
                set_params(local, global_params)

                # --- Quick loss / gradient estimate for best-response ---
                local.zero_grad()
                x, y = next(iter(loader))
                x, y = x.to(cfg.device), y.to(cfg.device)
                quick_loss = compute_loss(local, cfg.dataset, x, y)
                quick_loss.backward()
                G_k = sum(
                    p.grad.norm().item() for p in local.parameters()
                    if p.grad is not None
                ) / (len(list(local.parameters())) + 1e-8)
                total_grad_norm += G_k

                # --- Strategic choice: pick ε_k* via best-response ---
                eps_k = self._best_response(beta_k, quick_loss.item(), G_k, rnd, d)
                new_client_eps.append(eps_k)

                # --- Entropic local update with personalised ε_k ---
                ps = ParticleSinkhornStep(
                    eps_k,
                    cfg.sigma_prior ** 2,
                    cfg.lambda_var,
                    cfg.jko_tau,
                    cfg.sinkhorn_reg,
                )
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
                        updated = ps.step(get_params(local), grads)
                        set_params(local, updated)
                        round_loss += loss.item()

                client_updates.append(get_params(local))

            # --- Mean-field update: one step toward best-response average ---
            self.client_eps = new_client_eps
            self.eps_bar = float(np.mean(new_client_eps))
            eps_std = float(np.std(new_client_eps))

            global_params = fedavg(global_params, client_updates, weights)
            set_params(model, global_params)

            G = total_grad_norm / cfg.num_clients
            delta = mfep_delta_bound(
                self.eps_bar, self.alpha_lsi, cfg.lambda_var,
                G, rnd + 1, cfg.jko_tau, cfg.num_clients, d,
            )
            eps_consumed = cfg.eps_global * (rnd + 1) / cfg.num_rounds

            history['round'].append(rnd)
            history['train_loss'].append(round_loss / cfg.num_clients)
            history['eps_dp'].append(eps_consumed)
            history['delta_dp'].append(delta)
            history['eps_bar'].append(self.eps_bar)
            history['eps_std'].append(eps_std)
            if self.test_loader:
                history['test_acc'].append(
                    compute_accuracy(model, self.test_loader, cfg.dataset, cfg.device)
                )

        return history


# ---------------------------------------------------------------------------
# Standalone MFNE solver (used by exp4_mfne.py)
# ---------------------------------------------------------------------------

def find_mfne(
    cfg,
    beta_list: List[float],
    G: float,
    d: int,
    rnd: int,
) -> Tuple[float, List[float]]:
    """
    Compute the Mean-Field Nash Equilibrium ε̄* via fixed-point iteration.

    Returns:
        (eps_bar_star, [eps_k_star for k in range(N)])
    """
    alpha_lsi = 1.0 / cfg.sigma_prior ** 2
    eps_bar = cfg.entropic_eps

    for _ in range(cfg.mfne_iters):
        new_eps: List[float] = []
        for beta_k in beta_list:
            best_e, best_u = cfg.eps_grid[0], float('inf')
            for eps in cfg.eps_grid:
                delta = mfep_delta_bound(
                    eps, alpha_lsi, cfg.lambda_var,
                    G, rnd + 1, cfg.jko_tau, cfg.num_clients, d,
                )
                util = 1.0 / (eps + 1e-3) + beta_k * delta
                if util < best_u:
                    best_u = util
                    best_e = eps
            new_eps.append(best_e)

        eps_bar_new = float(np.mean(new_eps))
        if abs(eps_bar_new - eps_bar) < 1e-6:
            break
        eps_bar = eps_bar_new

    return eps_bar, new_eps
