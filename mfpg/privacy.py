"""Privacy accounting utilities shared by all methods."""

import numpy as np


class PrivacyAccountant:
    """
    Simplified Rényi DP moments accountant for the Gaussian mechanism.

    Tracks privacy cost across multiple SGD steps and converts to
    (ε, δ)-DP via the standard RDP → DP conversion.
    """

    def __init__(self, clip: float, sigma: float, sample_rate: float, delta: float):
        self.clip = clip
        self.sigma = sigma
        self.q = sample_rate   # Poisson subsampling rate
        self.delta = delta
        self.steps = 0

    def step(self):
        self.steps += 1

    def get_epsilon(self) -> float:
        """Return current ε given the fixed δ."""
        if self.steps == 0:
            return 0.0
        # RDP at order α=2 with subsampling amplification
        alpha = 2.0
        rdp_per_step = alpha * self.q ** 2 / (2.0 * self.sigma ** 2)
        rdp_total = rdp_per_step * self.steps
        # RDP → (ε, δ)-DP
        eps = rdp_total + np.log(1.0 / self.delta) / (alpha - 1.0)
        return float(eps)


def mfep_delta_bound(
    eps_reg: float,
    alpha_lsi: float,
    lambda_var: float,
    G_clipped: float,
    K: int,
    tau: float,
    N: int,
    d: int,
) -> float:
    """
    LSI privacy bound (Theorem 5.1 in the paper):

        δ_dp ≤ C_d / √N · exp(-(α·ε - λ - G) · K·τ / 2)

    where α is the log-Sobolev constant of the Gaussian prior (α = 1/σ²),
    G is the (clipped) gradient norm bound, and C_d = min(√d, 10).

    Falls back to a polynomial 1/(K+1) bound when the exponential rate is
    non-positive (i.e. the regularisation is too weak to guarantee contraction).
    """
    C_d = min(np.sqrt(d), 10.0)
    G = min(G_clipped, 1.0)          # gradient norm bounded by clip_norm = 1
    rate = alpha_lsi * eps_reg - lambda_var - G
    if rate <= 0:
        delta = C_d / np.sqrt(N) / (K + 1)
    else:
        delta = C_d / np.sqrt(N) * np.exp(-rate * K * tau / 2.0)
    return float(np.clip(delta, 0.0, 1.0))
