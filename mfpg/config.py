from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # ---- Federated learning ----
    num_clients: int = 20
    num_rounds: int = 30
    local_epochs: int = 2
    lr: float = 0.01
    batch_size: int = 32

    # ---- Differential privacy ----
    eps_global: float = 1.0   # target ε for DP accounting / noise calibration
    delta_dp: float = 1e-5
    clip_norm: float = 1.0    # gradient clipping norm C

    # ---- MFEP / MFPG entropic params ----
    entropic_eps: float = 0.5  # default regularisation strength ε_reg
    lambda_var: float = 0.01   # variance penalty λ
    sigma_prior: float = 1.0   # Gaussian prior std σ
    jko_tau: float = 0.1       # JKO step size τ
    sinkhorn_reg: float = 0.1  # Sinkhorn entropic regularisation η

    # ---- MAPG-DP disutility ----
    beta: float = 1.0          # privacy-accuracy trade-off β
    discount: float = 0.9      # temporal discount λ (dynamic game)

    # ---- MFPG equilibrium search ----
    mfne_iters: int = 10       # fixed-point iterations for MFNE
    eps_grid: List[float] = field(
        default_factory=lambda: [0.1, 0.3, 0.5, 1.0, 2.0]
    )

    # ---- Dataset ----
    dataset: str = 'logistic'  # 'quadratic' | 'logistic' | 'mnist'
    n_samples: int = 1000      # synthetic dataset size
    d: int = 10                # feature dimension (synthetic)

    # ---- Misc ----
    device: str = 'cpu'
    results_dir: str = 'results'
    seed: int = 42
