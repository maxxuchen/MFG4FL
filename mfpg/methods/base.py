"""Abstract base class for all federated learning methods."""

from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional

import torch.nn as nn
from torch.utils.data import DataLoader

from mfpg.config import Config

# History dict keys produced by every method's run().
History = Dict[str, list]


class FLMethod(ABC):
    """
    Common interface for FL privacy methods.

    Subclasses must implement :meth:`run`, which trains a global model for
    ``cfg.num_rounds`` rounds and returns a ``History`` dict with at least
    the keys: ``round``, ``train_loss``, ``eps_dp``, ``delta_dp``.
    ``test_acc`` is populated when *test_loader* is provided.
    """

    def __init__(
        self,
        cfg: Config,
        client_datasets: list,
        model_factory: Callable[[], nn.Module],
        test_loader: Optional[DataLoader] = None,
    ):
        self.cfg = cfg
        self.datasets = client_datasets
        self.factory = model_factory
        self.test_loader = test_loader

    @abstractmethod
    def run(self) -> History:
        ...

    def _empty_history(self) -> History:
        return {
            'round': [],
            'train_loss': [],
            'test_acc': [],
            'eps_dp': [],
            'delta_dp': [],
        }
