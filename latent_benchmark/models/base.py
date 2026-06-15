from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np


class BaseLatentModel(ABC):
    """
    Common interface for every latent model.

    To add a new model later:
      1. Create a class that inherits BaseLatentModel.
      2. Implement fit(), transform(), and reconstruction_error().
      3. Register it in models/registry.py.
    """

    def __init__(self, latent_dim: int, seed: int = 42, **params):
        self.latent_dim = int(latent_dim)
        self.seed = int(seed)
        self.params = params

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray | None = None,
        y_train: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> "BaseLatentModel":
        raise NotImplementedError

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray | None = None,
        y_train: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> np.ndarray:
        self.fit(X_train, X_test, y_train, y_test)
        return self.transform(X_train)

    def reconstruction_error(self, X: np.ndarray) -> float:
        return float("nan")

    def save(self, path: str | Path) -> None:
        # Optional for later models
        return None
