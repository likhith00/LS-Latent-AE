from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from .base import BaseLatentModel


class PCALatentModel(BaseLatentModel):
    """
    Simple baseline model.

    This is included so the generalized codebase can run immediately without TabNet.
    """

    def fit(self, X_train, X_test=None, y_train=None, y_test=None):
        n_components = min(self.latent_dim, X_train.shape[1], X_train.shape[0] - 1)
        n_components = max(1, int(n_components))

        self.model = PCA(n_components=n_components, random_state=self.seed)
        self.model.fit(X_train)
        self.actual_latent_dim_ = n_components
        return self

    def transform(self, X):
        return self.model.transform(X).astype("float32")

    def reconstruction_error(self, X) -> float:
        Z = self.model.transform(X)
        X_hat = self.model.inverse_transform(Z)
        return float(np.mean((X - X_hat) ** 2))
