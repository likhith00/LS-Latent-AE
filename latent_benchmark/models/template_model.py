from __future__ import annotations

import numpy as np

from .base import BaseLatentModel


class YourNewModel(BaseLatentModel):
    """
    Copy this file when adding a new model.

    Required methods:
      - fit(...)
      - transform(...)
      - reconstruction_error(...), optional but recommended

    Then register it in latent_benchmark/models/registry.py.
    """

    def fit(self, X_train, X_test=None, y_train=None, y_test=None):
        # TODO: train your model here
        # self.model = ...
        return self

    def transform(self, X):
        # TODO: return latent embeddings with shape [n_samples, latent_dim]
        raise NotImplementedError

    def reconstruction_error(self, X) -> float:
        # TODO: return reconstruction error if your model supports reconstruction
        return float("nan")
