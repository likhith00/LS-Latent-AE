from __future__ import annotations

import numpy as np

from .base import BaseLatentModel


class TabNetLatentModel(BaseLatentModel):
    """
    TabNet plugin.

    This follows the same idea as your notebook:
      1. unsupervised TabNetPretrainer
      2. optional supervised TabNetClassifier when labels exist
      3. extract decision-step embeddings

    Params:
        n_steps, gamma, lambda_sparse, learning_rate, mask_type,
        max_epochs, patience, batch_size, virtual_batch_size,
        pretraining_ratio, device_name
    """

    def fit(self, X_train, X_test=None, y_train=None, y_test=None):
        import torch
        from pytorch_tabnet.pretraining import TabNetPretrainer
        from pytorch_tabnet.tab_model import TabNetClassifier

        self.n_steps = int(self.params.get("n_steps", 3))

        common = dict(
            n_d=self.latent_dim,
            n_a=self.latent_dim,
            n_steps=self.n_steps,
            gamma=float(self.params.get("gamma", 1.3)),
            lambda_sparse=float(self.params.get("lambda_sparse", 1e-4)),
            optimizer_fn=torch.optim.Adam,
            optimizer_params=dict(lr=float(self.params.get("learning_rate", 2e-2))),
            mask_type=self.params.get("mask_type", "sparsemax"),
            seed=self.seed,
            verbose=int(self.params.get("verbose", 0)),
            device_name=self.params.get("device_name", "cpu"),
        )

        max_epochs = int(self.params.get("max_epochs", 200))
        patience = int(self.params.get("patience", 30))
        batch_size = int(self.params.get("batch_size", 32))
        virtual_batch_size = int(self.params.get("virtual_batch_size", 16))
        pretraining_ratio = float(self.params.get("pretraining_ratio", 0.5))

        self.pretrainer = TabNetPretrainer(**common)
        eval_set = [X_test] if X_test is not None else None
        eval_name = ["valid"] if X_test is not None else None

        self.pretrainer.fit(
            X_train=X_train,
            eval_set=eval_set,
            eval_name=eval_name,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            virtual_batch_size=virtual_batch_size,
            pretraining_ratio=pretraining_ratio,
        )

        self.supervised = y_train is not None and y_test is not None

        if self.supervised:
            self.model = TabNetClassifier(**common)
            self.model.fit(
                X_train=X_train,
                y_train=y_train,
                eval_set=[(X_test, y_test)] if X_test is not None else None,
                eval_name=["valid"] if X_test is not None else None,
                eval_metric=["accuracy"],
                max_epochs=max_epochs,
                patience=patience,
                batch_size=batch_size,
                virtual_batch_size=virtual_batch_size,
                from_unsupervised=self.pretrainer,
            )
        else:
            self.model = self.pretrainer

        return self

    def transform(self, X):
        return _extract_tabnet_embeddings(self.model, X).astype("float32")

    def reconstruction_error(self, X) -> float:
        history = getattr(self.pretrainer, "history", None)
        if history is not None:
            hist = getattr(history, "history", {})
            for key in ["valid_unsup_loss", "loss"]:
                values = hist.get(key)
                if values:
                    return float(np.nanmin(values))
        return float("nan")


def _extract_tabnet_embeddings(model, X: np.ndarray) -> np.ndarray:
    """
    Tries several TabNet internals because pytorch-tabnet versions differ.
    """
    import torch

    device = getattr(model, "device", None)
    if device is None:
        device = torch.device("cpu")

    network = getattr(model, "network", None)
    if network is None and hasattr(model, "_set_network"):
        model._set_network()
        network = model.network

    if network is None:
        raise RuntimeError("Could not access TabNet network for embedding extraction.")

    network.eval()
    X_tensor = torch.as_tensor(X, dtype=torch.float32).to(device)

    with torch.no_grad():
        if hasattr(network, "encoder"):
            encoded = network.encoder(X_tensor)

            if isinstance(encoded, tuple):
                encoded = encoded[0]

            if isinstance(encoded, list):
                encoded = torch.cat(encoded, dim=1)

            return encoded.detach().cpu().numpy()

        output = network(X_tensor)
        if isinstance(output, tuple):
            output = output[0]
        if isinstance(output, list):
            output = torch.cat(output, dim=1)
        return output.detach().cpu().numpy()
