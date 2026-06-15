from __future__ import annotations

import numpy as np

from .base import BaseLatentModel


class MaskedAutoencoderModel(BaseLatentModel):
    """
    Generic MLP Masked Autoencoder for flattened image/tabular data.

    It masks random input features and trains the model to reconstruct the
    original full input.

    Works with flattened images:
      X shape = [n_samples, height * width * channels]

    Model params:
        hidden_dim: int
        encoder_depth: int
        decoder_depth: int
        mask_ratio: float
        max_epochs: int
        batch_size: int
        learning_rate: float
        patience: int
        device: "cpu" or "cuda"
    """

    def fit(self, X_train, X_test=None, y_train=None, y_test=None):
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)

        input_dim = X_train.shape[1]

        hidden_dim = int(
            self.params.get(
                "hidden_dim",
                max(256, min(1024, input_dim // 2)),
            )
        )

        encoder_depth = int(self.params.get("encoder_depth", 2))
        decoder_depth = int(self.params.get("decoder_depth", 2))
        mask_ratio = float(self.params.get("mask_ratio", 0.50))
        max_epochs = int(self.params.get("max_epochs", 100))
        batch_size = int(self.params.get("batch_size", 128))
        learning_rate = float(self.params.get("learning_rate", 1e-3))
        patience = int(self.params.get("patience", 15))
        device = self.params.get("device", "cpu")

        class MLPBlock(nn.Module):
            def __init__(self, in_dim, out_dim):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, out_dim),
                    nn.LayerNorm(out_dim),
                    nn.GELU(),
                )

            def forward(self, x):
                return self.net(x)

        class MAE(nn.Module):
            def __init__(
                self,
                input_dim,
                hidden_dim,
                latent_dim,
                encoder_depth,
                decoder_depth,
            ):
                super().__init__()

                encoder_layers = []
                current_dim = input_dim

                for _ in range(encoder_depth):
                    encoder_layers.append(MLPBlock(current_dim, hidden_dim))
                    current_dim = hidden_dim

                encoder_layers.append(nn.Linear(current_dim, latent_dim))
                self.encoder = nn.Sequential(*encoder_layers)

                decoder_layers = []
                current_dim = latent_dim

                for _ in range(decoder_depth):
                    decoder_layers.append(MLPBlock(current_dim, hidden_dim))
                    current_dim = hidden_dim

                decoder_layers.append(nn.Linear(current_dim, input_dim))
                self.decoder = nn.Sequential(*decoder_layers)

            def forward(self, x_masked):
                z = self.encoder(x_masked)
                x_hat = self.decoder(z)
                return x_hat, z

        self.model = MAE(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=self.latent_dim,
            encoder_depth=encoder_depth,
            decoder_depth=decoder_depth,
        ).to(device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        loss_fn = nn.MSELoss(reduction="none")

        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        train_loader = DataLoader(
            TensorDataset(X_train_t),
            batch_size=batch_size,
            shuffle=True,
        )

        if X_test is not None:
            X_val_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        else:
            X_val_t = X_train_t.to(device)

        best_loss = float("inf")
        best_state = None
        bad_epochs = 0

        for epoch in range(max_epochs):
            self.model.train()

            for (xb,) in train_loader:
                xb = xb.to(device)

                mask = torch.rand_like(xb) < mask_ratio
                xb_masked = xb.clone()
                xb_masked[mask] = 0.0

                x_hat, _ = self.model(xb_masked)

                # MAE loss is calculated mainly on masked positions.
                per_feature_loss = loss_fn(x_hat, xb)

                if mask.any():
                    loss = per_feature_loss[mask].mean()
                else:
                    loss = per_feature_loss.mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            val_loss = self._validation_loss(X_val_t, mask_ratio, device)

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.model.state_dict().items()
                }
                bad_epochs = 0
            else:
                bad_epochs += 1

            if bad_epochs >= patience:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.device = device
        self.best_reconstruction_error_ = float(best_loss)
        return self

    def _validation_loss(self, X_val_t, mask_ratio, device):
        import torch
        from torch import nn

        self.model.eval()
        loss_fn = nn.MSELoss(reduction="none")

        with torch.no_grad():
            mask = torch.rand_like(X_val_t) < mask_ratio
            X_masked = X_val_t.clone()
            X_masked[mask] = 0.0

            X_hat, _ = self.model(X_masked)

            per_feature_loss = loss_fn(X_hat, X_val_t)

            if mask.any():
                return float(per_feature_loss[mask].mean().item())

            return float(per_feature_loss.mean().item())

    def transform(self, X):
        import torch

        self.model.eval()

        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32).to(self.device)

            # During embedding extraction, do not mask.
            z = self.model.encoder(x)

        return z.detach().cpu().numpy().astype("float32")

    def reconstruction_error(self, X) -> float:
        import torch
        from torch import nn

        self.model.eval()
        loss_fn = nn.MSELoss()

        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32).to(self.device)
            x_hat, _ = self.model(x)

        return float(loss_fn(x_hat, x).item())