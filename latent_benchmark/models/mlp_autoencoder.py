from __future__ import annotations

import numpy as np

from .base import BaseLatentModel


class MLPAutoencoderModel(BaseLatentModel):
    """
    Generic PyTorch MLP autoencoder baseline for tabular/flattened data.

    Model params:
        hidden_dim: int | None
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
        hidden_dim = int(self.params.get("hidden_dim") or max(self.latent_dim * 4, min(256, input_dim)))
        max_epochs = int(self.params.get("max_epochs", 100))
        batch_size = int(self.params.get("batch_size", 128))
        learning_rate = float(self.params.get("learning_rate", 1e-3))
        patience = int(self.params.get("patience", 15))
        device = self.params.get("device", "cpu")

        class AE(nn.Module):
            def __init__(self, input_dim, hidden_dim, latent_dim):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, latent_dim),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(latent_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, input_dim),
                )

            def forward(self, x):
                z = self.encoder(x)
                x_hat = self.decoder(z)
                return x_hat

        self.model = AE(input_dim, hidden_dim, self.latent_dim).to(device)
        opt = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        loss_fn = nn.MSELoss()

        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        loader = DataLoader(TensorDataset(X_train_t), batch_size=batch_size, shuffle=True)

        if X_test is not None:
            X_val_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        else:
            X_val_t = X_train_t.to(device)

        best_loss = float("inf")
        best_state = None
        bad_epochs = 0

        for _ in range(max_epochs):
            self.model.train()
            for (xb,) in loader:
                xb = xb.to(device)
                opt.zero_grad()
                loss = loss_fn(self.model(xb), xb)
                loss.backward()
                opt.step()

            self.model.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model(X_val_t), X_val_t).item()

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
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

    def transform(self, X):
        import torch

        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32).to(self.device)
            z = self.model.encoder(x).detach().cpu().numpy()
        return z.astype("float32")

    def reconstruction_error(self, X) -> float:
        import torch
        from torch import nn

        self.model.eval()
        loss_fn = nn.MSELoss()
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32).to(self.device)
            loss = loss_fn(self.model(x), x).item()
        return float(loss)
