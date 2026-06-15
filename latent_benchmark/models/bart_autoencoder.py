from __future__ import annotations

import math
import numpy as np

from .base import BaseLatentModel
from latent_benchmark.hf_utils import get_hf_token


class BARTAutoencoderModel(BaseLatentModel):
    """
    BART denoising autoencoder for text datasets.

    Input:
      X = array/list of raw text strings

    Output embedding:
      Mean-pooled encoder hidden state.

    Params:
        pretrained_model_name: default "facebook/bart-base"
        max_length: int
        max_epochs: int
        batch_size: int
        learning_rate: float
        patience: int
        device: "cpu" or "cuda"
        freeze_bart: bool
        projection_hidden_dim: int
        require_hf_token: bool

    Important:
      BART encoder hidden size is usually 768.
      To force your experiment latent_dim, we add a projection layer:
          BART encoder output -> latent_dim
    """

    def fit(self, X_train, X_test=None, y_train=None, y_test=None):
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
        from transformers import BartForConditionalGeneration, BartTokenizerFast

        torch.manual_seed(self.seed)

        self.pretrained_model_name = self.params.get(
            "pretrained_model_name",
            "facebook/bart-base",
        )
        self.max_length = int(self.params.get("max_length", 128))
        max_epochs = int(self.params.get("max_epochs", 3))
        batch_size = int(self.params.get("batch_size", 8))
        learning_rate = float(self.params.get("learning_rate", 2e-5))
        patience = int(self.params.get("patience", 2))
        self.device = self.params.get("device", "cpu")
        freeze_bart = bool(self.params.get("freeze_bart", False))
        require_hf_token = bool(self.params.get("require_hf_token", False))

        token = get_hf_token(required=require_hf_token)

        try:
            self.tokenizer = BartTokenizerFast.from_pretrained(
                self.pretrained_model_name,
                token=token,
            )
            self.bart = BartForConditionalGeneration.from_pretrained(
                self.pretrained_model_name,
                token=token,
            )
        except TypeError:
            self.tokenizer = BartTokenizerFast.from_pretrained(
                self.pretrained_model_name,
                use_auth_token=token,
            )
            self.bart = BartForConditionalGeneration.from_pretrained(
                self.pretrained_model_name,
                use_auth_token=token,
            )

        self.bart.to(self.device)

        hidden_size = self.bart.config.d_model

        self.projection = nn.Sequential(
            nn.Linear(hidden_size, self.latent_dim),
        ).to(self.device)

        if freeze_bart:
            for p in self.bart.parameters():
                p.requires_grad = False

        train_texts = [str(x) for x in X_train.tolist()] if hasattr(X_train, "tolist") else [str(x) for x in X_train]

        if X_test is not None:
            val_texts = [str(x) for x in X_test.tolist()] if hasattr(X_test, "tolist") else [str(x) for x in X_test]
        else:
            val_texts = train_texts

        class TextDataset(Dataset):
            def __init__(self, texts):
                self.texts = texts

            def __len__(self):
                return len(self.texts)

            def __getitem__(self, idx):
                return self.texts[idx]

        train_loader = DataLoader(
            TextDataset(train_texts),
            batch_size=batch_size,
            shuffle=True,
        )

        params = list(self.bart.parameters()) + list(self.projection.parameters())
        params = [p for p in params if p.requires_grad]

        optimizer = torch.optim.AdamW(params, lr=learning_rate)

        best_loss = float("inf")
        best_state = None
        bad_epochs = 0

        for epoch in range(max_epochs):
            self.bart.train()
            self.projection.train()

            total_loss = 0.0
            n_batches = 0

            for batch_texts in train_loader:
                batch = self._tokenize(batch_texts)

                outputs = self.bart(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["input_ids"],
                )

                loss = outputs.loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item())
                n_batches += 1

            train_loss = total_loss / max(1, n_batches)
            val_loss = self._compute_loss(val_texts, batch_size=batch_size)

            print(
                f"BART AE epoch {epoch + 1}/{max_epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
            )

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {
                    "bart": {
                        k: v.detach().cpu().clone()
                        for k, v in self.bart.state_dict().items()
                    },
                    "projection": {
                        k: v.detach().cpu().clone()
                        for k, v in self.projection.state_dict().items()
                    },
                }
                bad_epochs = 0
            else:
                bad_epochs += 1

            if bad_epochs >= patience:
                break

        if best_state is not None:
            self.bart.load_state_dict(best_state["bart"])
            self.projection.load_state_dict(best_state["projection"])

        self.best_reconstruction_error_ = float(best_loss)
        return self

    def _tokenize(self, texts):
        batch = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            key: value.to(self.device)
            for key, value in batch.items()
        }

    def _mean_pool(self, hidden_states, attention_mask):
        import torch

        mask = attention_mask.unsqueeze(-1).float()
        hidden_states = hidden_states * mask

        summed = hidden_states.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)

        return summed / counts

    def transform(self, X):
        import torch
        from torch.utils.data import DataLoader

        self.bart.eval()
        self.projection.eval()

        texts = [str(x) for x in X.tolist()] if hasattr(X, "tolist") else [str(x) for x in X]

        batch_size = int(self.params.get("batch_size", 8))

        all_z = []

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                batch = self._tokenize(batch_texts)

                encoder_outputs = self.bart.model.encoder(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    return_dict=True,
                )

                pooled = self._mean_pool(
                    encoder_outputs.last_hidden_state,
                    batch["attention_mask"],
                )

                z = self.projection(pooled)
                all_z.append(z.detach().cpu().numpy())

        return np.concatenate(all_z, axis=0).astype("float32")

    def reconstruction_error(self, X) -> float:
        batch_size = int(self.params.get("batch_size", 8))
        texts = [str(x) for x in X.tolist()] if hasattr(X, "tolist") else [str(x) for x in X]
        return self._compute_loss(texts, batch_size=batch_size)

    def _compute_loss(self, texts, batch_size: int) -> float:
        import torch

        self.bart.eval()

        losses = []

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                batch = self._tokenize(batch_texts)

                outputs = self.bart(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["input_ids"],
                )

                losses.append(float(outputs.loss.item()))

        if not losses:
            return float("nan")

        return float(np.mean(losses))

