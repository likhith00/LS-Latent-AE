from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data.base import DatasetBundle
from .metrics import compute_all_metrics
from .models.registry import create_model
from .utils import safe_name, set_global_seed


class LatentExperimentRunner:
    """
    Model-agnostic experiment runner.

    It does not care whether the model is TabNet, an MLP autoencoder,
    PCA, Transformer AE, graph AE, audio AE, etc.

    The only requirement is that the model implements BaseLatentModel.
    """

    def __init__(self, config: ExperimentConfig, data: DatasetBundle):
        self.config = config
        self.data = data
        self.paths = config.make_output_dirs()
        self.config.save()

    def train_evaluate_one_dimension(self, latent_dim: int, phase: str, seed: int) -> dict:
        cfg = self.config
        data = self.data

        set_global_seed(seed)

        dataset_name = cfg.data.dataset_name or data.info.get("dataset", "dataset")
        model_name = cfg.model.model_name

        if cfg.runtime.verbose:
            print(f"[{phase.upper()}] model={model_name}, latent_dim={latent_dim}, seed={seed}")

        model = create_model(
            name=model_name,
            latent_dim=latent_dim,
            seed=seed,
            **cfg.model.model_params,
        )

        train_start = time.time()
        model.fit(
            X_train=data.X_train,
            X_test=data.X_test,
            y_train=data.y_train,
            y_test=data.y_test,
        )
        training_time_sec = time.time() - train_start

        inference_start = time.time()
        Z_train = model.transform(data.X_train)
        Z_test = model.transform(data.X_test)
        inference_time_sec = time.time() - inference_start

        reconstruction_error = model.reconstruction_error(data.X_test)

        embeddings_paths = self._save_embeddings(
            dataset_name=dataset_name,
            model_name=model_name,
            phase=phase,
            latent_dim=latent_dim,
            seed=seed,
            Z_train=Z_train,
            Z_test=Z_test,
        )

        metric_start = time.time()
        metrics = compute_all_metrics(
            X_train=data.X_train,
            X_test=data.X_test,
            Z_train=Z_train,
            Z_test=Z_test,
            y_train=data.y_train,
            y_test=data.y_test,
            input_dim=data.info["input_dim"],
            class_count=data.info.get("class_count"),
            seed=seed,
            neighborhood_k=cfg.metrics.neighborhood_k,
            noise_std=cfg.metrics.noise_std,
        )
        metric_time_sec = time.time() - metric_start

        result = {
            "dataset": dataset_name,
            "model_name": model_name,
            "phase": phase,
            "seed": seed,
            "class_count": data.info.get("class_count"),
            "input_dim": data.info.get("input_dim"),
            "sample_count": data.info.get("sample_count"),
            "latent_dim": int(latent_dim),
            "reconstruction_error": float(reconstruction_error),
            "training_time_sec": float(training_time_sec),
            "inference_time_sec": float(inference_time_sec),
            "metric_time_sec": float(metric_time_sec),
            **embeddings_paths,
        }
        result.update(metrics)

        if cfg.runtime.verbose:
            print(
                "    "
                f"Recon={result['reconstruction_error']:.4f} | "
                f"ARI={result.get('ari', float('nan')):.4f} | "
                f"NMI={result.get('nmi', float('nan')):.4f} | "
                f"AUROC={result.get('auroc', float('nan')):.4f} | "
                f"F1={result.get('probe_f1', float('nan')):.4f} | "
                f"Neighborhood={result.get('neighborhood_hit', float('nan')):.4f}"
            )

        return result

    def _save_embeddings(
        self,
        dataset_name: str,
        model_name: str,
        phase: str,
        latent_dim: int,
        seed: int,
        Z_train: np.ndarray,
        Z_test: np.ndarray,
    ) -> dict[str, str | None]:
        if not self.config.runtime.save_embeddings:
            return {"train_embedding_path": None, "test_embedding_path": None}

        name = safe_name(dataset_name)
        model = safe_name(model_name)
        prefix = f"{name}_{model}_{phase}_d_{latent_dim}_seed_{seed}"

        train_path = self.paths["embeddings"] / f"{prefix}_Z_train.npy"
        test_path = self.paths["embeddings"] / f"{prefix}_Z_test.npy"

        np.save(train_path, Z_train)
        np.save(test_path, Z_test)

        # CSV is convenient for quick inspection, but can be large.
        train_csv = self.paths["embeddings"] / f"{prefix}_train_embeddings.csv"
        test_csv = self.paths["embeddings"] / f"{prefix}_test_embeddings.csv"

        pd.DataFrame(Z_train).to_csv(train_csv, index=False)
        pd.DataFrame(Z_test).to_csv(test_csv, index=False)

        return {
            "train_embedding_path": str(train_path),
            "test_embedding_path": str(test_path),
            "train_embedding_csv": str(train_csv),
            "test_embedding_csv": str(test_csv),
        }
