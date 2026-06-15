from __future__ import annotations

from .base import BaseLatentModel
from .pca_model import PCALatentModel
from .mlp_autoencoder import MLPAutoencoderModel
from .tabnet_model import TabNetLatentModel
from .masked_autoencoder import MaskedAutoencoderModel
from .bart_autoencoder import BARTAutoencoderModel


MODEL_REGISTRY: dict[str, type[BaseLatentModel]] = {
    "pca": PCALatentModel,
    "mlp_autoencoder": MLPAutoencoderModel,
    "tabnet": TabNetLatentModel,
    "masked_autoencoder": MaskedAutoencoderModel,
    "bart_autoencoder": BARTAutoencoderModel,
}


def register_model(name: str, model_cls: type[BaseLatentModel]) -> None:
    MODEL_REGISTRY[name] = model_cls


def get_model_class(name: str) -> type[BaseLatentModel]:
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_name={name!r}. Available: {sorted(MODEL_REGISTRY)}. "
            "Add your model in latent_benchmark/models/registry.py."
        )
    return MODEL_REGISTRY[key]


def create_model(name: str, latent_dim: int, seed: int, **params) -> BaseLatentModel:
    cls = get_model_class(name)
    return cls(latent_dim=latent_dim, seed=seed, **params)
