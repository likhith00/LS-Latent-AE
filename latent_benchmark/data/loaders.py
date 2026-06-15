from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass

from .base import DatasetBundle, DatasetLoader
from latent_benchmark.hf_utils import get_hf_token

def _encode_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.dtype.kind in {"U", "S", "O"}:
        values = sorted({str(v) for v in y.tolist()})
        mapping = {v: i for i, v in enumerate(values)}
        return np.asarray([mapping[str(v)] for v in y], dtype=int)
    return y.astype(int)


def _split(
    X: np.ndarray,
    y: np.ndarray | None,
    seed: int,
    test_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    if y is None:
        X_train, X_test = train_test_split(X, test_size=test_size, random_state=seed)
        return X_train, X_test, None, None

    y = _encode_labels(y)
    counts = np.bincount(y) if y.dtype.kind in {"i", "u"} and y.min() >= 0 else np.array([])
    stratify = y if len(np.unique(y)) > 1 and len(counts) and counts.min() >= 2 else None

    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)


@dataclass
class SklearnDatasetLoader(DatasetLoader):
    name: str = "iris"
    scale: bool = True

    def load(self, seed: int, test_size: float) -> DatasetBundle:
        loaders = {
            "iris": load_iris,
            "wine": load_wine,
            "breast_cancer": load_breast_cancer,
            "digits": load_digits,
        }

        if self.name not in loaders:
            raise ValueError(f"Unknown sklearn dataset: {self.name}. Available: {sorted(loaders)}")

        bunch = loaders[self.name]()
        X = bunch.data.astype("float32")
        y = bunch.target.astype(int)

        if self.scale:
            X = StandardScaler().fit_transform(X).astype("float32")

        X_train, X_test, y_train, y_test = _split(X, y, seed, test_size)

        return DatasetBundle(
            X_train=X_train.astype("float32"),
            X_test=X_test.astype("float32"),
            y_train=y_train,
            y_test=y_test,
            info={
                "dataset": self.name,
                "source": f"sklearn.{self.name}",
                "sample_count": int(X.shape[0]),
                "input_dim": int(X.shape[1]),
                "class_count": int(len(np.unique(y))),
                "feature_names": list(getattr(bunch, "feature_names", [])),
                "target_names": list(getattr(bunch, "target_names", [])),
            },
        )

@dataclass
class TFDSImageDatasetLoader(DatasetLoader):
    """
    Loads image datasets from TensorFlow Datasets and returns flattened image arrays.

    Suitable for:
      - MNIST
      - Fashion-MNIST
      - CIFAR-10
      - CIFAR-100
      - SVHN
      - KMNIST
      - EMNIST
      - STL-10
      - Oxford Flowers 102
      - Caltech-101
      - EuroSAT
      - Malaria
      - Cats vs Dogs
      - CelebA
      - Food-101
      - PatchCamelyon

    Kaggle/manual datasets are intentionally not included here.
    """

    tfds_name: str
    dataset_name: str
    image_size: tuple[int, int] = (64, 64)
    split: str = "train"
    max_samples: int | None = None
    flatten: bool = True
    normalize: bool = True
    grayscale: bool = False
    label_key: str = "label"

    def load(self, seed: int, test_size: float) -> DatasetBundle:
        try:
            import tensorflow_datasets as tfds
            import tensorflow as tf
        except Exception as e:
            raise RuntimeError(
                "TFDS image datasets require tensorflow and tensorflow-datasets. "
                "Install with: pip install tensorflow tensorflow-datasets"
            ) from e

        ds = tfds.load(
            self.tfds_name,
            split=self.split,
            as_supervised=False,
            shuffle_files=False,
        )

        X_list = []
        y_list = []

        for i, example in enumerate(tfds.as_numpy(ds)):
            if self.max_samples is not None and i >= self.max_samples:
                break

            if "image" not in example:
                continue

            image = example["image"]

            # Ensure image has channel dimension.
            # MNIST/KMNIST/EMNIST are usually H x W x 1.
            # RGB datasets are H x W x 3.
            image = tf.convert_to_tensor(image)

            if len(image.shape) == 2:
                image = tf.expand_dims(image, axis=-1)

            image = tf.image.resize(image, self.image_size)

            # Convert RGB -> grayscale only when image has 3 channels.
            # Do not call rgb_to_grayscale on MNIST because it already has 1 channel.
            if self.grayscale:
                channels = image.shape[-1]

                if channels == 3:
                    image = tf.image.rgb_to_grayscale(image)
                elif channels == 1:
                    pass
                else:
                    # fallback for unusual channel counts
                    image = image[..., :1]

            image = image.numpy().astype("float32")

            if self.normalize:
                image = image / 255.0

            if self.flatten:
                image = image.reshape(-1)

            X_list.append(image)

            label = None

            if self.label_key in example:
                label = example[self.label_key]

            # CelebA has attribute labels, not a normal single class label.
            # For now, use one selected attribute if available.
            elif "attributes" in example:
                attrs = example["attributes"]

                if isinstance(attrs, dict):
                    first_key = sorted(attrs.keys())[0]
                    label = attrs[first_key]
                else:
                    label = None

            if label is not None:
                y_list.append(label)

        X = np.asarray(X_list, dtype="float32")

        y = None
        if len(y_list) == len(X_list) and len(y_list) > 0:
            y = np.asarray(y_list)
            y = _encode_labels(y)

        X_train, X_test, y_train, y_test = _split(X, y, seed, test_size)

        class_count = int(len(np.unique(y))) if y is not None else None

        return DatasetBundle(
            X_train=X_train.astype("float32"),
            X_test=X_test.astype("float32"),
            y_train=y_train,
            y_test=y_test,
            info={
                "dataset": self.dataset_name,
                "source": f"tfds:{self.tfds_name}",
                "domain": "image",
                "sample_count": int(X.shape[0]),
                "input_dim": int(X.shape[1]),
                "class_count": class_count,
                "image_size": list(self.image_size),
                "flatten": self.flatten,
                "has_labels": y is not None,
            },
        )
    

@dataclass
class HFTextDatasetLoader(DatasetLoader):
    """
    Generic Hugging Face text dataset loader.

    Returns raw text as X. BARTAutoencoderModel will tokenize internally.
    """

    hf_name: str
    dataset_name: str
    text_columns: list[str]
    label_column: str | None = None
    hf_config: str | None = None
    split: str = "train"
    max_samples: int | None = None
    drop_labels: bool = False
    require_token: bool = False

    def load(self, seed: int, test_size: float) -> DatasetBundle:
        try:
            from datasets import load_dataset
        except Exception as e:
            raise RuntimeError(
                "Hugging Face datasets package is required. Install with: pip install datasets"
            ) from e

        token = get_hf_token(required=self.require_token)

        try:
            if self.hf_config:
                ds = load_dataset(
                    self.hf_name,
                    self.hf_config,
                    split=self.split,
                    token=token,
                )
            else:
                ds = load_dataset(
                    self.hf_name,
                    split=self.split,
                    token=token,
                )
        except TypeError:
            # Older datasets versions use use_auth_token
            if self.hf_config:
                ds = load_dataset(
                    self.hf_name,
                    self.hf_config,
                    split=self.split,
                    use_auth_token=token,
                )
            else:
                ds = load_dataset(
                    self.hf_name,
                    split=self.split,
                    use_auth_token=token,
                )

        texts = []
        labels = []

        for i, row in enumerate(ds):
            if self.max_samples is not None and i >= self.max_samples:
                break

            parts = []

            for col in self.text_columns:
                if col in row and row[col] is not None:
                    parts.append(str(row[col]))

            text = " ".join(parts).strip()

            if not text:
                continue

            texts.append(text)

            if (
                not self.drop_labels
                and self.label_column is not None
                and self.label_column in row
                and row[self.label_column] is not None
            ):
                labels.append(row[self.label_column])

        X = np.asarray(texts, dtype=object)

        y = None
        if len(labels) == len(texts) and len(labels) > 0:
            y = np.asarray(labels)
            y = _encode_labels(y)

        X_train, X_test, y_train, y_test = _split(X, y, seed, test_size)

        class_count = int(len(np.unique(y))) if y is not None else None

        return DatasetBundle(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            info={
                "dataset": self.dataset_name,
                "source": f"huggingface:{self.hf_name}",
                "hf_config": self.hf_config,
                "split": self.split,
                "domain": "text",
                "sample_count": int(len(X)),
                "input_dim": 1,
                "class_count": class_count,
                "has_labels": y is not None,
                "raw_text": True,
                "drop_labels": self.drop_labels,
            },
        )


@dataclass
class ProcessedNpyDatasetLoader(DatasetLoader):
    processed_dir: str | Path
    require_labels: bool = False
    scale: bool = False

    def load(self, seed: int, test_size: float) -> DatasetBundle:
        processed_dir = Path(self.processed_dir)
        metadata_path = processed_dir / "processed_metadata.json"

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"processed_metadata.json not found in {processed_dir}. "
                "Run your preprocessing script first."
            )

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        X = np.load(processed_dir / metadata.get("data_file", "X.npy"), allow_pickle=False).astype("float32")
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)

        if self.scale:
            X = StandardScaler().fit_transform(X).astype("float32")

        y = None
        target_file = metadata.get("target_file")
        if target_file:
            y = np.load(processed_dir / target_file, allow_pickle=True)
            y = _encode_labels(y)

        if self.require_labels and y is None:
            raise ValueError(f"Labels are required but no y.npy was found in {processed_dir}")

        X_train, X_test, y_train, y_test = _split(X, y, seed, test_size)

        class_count = int(len(np.unique(y))) if y is not None else None

        return DatasetBundle(
            X_train=X_train.astype("float32"),
            X_test=X_test.astype("float32"),
            y_train=y_train,
            y_test=y_test,
            info={
                "dataset": metadata.get("name") or processed_dir.parent.name,
                "source": "processed_npy",
                "processed_dir": str(processed_dir),
                "sample_count": int(X.shape[0]),
                "input_dim": int(X.shape[1]),
                "class_count": class_count,
                "has_labels": y is not None,
                "original_metadata": metadata,
            },
        )
