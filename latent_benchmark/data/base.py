from __future__ import annotations

from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np


@dataclass
class DatasetBundle:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray | None
    y_test: np.ndarray | None
    info: dict

    @property
    def has_labels(self) -> bool:
        return self.y_train is not None and self.y_test is not None

    @property
    def input_dim(self) -> int:
        return int(self.X_train.shape[1])

    @property
    def class_count(self) -> int | None:
        if not self.has_labels:
            return None
        return int(len(np.unique(np.concatenate([self.y_train, self.y_test]))))


class DatasetLoader(ABC):
    @abstractmethod
    def load(self, seed: int, test_size: float) -> DatasetBundle:
        raise NotImplementedError
