from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import json


@dataclass
class SearchConfig:
    initial_dims: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64, 128,256])
    max_recursion_depth: int = 2
    max_dims_per_level: int = 10
    min_interval_size: int = 2
    score_column: str = "identifiability_score"


@dataclass
class DataConfig:
    dataset_source: str = "sklearn_iris"
    processed_dir: str | None = None
    dataset_name: str | None = None
    test_size: float = 0.30
    seed: int = 42
    require_labels: bool = False


@dataclass
class ModelConfig:
    model_name: str = "pca"
    model_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricConfig:
    neighborhood_k: int = 5
    noise_std: float = 0.05
    compute_labelled_metrics: bool = True
    compute_unlabelled_metrics: bool = True


@dataclass
class RuntimeConfig:
    seeds: list[int] = field(default_factory=lambda: [0])
    output_dir: str = "latent_benchmark_output"
    embeddings_dir: str = "embeddings"
    plots_dir: str = "plots"
    results_dir: str = "results"
    save_embeddings: bool = True
    save_plots: bool = False
    verbose: bool = True


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    metrics: MetricConfig = field(default_factory=MetricConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def make_output_dirs(self) -> dict[str, Path]:
        base = Path(self.runtime.output_dir)
        paths = {
            "base": base,
            "embeddings": base / self.runtime.embeddings_dir,
            "plots": base / self.runtime.plots_dir,
            "results": base / self.runtime.results_dir,
        }
        for path in paths.values():
            path.mkdir(parents=True, exist_ok=True)
        return paths

    def save(self) -> Path:
        paths = self.make_output_dirs()
        path = paths["base"] / "experiment_config.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        return path

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        return cls(
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            search=SearchConfig(**raw.get("search", {})),
            metrics=MetricConfig(**raw.get("metrics", {})),
            runtime=RuntimeConfig(**raw.get("runtime", {})),
        )

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        return path
