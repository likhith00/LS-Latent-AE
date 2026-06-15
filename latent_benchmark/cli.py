from __future__ import annotations

import argparse
from pathlib import Path

from .config import (
    DataConfig,
    ExperimentConfig,
    MetricConfig,
    ModelConfig,
    RuntimeConfig,
    SearchConfig,
)
from .data.registry import get_dataset_loader
from .experiment import LatentExperimentRunner
from .reporting import save_final_outputs
from .search import recursive_dimension_search
from .utils import parse_int_list


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="General latent-dimension benchmark runner."
    )

    parser.add_argument(
        "--config", type=str, default=None, help="Optional JSON config path."
    )

    parser.add_argument("--dataset-source", type=str, default="sklearn_iris")
    parser.add_argument("--processed-dir", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--require-labels", action="store_true")

    parser.add_argument(
        "--model",
        type=str,
        default="pca",
        choices=[
            "pca",
            "mlp_autoencoder",
            "tabnet",
            "masked_autoencoder",
            "bart_autoencoder",
        ],
    )
    parser.add_argument("--output-dir", type=str, default="latent_benchmark_output")

    parser.add_argument("--initial-dims", type=str, default="1,2,4,8,16,32")
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--max-recursion-depth", type=int, default=2)
    parser.add_argument("--max-dims-per-level", type=int, default=10)
    parser.add_argument("--min-interval-size", type=int, default=2)

    # Generic model params
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)

    # TabNet-specific
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--virtual-batch-size", type=int, default=None)

    parser.add_argument("--no-save-embeddings", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    parser.add_argument("--mask-ratio", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--encoder-depth", type=int, default=None)
    parser.add_argument("--decoder-depth", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--image-size", type=int, nargs=2, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--require-hf-token", action="store_true")

    parser.add_argument("--pretrained-model-name", type=str, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--freeze-bart", action="store_true")

    return parser


def build_config_from_args(args) -> ExperimentConfig:
    if args.config:
        cfg = ExperimentConfig.from_json(args.config)
    else:
        cfg = ExperimentConfig()

    cfg.data = DataConfig(
        dataset_source=args.dataset_source,
        processed_dir=args.processed_dir,
        dataset_name=args.dataset_name,
        require_labels=args.require_labels,
    )

    model_params = dict(cfg.model.model_params)

    for key, value in {
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "device": args.device,
        "device_name": args.device,
        "n_steps": args.n_steps,
        "virtual_batch_size": args.virtual_batch_size,
        "mask_ratio": args.mask_ratio,
        "hidden_dim": args.hidden_dim,
        "encoder_depth": args.encoder_depth,
        "decoder_depth": args.decoder_depth,
        "pretrained_model_name": args.pretrained_model_name,
        "max_length": args.max_length,
        "freeze_bart": args.freeze_bart,
        "require_hf_token": args.require_hf_token,
    }.items():
        if value is not None:
            model_params[key] = value

    cfg.model = ModelConfig(
        model_name=args.model,
        model_params=model_params,
    )

    cfg.search = SearchConfig(
        initial_dims=parse_int_list(args.initial_dims),
        max_recursion_depth=args.max_recursion_depth,
        max_dims_per_level=args.max_dims_per_level,
        min_interval_size=args.min_interval_size,
    )

    cfg.runtime = RuntimeConfig(
        seeds=parse_int_list(args.seeds),
        output_dir=args.output_dir,
        save_embeddings=not args.no_save_embeddings,
        verbose=not args.quiet,
    )

    return cfg


def main() -> None:
    args = build_arg_parser().parse_args()
    config = build_config_from_args(args)

    loader = get_dataset_loader(
        config.data.dataset_source,
        processed_dir=config.data.processed_dir,
        require_labels=config.data.require_labels,
        max_samples=args.max_samples,
        split=args.split or "train",
        require_hf_token=args.require_hf_token,
    )
    data = loader.load(seed=config.data.seed, test_size=config.data.test_size)

    if config.data.dataset_name is None:
        config.data.dataset_name = data.info.get("dataset", "dataset")

    runner = LatentExperimentRunner(config=config, data=data)

    raw_df, agg_df, scored_df, history_df = recursive_dimension_search(
        evaluator=runner.train_evaluate_one_dimension,
        initial_dims=config.search.initial_dims,
        seeds=config.runtime.seeds,
        results_dir=runner.paths["results"],
        max_depth=config.search.max_recursion_depth,
        max_dims_per_level=config.search.max_dims_per_level,
        min_interval_size=config.search.min_interval_size,
        score_column=config.search.score_column,
    )

    summary = save_final_outputs(
        raw_df=raw_df,
        agg_df=agg_df,
        scored_df=scored_df,
        history_df=history_df,
        dataset_info=data.info,
        config=config,
    )

    print("\nExperiment complete.")
    print("Dataset:", config.data.dataset_name)
    print("Model:", config.model.model_name)
    print("Optimal latent_dim:", summary["optimal_latent_dim"])
    print("Optimal score:", summary["optimal_score"])
    print("Results folder:", summary["results_dir"])


if __name__ == "__main__":
    main()
