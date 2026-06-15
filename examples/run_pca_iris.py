from latent_benchmark.config import ExperimentConfig, DataConfig, ModelConfig, RuntimeConfig, SearchConfig
from latent_benchmark.data.registry import get_dataset_loader
from latent_benchmark.experiment import LatentExperimentRunner
from latent_benchmark.search import recursive_dimension_search
from latent_benchmark.reporting import save_final_outputs

config = ExperimentConfig(
    data=DataConfig(dataset_source="sklearn_iris", dataset_name="Iris"),
    model=ModelConfig(model_name="pca"),
    search=SearchConfig(initial_dims=[1, 2, 3, 4], max_recursion_depth=1),
    runtime=RuntimeConfig(seeds=[0], output_dir="outputs/pca_iris"),
)

loader = get_dataset_loader(config.data.dataset_source)
data = loader.load(seed=config.data.seed, test_size=config.data.test_size)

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

summary = save_final_outputs(raw_df, agg_df, scored_df, history_df, data.info, config)
print(summary["optimal_latent_dim"])
