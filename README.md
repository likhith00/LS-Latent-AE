# General Latent-Dimension Benchmark Codebase

This is a generalized version of the TabNet notebook/codebase.

The core idea is now model-agnostic:

```text
load dataset
→ train model at latent_dim d
→ extract latent embeddings
→ compute labelled/unlabelled metrics
→ recursively search for optimal latent_dim
→ save reports
```

TabNet is now only one plugin. You can later add more models such as:

```text
ConvAE
VAE
Transformer autoencoder
LSTM/TCN time-series autoencoder
Graph autoencoder
Audio spectrogram autoencoder
Text embedding compression autoencoder
```

## Folder structure

```text
general_latent_codebase/
  README.md
  requirements.txt
  configs/
    pca_iris.json
    mlp_processed_example.json
  examples/
    run_pca_iris.py
  latent_benchmark/
    config.py
    cli.py
    main.py
    experiment.py
    metrics.py
    scoring.py
    search.py
    reporting.py
    utils.py
    data/
      base.py
      loaders.py
      registry.py
    models/
      base.py
      registry.py
      pca_model.py
      mlp_autoencoder.py
      tabnet_model.py
      template_model.py
```

## Run a quick test with PCA on Iris

```bash
pip install -r requirements.txt

python -m latent_benchmark.main \
  --dataset-source sklearn_iris \
  --model pca \
  --output-dir outputs/pca_iris \
  --initial-dims 1,2,3,4 \
  --seeds 0 \
  --max-recursion-depth 1
```

## Run MLP autoencoder on a processed dataset

First preprocess your downloaded dataset using your preprocessing script, so you have:

```text
datasets/tabular/labelled/wine/processed/
  X.npy
  y.npy
  processed_metadata.json
```

Then run:

```bash
python -m latent_benchmark.main \
  --dataset-source processed \
  --processed-dir datasets/tabular/labelled/wine/processed \
  --dataset-name Wine \
  --model mlp_autoencoder \
  --output-dir outputs/mlp_wine \
  --initial-dims 1,2,4,8,16,32 \
  --seeds 0,1,2 \
  --max-epochs 50 \
  --patience 10 \
  --batch-size 128 \
  --learning-rate 0.001
```

## Run TabNet

```bash
python -m latent_benchmark.main \
  --dataset-source processed \
  --processed-dir datasets/tabular/labelled/wine/processed \
  --dataset-name Wine \
  --model tabnet \
  --output-dir outputs/tabnet_wine \
  --initial-dims 1,2,4,8,16,32 \
  --seeds 0,1,2 \
  --max-epochs 100 \
  --patience 15 \
  --batch-size 32 \
  --virtual-batch-size 16 \
  --n-steps 3 \
  --device cpu
```

## Run from JSON config

```bash
python -m latent_benchmark.main --config configs/pca_iris.json
```

## How to add a new model later

Create a file:

```text
latent_benchmark/models/my_model.py
```

Use this structure:

```python
from latent_benchmark.models.base import BaseLatentModel

class MyModel(BaseLatentModel):
    def fit(self, X_train, X_test=None, y_train=None, y_test=None):
        # train model
        return self

    def transform(self, X):
        # return latent embeddings, shape [n_samples, latent_dim]
        return Z

    def reconstruction_error(self, X):
        return error
```

Then register it in:

```text
latent_benchmark/models/registry.py
```

```python
from .my_model import MyModel

MODEL_REGISTRY = {
    ...
    "my_model": MyModel,
}
```

Then run:

```bash
python -m latent_benchmark.main --model my_model ...
```

## How to add a new dataset loader later

Create a loader class in:

```text
latent_benchmark/data/loaders.py
```

It should return `DatasetBundle`:

```python
DatasetBundle(
    X_train=X_train,
    X_test=X_test,
    y_train=y_train_or_None,
    y_test=y_test_or_None,
    info={
        "dataset": "Dataset name",
        "input_dim": X.shape[1],
        "sample_count": X.shape[0],
        "class_count": number_or_None,
    },
)
```

Then add it to:

```text
latent_benchmark/data/registry.py
```

## Output

Each run creates:

```text
outputs/<run_name>/
  experiment_config.json
  embeddings/
  results/
    recursive_search_final_raw_seed_results.csv
    recursive_search_final_aggregated_results.csv
    recursive_search_final_scored_results.csv
    recursive_search_final_history.csv
    raw_results.csv
    aggregated_results.csv
    scored_results.csv
    search_history.csv
    summary.json
```

## Notes

- For labelled datasets, the framework computes ARI, NMI, probing F1, AUROC, DCI-style proxy, and robustness.
- For unlabelled datasets, labelled metrics become NaN, but the framework still computes reconstruction, silhouette, Davies-Bouldin, Calinski-Harabasz, active units, latent correlation, and neighborhood preservation.
- Raw Kaggle/manual datasets should first be converted into your common processed format using preprocessing scripts.
