from __future__ import annotations

from .loaders import (
    ProcessedNpyDatasetLoader,
    SklearnDatasetLoader,
    TFDSImageDatasetLoader,
    HFTextDatasetLoader,
)

TFDS_IMAGE_DATASETS = {
    "mnist": {
        "tfds_name": "mnist",
        "dataset_name": "MNIST",
        "image_size": (32, 32),
        "grayscale": True,
    },
    "fashion_mnist": {
        "tfds_name": "fashion_mnist",
        "dataset_name": "Fashion-MNIST",
        "image_size": (32, 32),
        "grayscale": True,
    },
    "cifar10": {
        "tfds_name": "cifar10",
        "dataset_name": "CIFAR-10",
        "image_size": (32, 32),
        "grayscale": False,
    },
    "cifar100": {
        "tfds_name": "cifar100",
        "dataset_name": "CIFAR-100",
        "image_size": (32, 32),
        "grayscale": False,
    },
    "svhn": {
        "tfds_name": "svhn_cropped",
        "dataset_name": "SVHN",
        "image_size": (32, 32),
        "grayscale": False,
    },
    "kmnist": {
        "tfds_name": "kmnist",
        "dataset_name": "KMNIST",
        "image_size": (32, 32),
        "grayscale": True,
    },
    "emnist": {
        "tfds_name": "emnist",
        "dataset_name": "EMNIST",
        "image_size": (32, 32),
        "grayscale": True,
    },
    "stl10": {
        "tfds_name": "stl10",
        "dataset_name": "STL-10",
        "image_size": (96, 96),
        "grayscale": False,
    },
    "stl10_unlabelled": {
        "tfds_name": "stl10",
        "dataset_name": "STL-10 Unlabelled",
        "image_size": (96, 96),
        "split": "unlabelled",
        "grayscale": False,
    },
    "oxford_flowers102": {
        "tfds_name": "oxford_flowers102",
        "dataset_name": "Oxford Flowers 102",
        "image_size": (128, 128),
        "grayscale": False,
    },
    "caltech101": {
        "tfds_name": "caltech101",
        "dataset_name": "Caltech-101",
        "image_size": (128, 128),
        "grayscale": False,
    },
    "eurosat": {
        "tfds_name": "eurosat",
        "dataset_name": "EuroSAT",
        "image_size": (64, 64),
        "grayscale": False,
    },
    "malaria": {
        "tfds_name": "malaria",
        "dataset_name": "Malaria Cell Images",
        "image_size": (64, 64),
        "grayscale": False,
    },
    "cats_vs_dogs": {
        "tfds_name": "cats_vs_dogs",
        "dataset_name": "Cats vs Dogs",
        "image_size": (128, 128),
        "grayscale": False,
    },
    "celeba": {
        "tfds_name": "celeb_a",
        "dataset_name": "CelebA",
        "image_size": (128, 128),
        "grayscale": False,
    },
    "food101": {
        "tfds_name": "food101",
        "dataset_name": "Food-101",
        "image_size": (128, 128),
        "grayscale": False,
    },
    "patch_camelyon": {
        "tfds_name": "patch_camelyon",
        "dataset_name": "PatchCamelyon",
        "image_size": (96, 96),
        "grayscale": False,
    },
}

HF_TEXT_DATASETS = {
    "ag_news": {
        "hf_name": "SetFit/ag_news",
        "dataset_name": "AG News",
        "text_columns": ["text"],
        "label_column": "label",
    },
    "imdb": {
        "hf_name": "imdb",
        "dataset_name": "IMDb Reviews",
        "text_columns": ["text"],
        "label_column": "label",
    },
    "sst2": {
        "hf_name": "glue",
        "hf_config": "sst2",
        "dataset_name": "SST-2",
        "text_columns": ["sentence"],
        "label_column": "label",
    },
    "dbpedia14": {
        "hf_name": "dbpedia_14",
        "dataset_name": "DBpedia 14",
        "text_columns": ["title", "content"],
        "label_column": "label",
    },
    "yahoo_answers_topics": {
        "hf_name": "yahoo_answers_topics",
        "dataset_name": "Yahoo Answers Topics",
        "text_columns": ["question_title", "question_content", "best_answer"],
        "label_column": "topic",
    },
    "yelp_review_full": {
        "hf_name": "yelp_review_full",
        "dataset_name": "Yelp Review Full",
        "text_columns": ["text"],
        "label_column": "label",
    },
    "amazon_reviews": {
        "hf_name": "amazon_reviews_multi",
        "hf_config": "en",
        "dataset_name": "Amazon Reviews",
        "text_columns": ["review_title", "review_body"],
        "label_column": "stars",
    },
    "wikitext2": {
        "hf_name": "wikitext",
        "hf_config": "wikitext-2-raw-v1",
        "dataset_name": "WikiText-2",
        "text_columns": ["text"],
        "label_column": None,
    },
    "wikitext103": {
        "hf_name": "wikitext",
        "hf_config": "wikitext-103-raw-v1",
        "dataset_name": "WikiText-103",
        "text_columns": ["text"],
        "label_column": None,
    },
    "wikipedia_sample": {
        "hf_name": "wikimedia/wikipedia",
        "hf_config": "20231101.en",
        "dataset_name": "Wikipedia Dump Sample",
        "text_columns": ["title", "text"],
        "label_column": None,
    },
    "amazon_reviews_unlabelled": {
        "hf_name": "amazon_reviews_multi",
        "hf_config": "en",
        "dataset_name": "Amazon Reviews without labels/ratings",
        "text_columns": ["review_title", "review_body"],
        "label_column": "stars",
        "drop_labels": True,
    },
    "yelp_reviews_unlabelled": {
        "hf_name": "yelp_review_full",
        "dataset_name": "Yelp Reviews without labels/ratings",
        "text_columns": ["text"],
        "label_column": "label",
        "drop_labels": True,
    },
}


def get_dataset_loader(dataset_source: str, **kwargs):
    """
    Dataset registry.

    Add new dataset loaders here later.

    Examples:
        get_dataset_loader("sklearn_iris")
        get_dataset_loader("processed", processed_dir="datasets/tabular/labelled/wine/processed")
    """
    source = dataset_source.lower()

    if source == "processed":
        return ProcessedNpyDatasetLoader(
            processed_dir=kwargs["processed_dir"],
            require_labels=kwargs.get("require_labels", False),
            scale=kwargs.get("scale", False),
        )

    if source.startswith("sklearn_"):
        return SklearnDatasetLoader(
            name=source.replace("sklearn_", ""), scale=kwargs.get("scale", True)
        )

    if source.startswith("tfds_"):
        key = source.replace("tfds_", "")

        if key not in TFDS_IMAGE_DATASETS:
            raise ValueError(
                f"Unknown TFDS image dataset: {key}. "
                f"Available: {sorted(TFDS_IMAGE_DATASETS)}"
            )

        spec = TFDS_IMAGE_DATASETS[key]

        return TFDSImageDatasetLoader(
            tfds_name=spec["tfds_name"],
            dataset_name=spec["dataset_name"],
            image_size=kwargs.get("image_size", spec.get("image_size", (64, 64))),
            split=kwargs.get("split", spec.get("split", "train")),
            max_samples=kwargs.get("max_samples"),
            flatten=kwargs.get("flatten", True),
            normalize=kwargs.get("normalize", True),
            grayscale=kwargs.get("grayscale", spec.get("grayscale", False)),
        )

    if source.startswith("hf_"):
        key = source.replace("hf_", "")

        # aliases
        aliases = {
            "wikipedia_wikitext2": "wikitext2",
            "wikipedia_dump_sample": "wikipedia_sample",
            "wiki_text_2": "wikitext2",
            "wiki_text_103": "wikitext103",
        }

        key = aliases.get(key, key)

        if key not in HF_TEXT_DATASETS:
            raise ValueError(
                f"Unknown Hugging Face text dataset: {key}. "
                f"Available: {sorted(HF_TEXT_DATASETS)}"
            )

        spec = HF_TEXT_DATASETS[key]

        return HFTextDatasetLoader(
            hf_name=spec["hf_name"],
            hf_config=spec.get("hf_config"),
            dataset_name=spec["dataset_name"],
            text_columns=spec["text_columns"],
            label_column=spec.get("label_column"),
            split=kwargs.get("split", spec.get("split", "train")),
            max_samples=kwargs.get("max_samples"),
            drop_labels=kwargs.get("drop_labels", spec.get("drop_labels", False)),
            require_token=kwargs.get("require_hf_token", False),
        )

    raise ValueError(
        f"Unknown dataset_source={dataset_source!r}. "
        "Add it in latent_benchmark/data/registry.py."
    )
