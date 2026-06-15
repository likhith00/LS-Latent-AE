from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json

import pandas as pd

from .config import ExperimentConfig


def save_final_outputs(
    raw_df: pd.DataFrame,
    agg_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    history_df: pd.DataFrame,
    dataset_info: dict,
    config: ExperimentConfig,
) -> dict:
    paths = config.make_output_dirs()
    results_dir = paths["results"]

    raw_df.to_csv(results_dir / "raw_results.csv", index=False)
    agg_df.to_csv(results_dir / "aggregated_results.csv", index=False)
    scored_df.to_csv(results_dir / "scored_results.csv", index=False)
    history_df.to_csv(results_dir / "search_history.csv", index=False)

    optimal_row = scored_df.sort_values(
        by=[config.search.score_column, "latent_dim"],
        ascending=[False, True],
    ).iloc[0]

    summary = {
        "dataset_info": dataset_info,
        "config": asdict(config),
        "optimal_latent_dim": int(optimal_row["latent_dim"]),
        "optimal_score": float(optimal_row[config.search.score_column]),
        "optimal_row": optimal_row.to_dict(),
        "results_dir": str(results_dir),
    }

    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary
