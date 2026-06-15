from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .scoring import add_identifiability_score, aggregate_seed_results


def generate_recursive_level_dims(left_dim: int, right_dim: int, best_dim: int, max_dims_per_level: int = 10) -> list[int]:
    left_dim = int(left_dim)
    right_dim = int(right_dim)
    best_dim = int(best_dim)

    if left_dim > right_dim:
        left_dim, right_dim = right_dim, left_dim

    full_interval = list(range(left_dim, right_dim + 1))
    if len(full_interval) <= max_dims_per_level:
        return full_interval

    anchors = {left_dim, best_dim, right_dim}
    dense_candidates = np.linspace(left_dim, right_dim, num=max(3 * max_dims_per_level, max_dims_per_level), dtype=int).tolist()
    candidate_pool = sorted(set(dense_candidates + list(anchors)))
    non_anchor_candidates = [d for d in candidate_pool if d not in anchors]
    non_anchor_candidates = sorted(non_anchor_candidates, key=lambda x: abs(x - best_dim))

    selected = set(anchors)
    for d in non_anchor_candidates:
        if len(selected) >= max_dims_per_level:
            break
        selected.add(d)

    return sorted(selected)


def get_neighbor_interval(tested_dims: set[int] | list[int], best_dim: int) -> tuple[int, int]:
    tested_dims = sorted(set(int(d) for d in tested_dims))
    best_dim = int(best_dim)

    if best_dim not in tested_dims:
        raise ValueError(f"best_dim={best_dim} is not present in tested_dims.")

    best_idx = tested_dims.index(best_dim)
    left_dim = tested_dims[max(0, best_idx - 1)]
    right_dim = tested_dims[min(len(tested_dims) - 1, best_idx + 1)]

    return left_dim, right_dim


def save_search_state(raw_results: list[dict], history: list[dict], results_dir: str | Path, prefix: str):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.DataFrame(raw_results)
    if len(raw_df) == 0:
        return None, None, None

    agg_df = aggregate_seed_results(raw_df)
    scored_df = add_identifiability_score(agg_df)

    raw_df.to_csv(results_dir / f"{prefix}_raw_seed_results.csv", index=False)
    agg_df.to_csv(results_dir / f"{prefix}_aggregated_results.csv", index=False)
    scored_df.to_csv(results_dir / f"{prefix}_scored_results.csv", index=False)
    pd.DataFrame(history).to_csv(results_dir / f"{prefix}_history.csv", index=False)

    return raw_df, agg_df, scored_df


def recursive_dimension_search(
    evaluator,
    initial_dims: list[int],
    seeds: list[int],
    results_dir: str | Path,
    max_depth: int = 2,
    max_dims_per_level: int = 10,
    min_interval_size: int = 2,
    score_column: str = "identifiability_score",
):
    initial_dims = sorted(set(int(d) for d in initial_dims))

    if len(initial_dims) > max_dims_per_level:
        raise ValueError(
            f"Initial level has {len(initial_dims)} dimensions, but max_dims_per_level={max_dims_per_level}."
        )

    all_raw_results = []
    evaluated_dims = set()
    search_history = []
    current_dims = initial_dims

    for level in range(max_depth + 1):
        current_dims = sorted(set(int(d) for d in current_dims))

        print("=" * 70)
        print(f"Recursive search level {level}")
        print("Candidate dimensions:", current_dims)
        print("=" * 70)

        level_new_dims = []

        for d in current_dims:
            if d in evaluated_dims:
                print(f"Skipping latent_dim={d}; already evaluated.")
                continue

            level_new_dims.append(d)
            for seed in seeds:
                result = evaluator(latent_dim=d, phase=f"recursive_level_{level}", seed=seed)
                result["recursion_level"] = level
                all_raw_results.append(result)

            evaluated_dims.add(d)

        raw_df, agg_df, scored_df = save_search_state(
            all_raw_results,
            search_history,
            results_dir,
            prefix="recursive_search_running",
        )

        best_row = scored_df.sort_values(by=[score_column, "latent_dim"], ascending=[False, True]).iloc[0]
        best_dim = int(best_row["latent_dim"])
        best_score = float(best_row[score_column])

        left_dim, right_dim = get_neighbor_interval(evaluated_dims, best_dim)
        interval_size = int(right_dim - left_dim)

        history_row = {
            "level": level,
            "candidate_dims": json.dumps(current_dims),
            "new_dims_evaluated": json.dumps(level_new_dims),
            "best_dim_so_far": best_dim,
            "best_score_so_far": best_score,
            "left_dim": int(left_dim),
            "right_dim": int(right_dim),
            "interval_size": interval_size,
            "evaluated_dims_so_far": json.dumps(sorted(evaluated_dims)),
        }
        search_history.append(history_row)

        raw_df, agg_df, scored_df = save_search_state(
            all_raw_results,
            search_history,
            results_dir,
            prefix="recursive_search_running",
        )

        print("Best dimension so far:", best_dim)
        print("Best score so far:", best_score)
        print("Next interval:", left_dim, "to", right_dim)

        if level >= max_depth:
            print("Stopping: maximum recursion depth reached.")
            break

        if interval_size <= min_interval_size:
            print("Stopping: interval is already small enough.")
            break

        next_dims = generate_recursive_level_dims(left_dim, right_dim, best_dim, max_dims_per_level)
        next_dims_to_train = sorted(set(next_dims) - evaluated_dims)

        if len(next_dims_to_train) == 0:
            print("Stopping: no new dimensions to evaluate.")
            break

        current_dims = next_dims_to_train

    final_raw_df, final_agg_df, final_scored_df = save_search_state(
        all_raw_results,
        search_history,
        results_dir,
        prefix="recursive_search_final",
    )

    return final_raw_df, final_agg_df, final_scored_df, pd.DataFrame(search_history)
