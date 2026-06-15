from __future__ import annotations

import numpy as np
import pandas as pd


def _normalize_higher_better(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    min_v, max_v = s.min(), s.max()
    if np.isclose(max_v, min_v):
        return pd.Series(np.ones(len(s)), index=s.index)
    return (s - min_v) / (max_v - min_v)


def _normalize_lower_better(series: pd.Series) -> pd.Series:
    return 1.0 - _normalize_higher_better(series)


def aggregate_seed_results(raw_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["dataset", "model_name", "latent_dim"]

    numeric_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in {"seed"}]

    agg = raw_df.groupby(group_cols, as_index=False)[numeric_cols].mean()

    std_cols = ["ari", "nmi", "probe_f1", "auroc", "silhouette", "neighborhood_hit", "reconstruction_error"]
    for col in std_cols:
        if col in raw_df.columns:
            std_df = raw_df.groupby(group_cols)[col].std().reset_index().rename(columns={col: f"{col}_std"})
            agg = agg.merge(std_df, on=group_cols, how="left")

    return agg


def add_identifiability_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generic score.

    Labelled datasets benefit from ARI/NMI/AUROC/F1.
    Unlabelled datasets still work through silhouette, neighborhood preservation,
    active units, and reconstruction error.
    """
    out = df.copy()

    components = []

    for col in ["ari", "nmi", "auroc", "probe_f1", "silhouette", "neighborhood_hit"]:
        if col in out.columns:
            components.append(_normalize_higher_better(out[col]))

    if "davies_bouldin" in out.columns:
        components.append(_normalize_lower_better(out["davies_bouldin"]))

    if "reconstruction_error" in out.columns:
        components.append(_normalize_lower_better(out["reconstruction_error"]))

    if "active_units" in out.columns:
        components.append(_normalize_higher_better(out["active_units"]))

    if not components:
        out["identifiability_score"] = 0.0
    else:
        stacked = pd.concat(components, axis=1)
        out["identifiability_score"] = stacked.mean(axis=1).fillna(0.0)

    return out
