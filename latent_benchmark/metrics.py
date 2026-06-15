from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors


def _nan_metrics(names: list[str]) -> dict[str, float]:
    return {name: float("nan") for name in names}


def class_identifiability_metrics(Z: np.ndarray, y_true: np.ndarray | None, n_clusters: int | None, seed: int) -> dict:
    if y_true is None or n_clusters is None or n_clusters < 2:
        return {"ari": float("nan"), "nmi": float("nan"), "cluster_labels": None}

    n_clusters = min(int(n_clusters), len(Z))
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
    cluster_labels = kmeans.fit_predict(Z)

    return {
        "ari": float(adjusted_rand_score(y_true, cluster_labels)),
        "nmi": float(normalized_mutual_info_score(y_true, cluster_labels)),
        "cluster_labels": cluster_labels,
    }


def clusterability_metrics(Z: np.ndarray, cluster_labels: np.ndarray | None = None, n_clusters: int | None = None, seed: int = 42) -> dict:
    if cluster_labels is None:
        if n_clusters is None:
            n_clusters = min(10, max(2, int(np.sqrt(len(Z)))))
        n_clusters = min(int(n_clusters), len(Z))
        if n_clusters < 2:
            return _nan_metrics(["silhouette", "davies_bouldin", "calinski_harabasz"])
        cluster_labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20).fit_predict(Z)

    if len(np.unique(cluster_labels)) < 2 or len(Z) <= len(np.unique(cluster_labels)):
        return _nan_metrics(["silhouette", "davies_bouldin", "calinski_harabasz"])

    return {
        "silhouette": float(silhouette_score(Z, cluster_labels)),
        "davies_bouldin": float(davies_bouldin_score(Z, cluster_labels)),
        "calinski_harabasz": float(calinski_harabasz_score(Z, cluster_labels)),
    }


def probing_metrics(Z_train: np.ndarray, y_train: np.ndarray | None, Z_test: np.ndarray, y_test: np.ndarray | None) -> dict:
    names = ["probe_accuracy", "probe_balanced_accuracy", "probe_f1", "auroc"]
    if y_train is None or y_test is None or len(np.unique(y_train)) < 2:
        return _nan_metrics(names)

    try:
        clf = LogisticRegression(max_iter=5000)
        clf.fit(Z_train, y_train)

        y_pred = clf.predict(Z_test)
        y_proba = clf.predict_proba(Z_test)

        if len(np.unique(y_test)) == 2:
            auroc = roc_auc_score(y_test, y_proba[:, 1])
        else:
            auroc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")

        return {
            "probe_accuracy": float(accuracy_score(y_test, y_pred)),
            "probe_balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            "probe_f1": float(f1_score(y_test, y_pred, average="macro")),
            "auroc": float(auroc),
        }
    except Exception:
        return _nan_metrics(names)


def disentanglement_metrics(Z: np.ndarray, y_factor: np.ndarray | None, seed: int) -> dict:
    if y_factor is None or len(np.unique(y_factor)) < 2:
        return {"dci_disentanglement": float("nan"), "dci_importance_sum": float("nan")}

    try:
        clf = RandomForestClassifier(n_estimators=200, random_state=seed)
        clf.fit(Z, y_factor)

        importance = clf.feature_importances_
        if importance.sum() == 0:
            disentanglement = 0.0
        else:
            p = importance / importance.sum()
            entropy = -np.sum(p * np.log(p + 1e-12))
            max_entropy = np.log(len(p)) if len(p) > 1 else 1.0
            disentanglement = 1.0 - entropy / max_entropy

        return {
            "dci_disentanglement": float(disentanglement),
            "dci_importance_sum": float(importance.sum()),
        }
    except Exception:
        return {"dci_disentanglement": float("nan"), "dci_importance_sum": float("nan")}


def expressiveness_metrics(Z: np.ndarray, input_dim: int) -> dict:
    variances = np.var(Z, axis=0)
    active_units = int(np.sum(variances > 1e-5))

    latent_dim = Z.shape[1]
    latent_to_input_ratio = latent_dim / max(1, input_dim)

    if latent_dim <= 1:
        mean_abs_corr = 0.0
    else:
        corr = np.corrcoef(Z, rowvar=False)
        corr = np.nan_to_num(corr)
        upper = corr[np.triu_indices_from(corr, k=1)]
        mean_abs_corr = float(np.mean(np.abs(upper))) if upper.size else 0.0

    return {
        "effective_embedding_dim": int(latent_dim),
        "active_units": active_units,
        "latent_to_input_ratio": float(latent_to_input_ratio),
        "mean_abs_latent_corr": mean_abs_corr,
    }


def neighborhood_preservation_metrics(X_original: np.ndarray, Z_latent: np.ndarray, k: int = 5) -> dict:
    n_samples = X_original.shape[0]
    k = min(k, n_samples - 1)

    if k <= 0:
        return {"neighborhood_hit": float("nan")}

    try:
        nbrs_x = NearestNeighbors(n_neighbors=k + 1).fit(X_original)
        nbrs_z = NearestNeighbors(n_neighbors=k + 1).fit(Z_latent)

        original_neighbors = nbrs_x.kneighbors(X_original, return_distance=False)[:, 1:]
        latent_neighbors = nbrs_z.kneighbors(Z_latent, return_distance=False)[:, 1:]

        overlaps = []
        for i in range(n_samples):
            overlap = len(set(original_neighbors[i]).intersection(set(latent_neighbors[i])))
            overlaps.append(overlap / k)

        return {"neighborhood_hit": float(np.mean(overlaps))}
    except Exception:
        return {"neighborhood_hit": float("nan")}


def robustness_metrics(
    Z_train: np.ndarray,
    y_train: np.ndarray | None,
    Z_test: np.ndarray,
    y_test: np.ndarray | None,
    noise_std: float = 0.05,
    seed: int = 42,
) -> dict:
    if y_train is None or y_test is None:
        return {
            "robust_auroc_clean": float("nan"),
            "robust_auroc_noisy": float("nan"),
            "robust_auroc_drop": float("nan"),
        }

    rng = np.random.default_rng(seed)
    Z_test_noisy = Z_test + rng.normal(loc=0.0, scale=noise_std, size=Z_test.shape)

    clean_probe = probing_metrics(Z_train, y_train, Z_test, y_test)
    noisy_probe = probing_metrics(Z_train, y_train, Z_test_noisy, y_test)

    auroc_clean = clean_probe["auroc"]
    auroc_noisy = noisy_probe["auroc"]

    return {
        "robust_auroc_clean": float(auroc_clean),
        "robust_auroc_noisy": float(auroc_noisy),
        "robust_auroc_drop": float(auroc_clean - auroc_noisy) if np.isfinite(auroc_clean) and np.isfinite(auroc_noisy) else float("nan"),
    }


def compute_all_metrics(
    X_train: np.ndarray,
    X_test: np.ndarray,
    Z_train: np.ndarray,
    Z_test: np.ndarray,
    y_train: np.ndarray | None,
    y_test: np.ndarray | None,
    input_dim: int,
    class_count: int | None,
    seed: int,
    neighborhood_k: int,
    noise_std: float,
) -> dict:
    class_metrics = class_identifiability_metrics(Z_test, y_test, class_count, seed)
    cluster_labels = class_metrics.pop("cluster_labels")

    metrics = {}
    metrics.update(class_metrics)
    metrics.update(clusterability_metrics(Z_test, cluster_labels=cluster_labels, n_clusters=class_count, seed=seed))
    metrics.update(probing_metrics(Z_train, y_train, Z_test, y_test))
    metrics.update(disentanglement_metrics(Z_test, y_test, seed))
    metrics.update(expressiveness_metrics(Z_test, input_dim=input_dim))
    metrics.update(neighborhood_preservation_metrics(X_test, Z_test, k=neighborhood_k))
    metrics.update(robustness_metrics(Z_train, y_train, Z_test, y_test, noise_std=noise_std, seed=seed))
    return metrics
