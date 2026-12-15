"""Shared feature alignment, clustering and grouped evaluation routines."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    completeness_score,
    f1_score,
    homogeneity_score,
    normalized_mutual_info_score,
    recall_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from vietbuddha.ontology import LEAF_LABEL_NAMES as LABEL_NAMES


PREPROCESSING = ("raw", "l2", "l2_pca50")
ALGORITHMS = ("kmeans", "agglomerative_cosine", "gmm")
MODEL_DISPLAY = {
    "openai_clip_vit_b32": "CLIP ViT-B/32",
    "siglip_base_patch16_224": "SigLIP Base",
    "dinov2_base": "DINOv2 Base",
    "resnet50_imagenet1k_v2": "ResNet-50",
}


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def align_features(
    manifest_path: Path,
    stores: dict[str, tuple[dict[str, np.ndarray], str]],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Intersect candidate caches by path and restore the original manifest order."""
    if not stores:
        raise FileNotFoundError("No consolidated feature caches were found")
    common: set[str] | None = None
    for name, (data, key) in stores.items():
        paths = set(data["filepath"].astype(str))
        if len(paths) != len(data["filepath"]) or len(paths) != len(data[key]):
            raise ValueError(f"Expected one feature row per unique filepath in {name}")
        common = paths if common is None else common & paths
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["filepath"].isin(common)].sort_values("source_index")
    if manifest.empty:
        raise ValueError("No manifest image is present in every selected cache")
    if not manifest["filepath"].is_unique:
        raise ValueError("The evaluation manifest contains duplicate filepaths")
    ordered_paths = manifest["filepath"].astype(str).tolist()
    matrices = {}
    for name, (data, key) in stores.items():
        index = {path: i for i, path in enumerate(data["filepath"].astype(str))}
        order = [index[path] for path in ordered_paths]
        matrices[name] = data[key][order].astype(np.float32, copy=False)
    return manifest.reset_index(drop=True), matrices


def load_common_features(
    feature_root: Path, model_names: list[str]
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    stores = {
        name: (load_npz(feature_root / name / "features.npz"), "features")
        for name in model_names
    }
    return align_features(feature_root / "manifest.csv", stores)


def transform_features(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "raw":
        return x
    normalized = Normalizer().fit_transform(x)
    if mode == "l2":
        return normalized
    if mode == "l2_pca50":
        n_components = min(50, normalized.shape[1], normalized.shape[0] - 1)
        return PCA(n_components=n_components, whiten=False, random_state=42).fit_transform(normalized)
    raise ValueError(mode)


def cluster_labels(x: np.ndarray, algorithm: str, k: int, seed: int = 42) -> np.ndarray:
    if algorithm == "kmeans":
        return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
    if algorithm == "agglomerative_cosine":
        return AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(x)
    if algorithm == "gmm":
        return GaussianMixture(n_components=k, covariance_type="diag", n_init=5, random_state=seed).fit_predict(x)
    raise ValueError(algorithm)


def cluster_metrics(y: np.ndarray, predicted: np.ndarray, x: np.ndarray) -> dict:
    return {
        "ari": adjusted_rand_score(y, predicted),
        "nmi": normalized_mutual_info_score(y, predicted),
        "homogeneity": homogeneity_score(y, predicted),
        "completeness": completeness_score(y, predicted),
        "silhouette": silhouette_score(x, predicted) if len(np.unique(predicted)) > 1 else np.nan,
    }


def clustering_grid(
    raw: np.ndarray, targets: dict[int, tuple[str, np.ndarray]]
) -> Iterator[dict]:
    """Fit each configuration once per cut. Labels are used only to score the partition."""
    for preprocessing in PREPROCESSING:
        features = transform_features(raw, preprocessing)
        for algorithm in ALGORITHMS:
            for k, (definition, target) in targets.items():
                predicted = cluster_labels(features, algorithm, k)
                yield {
                    "preprocessing": preprocessing,
                    "algorithm": algorithm,
                    "k": k,
                    "target_definition": definition,
                    **cluster_metrics(target, predicted, features),
                }


def align_clusters(y_true: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Maximize one-to-one agreement for diagnostics on the same sample."""
    true_ids = np.sort(np.unique(y_true))
    cluster_ids = np.sort(np.unique(clusters))
    if len(true_ids) != len(cluster_ids):
        raise ValueError(
            f"One-to-one alignment requires equal cardinality: {len(true_ids)} != {len(cluster_ids)}"
        )
    counts = np.asarray(
        [[np.sum((y_true == label) & (clusters == cluster)) for cluster in cluster_ids]
         for label in true_ids]
    )
    rows, columns = linear_sum_assignment(-counts)
    mapping = {cluster_ids[column]: true_ids[row] for row, column in zip(rows, columns)}
    return np.asarray([mapping[value] for value in clusters], dtype=np.int64)


def evaluation_splits(
    y: np.ndarray, groups: np.ndarray
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Use the same folds across the classification search and its diagnostics."""
    return {
        "stratified_3fold": list(StratifiedKFold(3, shuffle=True, random_state=42).split(y, y)),
        "leave_one_temple_out": list(LeaveOneGroupOut().split(y, y, groups)),
    }


def temple_resamples(
    temples: np.ndarray, rng: np.random.Generator, repetitions: int
) -> Iterator[np.ndarray]:
    """Draw whole temples with replacement, preserving all images per draw."""
    unique = np.unique(temples)
    members = {temple: np.flatnonzero(temples == temple) for temple in unique}
    for _ in range(repetitions):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        yield np.concatenate([members[temple] for temple in sampled])


def run_grouped_probes(
    matrices: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary, folds, per_class = [], [], []
    logo = LeaveOneGroupOut()
    for model_name, x in matrices.items():
        for classifier in ["balanced_logistic", "cosine_5nn"]:
            true_all, predicted_all = [], []
            for train, test in logo.split(x, y, groups):
                if classifier == "balanced_logistic":
                    estimator = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42),
                    )
                else:
                    estimator = make_pipeline(Normalizer(), KNeighborsClassifier(n_neighbors=5, metric="cosine"))
                estimator.fit(x[train], y[train])
                predicted = estimator.predict(x[test])
                true_all.extend(y[test])
                predicted_all.extend(predicted)
                folds.append(
                    {
                        "encoder": model_name,
                        "classifier": classifier,
                        "held_out_temple": str(groups[test][0]),
                        "n_test": len(test),
                        "accuracy": accuracy_score(y[test], predicted),
                        "balanced_accuracy": balanced_accuracy_score(y[test], predicted),
                        "macro_f1": f1_score(y[test], predicted, average="macro", zero_division=0),
                    }
                )
            summary.append(
                {
                    "encoder": model_name,
                    "classifier": classifier,
                    "accuracy": accuracy_score(true_all, predicted_all),
                    "balanced_accuracy": balanced_accuracy_score(true_all, predicted_all),
                    "macro_f1": f1_score(true_all, predicted_all, average="macro", zero_division=0),
                }
            )
            recalls = recall_score(
                true_all, predicted_all, labels=list(LABEL_NAMES), average=None, zero_division=0
            )
            per_class.extend(
                {
                    "encoder": model_name,
                    "classifier": classifier,
                    "label": label,
                    "label_name": LABEL_NAMES[label],
                    "recall": recall,
                }
                for label, recall in zip(LABEL_NAMES, recalls)
            )
    return pd.DataFrame(summary), pd.DataFrame(folds), pd.DataFrame(per_class)
