"""Cache-only role-weighted view fusion for the BUDDA detail benchmark.

This is an exploratory extension, not a confirmatory estimate: ontology labels
select the view weights, token descriptor, and PCA dimension.  It preserves all
per-view DINOv2 features and saves the full search grid for later nested or
preregistered validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from vietbuddha import ROOT
from vietbuddha.benchmarks.common import evaluation_splits
from vietbuddha.ontology import SEMANTIC_PARENT_MAP, map_leaf_labels


DESCRIPTORS = ("cls", "cls_patchmean", "last4_cls_patchmean")
PCA_DIMS = (25, 50, 75, 100, 150)


def load_inputs() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    manifest = pd.read_csv(
        ROOT / "outputs" / "detail-feature-benchmark" / "evaluation_manifest.csv",
        encoding="utf-8-sig",
    ).sort_values("source_index").reset_index(drop=True)
    cache_path = (
        ROOT / "encoded_features_detail" / "dinov2_base_detail518" / "features_detail.npz"
    )
    with np.load(cache_path, allow_pickle=False) as data:
        lookup = {path: index for index, path in enumerate(data["filepath"].astype(str))}
        order = [lookup[path] for path in manifest["filepath"].astype(str)]
        views = {
            descriptor: data[f"{descriptor}__view_features"][order].astype(np.float32)
            for descriptor in DESCRIPTORS
        }
    return manifest, views


def view_weights(global_weight: float, center_fraction: float) -> np.ndarray:
    remaining = 1.0 - global_weight
    center_weight = remaining * center_fraction
    corner_weight = (remaining - center_weight) / 4.0
    return np.asarray(
        [global_weight, center_weight, corner_weight, corner_weight, corner_weight, corner_weight],
        dtype=np.float32,
    )


def saved_view_weights(setup: dict | pd.Series) -> np.ndarray:
    """Restore the exact global, center and four corner coefficients from one grid row."""
    return np.asarray(
        [setup["global_weight"], setup["center_weight"], *([setup["corner_weight_each"]] * 4)],
        dtype=np.float32,
    )


def project(raw: np.ndarray, pca_dim: int) -> np.ndarray:
    normalized = Normalizer().fit_transform(raw)
    return PCA(n_components=pca_dim, random_state=42).fit_transform(normalized)


def cluster_projected(transformed: np.ndarray, k: int) -> np.ndarray:
    return AgglomerativeClustering(
        n_clusters=k, metric="cosine", linkage="average"
    ).fit_predict(transformed)


def cluster(raw: np.ndarray, pca_dim: int, k: int) -> np.ndarray:
    return cluster_projected(project(raw, pca_dim), k)


def search_clustering(
    manifest: pd.DataFrame, views: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, dict[int, pd.Series]]:
    y10 = manifest["label"].to_numpy(np.int64)
    y4 = map_leaf_labels(y10, SEMANTIC_PARENT_MAP)
    rows = []
    for descriptor, matrix in views.items():
        for global_weight in np.arange(0.0, 0.81, 0.1):
            for center_fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                weights = view_weights(float(global_weight), center_fraction)
                raw = np.einsum("v,nvd->nd", weights, matrix)
                for pca_dim in PCA_DIMS:
                    projected = project(raw, pca_dim)
                    for k, target in ((4, y4), (10, y10)):
                        prediction = cluster_projected(projected, k)
                        rows.append(
                            {
                                "descriptor": descriptor,
                                "pca_dim": pca_dim,
                                "k": k,
                                "target_definition": (
                                    "semantic_parent4" if k == 4 else "expert_leaf_10"
                                ),
                                "global_weight": weights[0],
                                "center_weight": weights[1],
                                "corner_weight_each": weights[2],
                                "ari": adjusted_rand_score(target, prediction),
                                "nmi": normalized_mutual_info_score(target, prediction),
                            }
                        )
    grid = pd.DataFrame(rows)
    best = {
        k: grid.loc[grid.loc[grid["k"].eq(k), "ari"].idxmax()].copy() for k in (4, 10)
    }
    return grid, best


def save_best_assignments(
    output_dir: Path,
    manifest: pd.DataFrame,
    views: dict[str, np.ndarray],
    best: dict[int, pd.Series],
) -> None:
    y10 = manifest["label"].to_numpy(np.int64)
    y4 = map_leaf_labels(y10, SEMANTIC_PARENT_MAP)
    summary = {}
    for k, row in best.items():
        weights = saved_view_weights(row)
        raw = np.einsum("v,nvd->nd", weights, views[str(row["descriptor"])])
        prediction = cluster(raw, int(row["pca_dim"]), k)
        frame = manifest[
            ["source_index", "filepath", "resolved_path", "temple", "label"]
        ].copy()
        frame["target_label"] = y4 if k == 4 else y10
        frame["cluster"] = prediction
        frame.to_csv(output_dir / f"best_k{k}_assignments.csv", index=False, encoding="utf-8-sig")
        summary[str(k)] = {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in row.to_dict().items()
        }
    (output_dir / "best_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def classification_diagnostic(
    manifest: pd.DataFrame, views: dict[str, np.ndarray]
) -> pd.DataFrame:
    y = manifest["label"].to_numpy(np.int64)
    groups = manifest["temple"].astype(str).to_numpy()
    uniform = np.full(6, 1.0 / 6.0, dtype=np.float32)
    role_weighted = np.asarray([0.6, 0.1, 0.075, 0.075, 0.075, 0.075], dtype=np.float32)
    matrices = {
        "current uniform cls+patch": np.einsum(
            "v,nvd->nd", uniform, views["cls_patchmean"]
        ),
        "fixed role-weighted last4+patch": np.einsum(
            "v,nvd->nd", role_weighted, views["last4_cls_patchmean"]
        ),
    }
    protocols = evaluation_splits(y, groups)
    rows = []
    for representation, matrix in matrices.items():
        for protocol, splits in protocols.items():
            prediction = np.empty_like(y)
            for train, test in splits:
                estimator = make_pipeline(
                    Normalizer(),
                    LinearSVC(
                        C=1.0,
                        class_weight="balanced",
                        dual="auto",
                        random_state=42,
                    ),
                )
                estimator.fit(matrix[train], y[train])
                prediction[test] = estimator.predict(matrix[test])
            rows.append(
                {
                    "representation": representation,
                    "protocol": protocol,
                    "accuracy": accuracy_score(y, prediction),
                    "balanced_accuracy": balanced_accuracy_score(y, prediction),
                    "macro_f1": f1_score(y, prediction, average="macro", zero_division=0),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "role-weight-fusion"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest, views = load_inputs()
    grid, best = search_clustering(manifest, views)
    grid.to_csv(args.output_dir / "clustering_grid.csv", index=False)
    save_best_assignments(args.output_dir, manifest, views, best)
    classification_diagnostic(manifest, views).to_csv(
        args.output_dir / "classification_diagnostic.csv", index=False
    )
    print((args.output_dir / "best_summary.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
