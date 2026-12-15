"""Audit flat and ontology-aware hierarchy evaluation on frozen feature caches.

This script separates three questions that were previously conflated:
1. leaf recovery from a ten-cluster partition;
2. natural recovery of four semantic parents from a flat four-cluster cut;
3. ontology-aware coarsening of the ten-cluster partition after one-to-one leaf
   alignment, which measures whether leaf errors remain inside parent branches.

The hierarchy is used only for external evaluation.  No result from this script
should be described as ontology-guided representation learning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
    recall_score,
)

from benchmark_detail_features import discover_candidates
from benchmark_role_weight_fusion import cluster as role_cluster
from benchmark_role_weight_fusion import load_inputs as load_role_inputs
from ontology import (
    HISTORICAL_GROUP4_MAP,
    LEAF_LABEL_NAMES,
    SEMANTIC_PARENT_MAP,
    SEMANTIC_PARENT_NAMES,
    map_leaf_labels,
)
from run_foundation_benchmark import cluster_labels, transform_features


ROOT = Path(__file__).resolve().parent
SEED = 20260826
BOOTSTRAP_REPETITIONS = 5000


def align_clusters(y_true: np.ndarray, clusters: np.ndarray) -> np.ndarray:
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


def metrics(y_true: np.ndarray, y_pred: np.ndarray, label_ids: list[int]) -> dict[str, float]:
    recalls = recall_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)
    result = {
        "ari": adjusted_rand_score(y_true, y_pred),
        "ami": adjusted_mutual_info_score(y_true, y_pred),
        "nmi": normalized_mutual_info_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0),
    }
    for label, recall in zip(label_ids, recalls):
        result[f"recall_{label}"] = recall
    return result


def configuration_predictions() -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    detail_manifest, matrices, _ = discover_candidates(
        ROOT / "encoded_features", ROOT / "encoded_features_detail"
    )
    role_manifest, role_views = load_role_inputs()
    if not np.array_equal(detail_manifest.source_index, role_manifest.source_index):
        raise ValueError("Detail and role-weight manifests are not aligned")

    records: dict[str, dict[str, object]] = {}
    for selected_for in ("leaf", "parent"):
        source_k = 10 if selected_for == "leaf" else 4
        setup = json.loads(
            (ROOT / "outputs/detail-feature-benchmark" / f"best_k{source_k}_setup.json").read_text()
        )
        transformed = transform_features(matrices[setup["candidate"]], setup["preprocessing"])
        for cut_k in (4, 10):
            key = f"uniform_{selected_for}_selected_k{cut_k}"
            records[key] = {
                "family": "uniform_view",
                "selected_for": selected_for,
                "cut_k": cut_k,
                "configuration": f"{setup['candidate']} | {setup['preprocessing']} | {setup['algorithm']}",
                "cluster": cluster_labels(transformed, setup["algorithm"], cut_k),
            }

    role_summary = json.loads(
        (ROOT / "outputs/role-weight-fusion/best_summary.json").read_text()
    )
    for selected_for in ("leaf", "parent"):
        source_k = 10 if selected_for == "leaf" else 4
        setup = role_summary[str(source_k)]
        weights = np.asarray(
            [
                setup["global_weight"],
                setup["center_weight"],
                setup["corner_weight_each"],
                setup["corner_weight_each"],
                setup["corner_weight_each"],
                setup["corner_weight_each"],
            ],
            dtype=np.float32,
        )
        raw = np.einsum("v,nvd->nd", weights, role_views[setup["descriptor"]])
        for cut_k in (4, 10):
            key = f"role_{selected_for}_selected_k{cut_k}"
            records[key] = {
                "family": "role_weighted",
                "selected_for": selected_for,
                "cut_k": cut_k,
                "configuration": (
                    f"{setup['descriptor']} | PCA-{setup['pca_dim']} | "
                    f"weights={','.join(f'{value:.6f}' for value in weights)} | HAC-cosine"
                ),
                "cluster": role_cluster(raw, int(setup["pca_dim"]), cut_k),
            }
    return detail_manifest, records


def bootstrap_protocols(
    protocol_predictions: dict[str, tuple[np.ndarray, np.ndarray]], temples: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    unique_temples = np.unique(temples)
    replicate_rows = []
    for replicate in range(BOOTSTRAP_REPETITIONS):
        sampled = rng.choice(unique_temples, size=len(unique_temples), replace=True)
        indices = np.concatenate([np.flatnonzero(temples == temple) for temple in sampled])
        for protocol, (y_true, y_pred) in protocol_predictions.items():
            replicate_rows.append(
                {
                    "replicate": replicate,
                    "protocol": protocol,
                    "ari": adjusted_rand_score(y_true[indices], y_pred[indices]),
                    "accuracy": accuracy_score(y_true[indices], y_pred[indices]),
                    "balanced_accuracy": balanced_accuracy_score(y_true[indices], y_pred[indices]),
                }
            )
    replicates = pd.DataFrame(replicate_rows)
    summary_rows = []
    for protocol, frame in replicates.groupby("protocol"):
        row = {"protocol": protocol}
        for metric in ("ari", "accuracy", "balanced_accuracy"):
            lower, upper = frame[metric].quantile([0.025, 0.975])
            row[f"{metric}_ci_low"] = lower
            row[f"{metric}_ci_high"] = upper
        summary_rows.append(row)
    return replicates, pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/hierarchy-consistency"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    manifest, records = configuration_predictions()
    y_leaf = manifest.label.to_numpy(dtype=np.int64)
    y_parent = map_leaf_labels(y_leaf, SEMANTIC_PARENT_MAP)
    y_historical = map_leaf_labels(y_leaf, HISTORICAL_GROUP4_MAP)
    temples = manifest.temple.astype(str).to_numpy()

    mapping_rows = [
        {
            "leaf_id": leaf,
            "leaf_name": LEAF_LABEL_NAMES[leaf],
            "semantic_parent_id": SEMANTIC_PARENT_MAP[leaf],
            "semantic_parent_name": SEMANTIC_PARENT_NAMES[SEMANTIC_PARENT_MAP[leaf]],
            "historical_group4_id": HISTORICAL_GROUP4_MAP[leaf],
        }
        for leaf in sorted(LEAF_LABEL_NAMES)
    ]
    pd.DataFrame(mapping_rows).to_csv(output / "ontology_mapping.csv", index=False)

    metric_rows = []
    image_rows = []
    confusion_rows = []
    protocol_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for configuration_id, record in records.items():
        clusters = np.asarray(record["cluster"])
        if int(record["cut_k"]) == 10:
            predicted_leaf = align_clusters(y_leaf, clusters)
            evaluations = {
                "leaf10": (y_leaf, predicted_leaf, sorted(LEAF_LABEL_NAMES)),
                "coarsened_parent4": (
                    y_parent,
                    map_leaf_labels(predicted_leaf, SEMANTIC_PARENT_MAP),
                    sorted(SEMANTIC_PARENT_NAMES),
                ),
            }
        else:
            predicted_parent = align_clusters(y_parent, clusters)
            evaluations = {
                "flat_parent4": (y_parent, predicted_parent, sorted(SEMANTIC_PARENT_NAMES))
            }

        for evaluation, (truth, prediction, label_ids) in evaluations.items():
            protocol = f"{configuration_id}__{evaluation}"
            row = {
                "protocol": protocol,
                "configuration_id": configuration_id,
                "family": record["family"],
                "selected_for": record["selected_for"],
                "cut_k": record["cut_k"],
                "evaluation": evaluation,
                "target_definition": (
                    "expert_leaf_10" if evaluation == "leaf10" else "semantic_parent4"
                ),
                "configuration": record["configuration"],
                **metrics(truth, prediction, label_ids),
                "ari_historical_group4_same_raw_partition": (
                    adjusted_rand_score(y_historical, clusters)
                    if int(record["cut_k"]) == 4
                    else np.nan
                ),
            }
            if evaluation == "coarsened_parent4":
                leaf_prediction = align_clusters(y_leaf, clusters)
                leaf_error = y_leaf != leaf_prediction
                row["leaf_errors"] = int(leaf_error.sum())
                row["within_parent_fraction_of_leaf_errors"] = float(
                    np.mean(y_parent[leaf_error] == prediction[leaf_error])
                )
            metric_rows.append(row)
            protocol_predictions[protocol] = (truth, prediction)

            for index, source in enumerate(manifest.itertuples(index=False)):
                image_rows.append(
                    {
                        "protocol": protocol,
                        "source_index": source.source_index,
                        "filepath": source.filepath,
                        "temple": source.temple,
                        "leaf_true": int(y_leaf[index]),
                        "parent_true": int(y_parent[index]),
                        "raw_cluster": int(clusters[index]),
                        "evaluation_true": int(truth[index]),
                        "evaluation_prediction": int(prediction[index]),
                        "correct": bool(truth[index] == prediction[index]),
                    }
                )
            table = pd.crosstab(
                pd.Series(truth, name="true_label"),
                pd.Series(prediction, name="predicted_label"),
            )
            totals = table.sum(axis=1)
            for true_label, values in table.iterrows():
                for predicted_label, count in values.items():
                    confusion_rows.append(
                        {
                            "protocol": protocol,
                            "true_label": true_label,
                            "predicted_label": predicted_label,
                            "count": count,
                            "row_share": count / totals[true_label],
                        }
                    )

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(output / "protocol_metrics.csv", index=False)
    pd.DataFrame(image_rows).to_csv(output / "per_image_predictions.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(output / "confusion_long.csv", index=False)

    replicates, intervals = bootstrap_protocols(protocol_predictions, temples)
    replicates.to_csv(output / "temple_bootstrap_replicates.csv.gz", index=False)
    intervals.to_csv(output / "temple_bootstrap_intervals.csv", index=False)
    merged = metrics_frame.merge(intervals, on="protocol", how="left")
    merged.to_csv(output / "protocol_metrics_with_intervals.csv", index=False)

    paired_specs = [
        (
            "role_minus_uniform_flat_parent",
            "role_parent_selected_k4__flat_parent4",
            "uniform_parent_selected_k4__flat_parent4",
        ),
        (
            "role_minus_uniform_coarsened_parent",
            "role_leaf_selected_k10__coarsened_parent4",
            "uniform_leaf_selected_k10__coarsened_parent4",
        ),
        (
            "uniform_coarsened_minus_flat_parent",
            "uniform_leaf_selected_k10__coarsened_parent4",
            "uniform_parent_selected_k4__flat_parent4",
        ),
    ]
    metric_index = metrics_frame.set_index("protocol")
    replicate_index = replicates.set_index(["protocol", "replicate"])
    paired_rows = []
    for comparison, left, right in paired_specs:
        for metric in ("ari", "accuracy", "balanced_accuracy"):
            differences = (
                replicate_index.loc[left, metric].sort_index()
                - replicate_index.loc[right, metric].sort_index()
            )
            low, high = differences.quantile([0.025, 0.975])
            paired_rows.append(
                {
                    "comparison": comparison,
                    "left_protocol": left,
                    "right_protocol": right,
                    "metric": metric,
                    "observed_difference": metric_index.loc[left, metric]
                    - metric_index.loc[right, metric],
                    "temple_bootstrap_ci_low": low,
                    "temple_bootstrap_ci_high": high,
                }
            )
    pd.DataFrame(paired_rows).to_csv(output / "paired_comparisons.csv", index=False)

    metadata = {
        "semantic_target": "semantic_parent4",
        "historical_target": "historical_group4_reproduction_only",
        "n_images": len(manifest),
        "n_temples": int(manifest.temple.nunique()),
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "bootstrap_unit": "temple",
        "seed": SEED,
        "selection_warning": (
            "Uniform and role configurations were selected using external ARI on this same subset; "
            "confidence intervals quantify site composition, not selection optimism."
        ),
        "coarsening_definition": (
            "Hungarian-align k=10 clusters to leaf labels, then map aligned leaf predictions "
            "through the declared semantic parent ontology."
        ),
    }
    (output / "experiment_manifest.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(merged[["protocol", "ari", "accuracy", "balanced_accuracy", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
