"""Independent validation of the proposed four-parent ontology experiment."""

from __future__ import annotations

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
    recall_score,
)


from run_foundation_benchmark import cluster_labels, load_common_features, transform_features
from ontology import HISTORICAL_GROUP4_MAP, SEMANTIC_PARENT_MAP, map_leaf_labels


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "hierarchy-validation"
SEED = 20260826
REPETITIONS = 5000


def score(y: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    return adjusted_rand_score(y, predicted), adjusted_mutual_info_score(y, predicted)


def temple_bootstrap(
    y: np.ndarray,
    predicted: np.ndarray,
    temples: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    unique = np.unique(temples)
    values = np.empty(REPETITIONS)
    for repetition in range(REPETITIONS):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(temples == temple) for temple in sampled])
        values[repetition] = adjusted_rand_score(y[indices], predicted[indices])
    return values


def image_bootstrap(
    y: np.ndarray,
    predicted: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    values = np.empty(REPETITIONS)
    for repetition in range(REPETITIONS):
        indices = rng.integers(0, len(y), size=len(y))
        values[repetition] = adjusted_rand_score(y[indices], predicted[indices])
    return values


def permutation_p(
    y: np.ndarray,
    predicted: np.ndarray,
    observed: float,
    rng: np.random.Generator,
) -> float:
    exceed = 0
    for _ in range(REPETITIONS):
        exceed += adjusted_rand_score(rng.permutation(y), predicted) >= observed
    return (exceed + 1) / (REPETITIONS + 1)


def hungarian_align(y: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Align arbitrary cluster IDs to parent IDs for readable class diagnostics."""
    parents = np.unique(y)
    clusters = np.unique(predicted)
    counts = np.zeros((len(parents), len(clusters)), dtype=np.int64)
    for row, parent_id in enumerate(parents):
        for column, cluster_id in enumerate(clusters):
            counts[row, column] = np.sum((y == parent_id) & (predicted == cluster_id))
    rows, columns = linear_sum_assignment(-counts)
    mapping = {clusters[column]: parents[row] for row, column in zip(rows, columns)}
    return np.asarray([mapping[value] for value in predicted], dtype=np.int64)


def summarize_interval(values: np.ndarray) -> tuple[float, float]:
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest, matrices = load_common_features(
        ROOT / "encoded_features",
        ["siglip_base_patch16_224", "dinov2_base"],
    )
    parent = map_leaf_labels(manifest["label"].to_numpy(), SEMANTIC_PARENT_MAP)
    historical = map_leaf_labels(manifest["label"].to_numpy(), HISTORICAL_GROUP4_MAP)
    temples = manifest["temple"].astype(str).to_numpy()
    source_index = manifest["source_index"].to_numpy()

    uniform_frame = pd.read_csv(ROOT / "outputs/detail-feature-benchmark/best_k4_assignments.csv")
    role_frame = pd.read_csv(ROOT / "outputs/role-weight-fusion/best_k4_assignments.csv")
    if not np.array_equal(uniform_frame.source_index.to_numpy(), source_index):
        raise ValueError("Uniform assignments are not aligned with the common manifest")
    if not np.array_equal(role_frame.source_index.to_numpy(), source_index):
        raise ValueError("Role-weighted assignments are not aligned with the common manifest")
    if not np.array_equal(uniform_frame.target_label.to_numpy(), parent):
        raise ValueError("Uniform k=4 target does not equal the displayed parent mapping")
    if not np.array_equal(role_frame.target_label.to_numpy(), parent):
        raise ValueError("Role-weighted k=4 target does not equal the displayed parent mapping")

    legacy_siglip = cluster_labels(
        transform_features(matrices["siglip_base_patch16_224"], "l2_pca50"),
        "agglomerative_cosine",
        4,
    )
    legacy_dino = cluster_labels(
        transform_features(matrices["dinov2_base"], "l2"),
        "gmm",
        4,
    )
    solutions = {
        "legacy_siglip_parent": legacy_siglip,
        "legacy_dino_parent": legacy_dino,
        "detail_uniform_parent": uniform_frame.cluster.to_numpy(),
        "role_weighted_parent": role_frame.cluster.to_numpy(),
    }

    rng = np.random.default_rng(SEED + 1)
    bootstrap_by_solution: dict[str, np.ndarray] = {}
    rows = []
    for name, predicted in solutions.items():
        ari, ami = score(parent, predicted)
        # Replay identical temple draws for each solution to pair differences by replicate.
        temple_values = temple_bootstrap(parent, predicted, temples, np.random.default_rng(SEED))
        image_values = image_bootstrap(parent, predicted, rng)
        bootstrap_by_solution[name] = temple_values
        temple_low, temple_high = summarize_interval(temple_values)
        image_low, image_high = summarize_interval(image_values)
        historical_ari, _ = score(historical, predicted)
        rows.append(
            {
                "solution": name,
                "n_images": len(parent),
                "n_temples": len(np.unique(temples)),
                "ari_parent": ari,
                "ami_parent": ami,
                "temple_bootstrap_ci_low": temple_low,
                "temple_bootstrap_ci_high": temple_high,
                "image_bootstrap_ci_low": image_low,
                "image_bootstrap_ci_high": image_high,
                "permutation_p": permutation_p(parent, predicted, ari, rng),
                "ari_historical_four_way_same_partition": historical_ari,
            }
        )

    comparisons = [
        ("detail_minus_legacy_siglip", "detail_uniform_parent", "legacy_siglip_parent"),
        ("detail_minus_legacy_dino", "detail_uniform_parent", "legacy_dino_parent"),
        ("role_minus_detail", "role_weighted_parent", "detail_uniform_parent"),
    ]
    for comparison, left, right in comparisons:
        observed = adjusted_rand_score(parent, solutions[left]) - adjusted_rand_score(parent, solutions[right])
        paired = bootstrap_by_solution[left] - bootstrap_by_solution[right]
        low, high = summarize_interval(paired)
        rows.append(
            {
                "solution": comparison,
                "n_images": len(parent),
                "n_temples": len(np.unique(temples)),
                "ari_parent": observed,
                "ami_parent": np.nan,
                "temple_bootstrap_ci_low": low,
                "temple_bootstrap_ci_high": high,
                "image_bootstrap_ci_low": np.nan,
                "image_bootstrap_ci_high": np.nan,
                "permutation_p": np.nan,
                "ari_historical_four_way_same_partition": np.nan,
            }
        )

    output = pd.DataFrame(rows)
    output.to_csv(OUTPUT / "hierarchy_validation_summary.csv", index=False)

    parent_names = {
        1: "spatial_organization",
        2: "sacred_buildings_and_halls",
        3: "monuments_and_ritual_structures",
        4: "representational_and_symbolic",
    }
    aligned_rows = []
    composition_rows = []
    for name, predicted in solutions.items():
        aligned = hungarian_align(parent, predicted)
        recalls = recall_score(parent, aligned, labels=sorted(parent_names), average=None)
        aligned_rows.append(
            {
                "solution": name,
                "accuracy_hungarian": accuracy_score(parent, aligned),
                "balanced_accuracy_hungarian": balanced_accuracy_score(parent, aligned),
                "macro_f1_hungarian": f1_score(parent, aligned, average="macro"),
                **{
                    f"recall_{parent_names[parent_id]}": recall
                    for parent_id, recall in zip(sorted(parent_names), recalls)
                },
            }
        )
        composition = pd.crosstab(
            pd.Series(parent, name="parent_id"),
            pd.Series(predicted, name="cluster"),
        )
        row_totals = composition.sum(axis=1)
        for parent_id, values in composition.iterrows():
            for cluster_id, count in values.items():
                composition_rows.append(
                    {
                        "solution": name,
                        "parent_id": parent_id,
                        "parent_name": parent_names[parent_id],
                        "cluster": cluster_id,
                        "count": count,
                        "row_share": count / row_totals[parent_id],
                    }
                )
    pd.DataFrame(aligned_rows).to_csv(
        OUTPUT / "hierarchy_aligned_metrics.csv", index=False
    )
    pd.DataFrame(composition_rows).to_csv(
        OUTPUT / "hierarchy_parent_composition.csv", index=False
    )

    counts = pd.Series(parent).value_counts().sort_index()
    composition = pd.crosstab(parent, solutions["detail_uniform_parent"])
    print("PARENT_COUNTS")
    print(counts.to_string())
    print("\nDETAIL_PARENT_COMPOSITION")
    print(composition.to_string())
    print("\nVALIDATION_SUMMARY")
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
