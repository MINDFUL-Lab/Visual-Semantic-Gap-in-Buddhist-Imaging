from pathlib import Path

import nbformat as nbf


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_NOTEBOOK = PROJECT_DIR / "clip_kmeans_experiment_rerun.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(
        """
# CLIP + KMeans experiment rerun

## tl;dr

This notebook checks the archived CLIP partitions against the original Excel exports, compares clustering choices, and evaluates transfer to unseen temples. It requires all four private workbooks listed in the README. For the current image benchmark, start with `foundation_model_benchmark.ipynb`.
"""
    ),
    md(
        """
## Context & Methods

### Objective

Test whether pretrained CLIP image embeddings recover the human-assigned visual taxonomy of 577 Buddhist temple images without supervision. The experiment is evaluated at two resolutions:

1. the 10 original ground-truth categories; and
2. the 4 manually consolidated groups defined in `data-EDA-20.ipynb`.

The notebook reproduces the original KMeans runs (`random_state=42`, `n_init="auto"`), verifies them against the archived cluster exports, aligns arbitrary cluster IDs with ground-truth IDs using the Hungarian algorithm, and reports label-invariant clustering metrics.

### Source lineage

- Working notebook reconstructed: `data-EDA-20.ipynb`
- Primary input: `clip_embeddings_export.xlsx` (577 rows, 512 CLIP dimensions)
- Visualization coordinates: `clip_umap_points.xlsx` (the UMAP result saved by the original run, seed 51)
- Archived checks: `kMean_4Cluster_clip_embeddings_export.xlsx` and `kMean_10Cluster_clip_embeddings_export.xlsx`

### Key Assumptions

- The exported embeddings are the authoritative processed input for this historical comparison.
- Embeddings are clustered exactly as in the original notebook: raw 512-dimensional vectors, without scaling or normalization.
- Cluster IDs have no intrinsic meaning. ARI, NMI, V-measure, and silhouette are therefore primary metrics; matched accuracy is reported only after one-to-one Hungarian alignment.
- The 4-group mapping is a research assumption inherited from the original notebook, not a learned result.
"""
    ),
    md("## Setup"),
    code(
        """
from pathlib import Path
import platform
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    completeness_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.metrics.cluster import contingency_matrix
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

PROJECT_DIR = Path.cwd().resolve()
EMBEDDINGS_FILE = PROJECT_DIR / "clip_embeddings_export.xlsx"
UMAP_FILE = PROJECT_DIR / "clip_umap_points.xlsx"
ARCHIVED_K4_FILE = PROJECT_DIR / "kMean_4Cluster_clip_embeddings_export.xlsx"
ARCHIVED_K10_FILE = PROJECT_DIR / "kMean_10Cluster_clip_embeddings_export.xlsx"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "clip-kmeans-rerun"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
KMEANS_N_INIT = "auto"  # Matches the archived data-EDA-20 results

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 20)

print({
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit-learn": sklearn.__version__,
    "project_dir": str(PROJECT_DIR),
})
"""
    ),
    md("## Data\n\n### 1. Load and validate preserved experiment inputs"),
    code(
        """
required_files = [EMBEDDINGS_FILE, UMAP_FILE, ARCHIVED_K4_FILE, ARCHIVED_K10_FILE]
missing_files = [path.name for path in required_files if not path.exists()]
if missing_files:
    raise FileNotFoundError(f"Missing required experiment files: {missing_files}")

embeddings_df = pd.read_excel(EMBEDDINGS_FILE, engine="openpyxl")
umap_df = pd.read_excel(UMAP_FILE, engine="openpyxl")
archived_k4_df = pd.read_excel(ARCHIVED_K4_FILE, engine="openpyxl")
archived_k10_df = pd.read_excel(ARCHIVED_K10_FILE, engine="openpyxl")

embedding_columns = [column for column in embeddings_df.columns if column.startswith("dim_")]

checks = {
    "rows": len(embeddings_df),
    "embedding_dimensions": len(embedding_columns),
    "unique_filepaths": embeddings_df["filepath"].nunique(),
    "null_cells": int(embeddings_df.isna().sum().sum()),
    "finite_embedding_values": bool(np.isfinite(embeddings_df[embedding_columns].to_numpy()).all()),
    "umap_paths_aligned": embeddings_df["filepath"].equals(umap_df["filepath"]),
    "archived_k4_paths_aligned": embeddings_df["filepath"].equals(archived_k4_df["filepath"]),
    "archived_k10_paths_aligned": embeddings_df["filepath"].equals(archived_k10_df["filepath"]),
}

assert checks["rows"] == 577
assert checks["embedding_dimensions"] == 512
assert checks["unique_filepaths"] == checks["rows"]
assert checks["null_cells"] == 0
assert checks["finite_embedding_values"]
assert checks["umap_paths_aligned"]
assert checks["archived_k4_paths_aligned"]
assert checks["archived_k10_paths_aligned"]

pd.Series(checks, name="value").to_frame()
"""
    ),
    md("### 2. Define the original labels and the inherited 4-group taxonomy"),
    code(
        """
from ontology import LEAF_LABEL_NAMES as LABEL_NAMES, HISTORICAL_GROUP4_MAP as ORIGINAL_TO_GROUP4

GROUP4_NAMES = {
    1: "Vihara + Statues",
    2: "Entrances + Stupas + Shrines + OtherHalls + Layout",
    3: "FuneraryMonuments + OtherSymbolicItems",
    4: "MuralsAndPictures",
}

ground_truth_10 = embeddings_df["label"].astype(int).to_numpy()
ground_truth_4 = embeddings_df["label"].map(ORIGINAL_TO_GROUP4)
if ground_truth_4.isna().any():
    unmapped = sorted(embeddings_df.loc[ground_truth_4.isna(), "label"].unique())
    raise ValueError(f"Unmapped labels in 4-group taxonomy: {unmapped}")
ground_truth_4 = ground_truth_4.astype(int).to_numpy()

label_counts = (
    embeddings_df.assign(
        label_name=embeddings_df["label"].map(LABEL_NAMES),
        group4=embeddings_df["label"].map(ORIGINAL_TO_GROUP4),
    )
    .groupby(["label", "label_name", "group4"], as_index=False)
    .size()
    .sort_values("label")
)
label_counts
"""
    ),
    md("## Results\n\n### 3. Reproduce KMeans at k=10 and k=4"),
    code(
        """
X = embeddings_df[embedding_columns].to_numpy(dtype=np.float64)

kmeans_10 = KMeans(
    n_clusters=10,
    random_state=RANDOM_STATE,
    n_init=KMEANS_N_INIT,
).fit(X)

kmeans_4 = KMeans(
    n_clusters=4,
    random_state=RANDOM_STATE,
    n_init=KMEANS_N_INIT,
).fit(X)

clusters_10 = kmeans_10.labels_ + 1
clusters_4 = kmeans_4.labels_ + 1

archived_clusters_10 = archived_k10_df["cluster"].astype(int).to_numpy()
archived_clusters_4 = archived_k4_df["cluster"].astype(int).to_numpy()

reproduction_checks = pd.DataFrame(
    [
        {
            "resolution": "k=10",
            "ARI_vs_archived": adjusted_rand_score(archived_clusters_10, clusters_10),
            "inertia": kmeans_10.inertia_,
        },
        {
            "resolution": "k=4",
            "ARI_vs_archived": adjusted_rand_score(archived_clusters_4, clusters_4),
            "inertia": kmeans_4.inertia_,
        },
    ]
)

assert np.allclose(reproduction_checks["ARI_vs_archived"], 1.0)
reproduction_checks
"""
    ),
    md("### 4. Align arbitrary cluster IDs and compute clustering quality"),
    code(
        """
def hungarian_alignment(y_true: np.ndarray, y_cluster: np.ndarray):
    true_labels = np.unique(y_true)
    cluster_labels = np.unique(y_cluster)
    table = contingency_matrix(y_true, y_cluster)
    row_indices, column_indices = linear_sum_assignment(-table)
    mapping = {
        int(cluster_labels[column]): int(true_labels[row])
        for row, column in zip(row_indices, column_indices)
    }
    aligned = np.array([mapping[int(cluster)] for cluster in y_cluster])
    return mapping, aligned, table


def evaluate_clustering(name, y_true, y_cluster, X_values):
    mapping, aligned, table = hungarian_alignment(y_true, y_cluster)
    metrics = {
        "resolution": name,
        "adjusted_rand_index": adjusted_rand_score(y_true, y_cluster),
        "normalized_mutual_info": normalized_mutual_info_score(y_true, y_cluster),
        "homogeneity": homogeneity_score(y_true, y_cluster),
        "completeness": completeness_score(y_true, y_cluster),
        "v_measure": v_measure_score(y_true, y_cluster),
        "hungarian_matched_accuracy": accuracy_score(y_true, aligned),
        "silhouette_euclidean": silhouette_score(X_values, y_cluster, metric="euclidean"),
    }
    return metrics, mapping, aligned, table


metrics_10, mapping_10, aligned_10, contingency_10 = evaluate_clustering(
    "k=10 vs 10 ground-truth labels", ground_truth_10, clusters_10, X
)
metrics_4, mapping_4, aligned_4, contingency_4 = evaluate_clustering(
    "k=4 vs 4 mapped groups", ground_truth_4, clusters_4, X
)

metrics_df = pd.DataFrame([metrics_10, metrics_4])
metrics_df
"""
    ),
    code(
        """
mapping_10_df = pd.DataFrame(
    [
        {
            "cluster": cluster,
            "matched_ground_truth_label": label,
            "matched_ground_truth_name": LABEL_NAMES[label],
        }
        for cluster, label in sorted(mapping_10.items())
    ]
)
mapping_4_df = pd.DataFrame(
    [
        {
            "cluster": cluster,
            "matched_group": group,
            "matched_group_name": GROUP4_NAMES[group],
        }
        for cluster, group in sorted(mapping_4.items())
    ]
)

display(mapping_10_df)
display(mapping_4_df)
"""
    ),
    md("### 5. Inspect confusion after Hungarian alignment"),
    code(
        """
labels_10 = sorted(LABEL_NAMES)
labels_4 = sorted(GROUP4_NAMES)

confusion_10 = confusion_matrix(ground_truth_10, aligned_10, labels=labels_10)
confusion_4 = confusion_matrix(ground_truth_4, aligned_4, labels=labels_4)

confusion_10_df = pd.DataFrame(
    confusion_10,
    index=[f"true {label}: {LABEL_NAMES[label]}" for label in labels_10],
    columns=[f"pred {label}" for label in labels_10],
)
confusion_4_df = pd.DataFrame(
    confusion_4,
    index=[f"true {group}: {GROUP4_NAMES[group]}" for group in labels_4],
    columns=[f"pred {group}" for group in labels_4],
)

fig, axes = plt.subplots(1, 2, figsize=(18, 6), constrained_layout=True)
sns.heatmap(confusion_10_df, annot=True, fmt="d", cmap="Blues", ax=axes[0], cbar=False)
axes[0].set_title("k=10: ground truth vs aligned KMeans")
axes[0].set_xlabel("Aligned cluster")
axes[0].set_ylabel("Ground truth")
axes[0].tick_params(axis="x", labelrotation=45)

sns.heatmap(confusion_4_df, annot=True, fmt="d", cmap="Greens", ax=axes[1], cbar=False)
axes[1].set_title("k=4: mapped ground truth vs aligned KMeans")
axes[1].set_xlabel("Aligned cluster")
axes[1].set_ylabel("Mapped ground truth")

fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=180, bbox_inches="tight")
plt.show()
"""
    ),
    md("### 6. Visualize the preserved UMAP coordinates"),
    code(
        """
plot_df = umap_df[["filepath", "x", "y"]].copy()
plot_df["ground_truth_10"] = [LABEL_NAMES[label] for label in ground_truth_10]
plot_df["ground_truth_4"] = [f"{group}: {GROUP4_NAMES[group]}" for group in ground_truth_4]
plot_df["kmeans_10_aligned"] = [LABEL_NAMES[label] for label in aligned_10]
plot_df["kmeans_4_aligned"] = [f"{group}: {GROUP4_NAMES[group]}" for group in aligned_4]

fig, axes = plt.subplots(2, 2, figsize=(18, 14), constrained_layout=True)
plot_specs = [
    ("ground_truth_10", "Ground truth: 10 categories"),
    ("kmeans_10_aligned", "KMeans k=10 (Hungarian aligned)"),
    ("ground_truth_4", "Ground truth: 4 mapped groups"),
    ("kmeans_4_aligned", "KMeans k=4 (Hungarian aligned)"),
]

for axis, (hue_column, title) in zip(axes.flat, plot_specs):
    sns.scatterplot(
        data=plot_df,
        x="x",
        y="y",
        hue=hue_column,
        s=30,
        alpha=0.75,
        linewidth=0,
        palette="tab10",
        ax=axis,
    )
    axis.set_title(title)
    axis.set_xlabel("UMAP 1")
    axis.set_ylabel("UMAP 2")
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, title=None)

fig.savefig(OUTPUT_DIR / "umap_comparison.png", dpi=180, bbox_inches="tight")
plt.show()
"""
    ),
    md(
        """
### 7. Report composition by temple and class

Temple is the correct grouping unit for assessing geographic/site generalization. Random image-level splits would leak temple-specific visual cues into both training and testing.
"""
    ),
    code(
        """
def temple_from_filepath(filepath):
    return str(filepath).replace("\\\\", "/").split("/", maxsplit=1)[0]


temple_ids = embeddings_df["filepath"].map(temple_from_filepath)
temple_class_counts = pd.crosstab(
    temple_ids,
    embeddings_df["label"],
    rownames=["temple"],
    colnames=["ground_truth_label"],
)
temple_class_counts["total"] = temple_class_counts.sum(axis=1)
temple_class_counts = temple_class_counts.sort_values("total", ascending=False)

assert temple_class_counts.shape[0] == 20
assert int(temple_class_counts["total"].sum()) == len(embeddings_df)
temple_class_counts
"""
    ),
    md(
        """
### 8. Separate representation choices from clustering choices

The original run used raw CLIP vectors and one KMeans initialization. This ablation tests raw features, L2-normalized features (the geometry used by CLIP's cosine comparisons), and a compact PCA representation. It also compares KMeans, cosine agglomerative clustering, and a diagonal-covariance Gaussian mixture where appropriate.
"""
    ),
    code(
        """
X_l2 = normalize(X)
pca_50 = PCA(n_components=50, random_state=RANDOM_STATE)
X_pca50 = pca_50.fit_transform(X_l2)
X_l2_pca50 = normalize(X_pca50)

feature_spaces = {
    "raw": X,
    "l2": X_l2,
    "l2_pca50": X_l2_pca50,
}


def partition_metrics(feature_space, resolution, method, features, truth, partition, metric):
    return {
        "feature_space": feature_space,
        "resolution": resolution,
        "method": method,
        "adjusted_rand_index": adjusted_rand_score(truth, partition),
        "adjusted_mutual_info": adjusted_mutual_info_score(truth, partition),
        "silhouette": silhouette_score(features, partition, metric=metric),
    }


ablation_rows = []
for feature_name, features in feature_spaces.items():
    distance_metric = "euclidean" if feature_name == "raw" else "cosine"
    for cluster_count, truth, resolution in [
        (10, ground_truth_10, "10 labels"),
        (4, ground_truth_4, "4 mapped groups"),
    ]:
        kmeans_partition = KMeans(
            n_clusters=cluster_count,
            random_state=RANDOM_STATE,
            n_init=20,
        ).fit_predict(features)
        ablation_rows.append(
            partition_metrics(
                feature_name,
                resolution,
                "KMeans (20 initializations)",
                features,
                truth,
                kmeans_partition,
                distance_metric,
            )
        )

        if feature_name != "raw":
            agglomerative_partition = AgglomerativeClustering(
                n_clusters=cluster_count,
                metric="cosine",
                linkage="average",
            ).fit_predict(features)
            ablation_rows.append(
                partition_metrics(
                    feature_name,
                    resolution,
                    "Agglomerative (cosine)",
                    features,
                    truth,
                    agglomerative_partition,
                    "cosine",
                )
            )

        if feature_name == "l2_pca50":
            gmm_partition = GaussianMixture(
                n_components=cluster_count,
                covariance_type="diag",
                random_state=RANDOM_STATE,
                n_init=5,
            ).fit_predict(features)
            ablation_rows.append(
                partition_metrics(
                    feature_name,
                    resolution,
                    "GMM (diagonal covariance)",
                    features,
                    truth,
                    gmm_partition,
                    "cosine",
                )
            )

ablation_df = pd.DataFrame(ablation_rows).sort_values(
    ["resolution", "adjusted_rand_index"], ascending=[True, False]
)
print(f"PCA-50 explained variance: {pca_50.explained_variance_ratio_.sum():.1%}")
ablation_df
"""
    ),
    md(
        """
### 9. Select candidate cluster counts without using ontology labels

This sweep evaluates `k=2..15` using internal separation, initialization stability, and GMM BIC. Ground-truth agreement is deliberately excluded from selection so that the analysis tests natural visual structure rather than forcing the known ontology size.
"""
    ),
    code(
        """
from itertools import combinations

k_selection_rows = []
for cluster_count in range(2, 16):
    primary_partition = KMeans(
        n_clusters=cluster_count,
        random_state=RANDOM_STATE,
        n_init=20,
    ).fit_predict(X_l2_pca50)

    seeded_partitions = [
        KMeans(n_clusters=cluster_count, random_state=seed, n_init=1).fit_predict(X_l2_pca50)
        for seed in range(10)
    ]
    pairwise_stability = [
        adjusted_rand_score(left, right)
        for left, right in combinations(seeded_partitions, 2)
    ]

    gmm = GaussianMixture(
        n_components=cluster_count,
        covariance_type="diag",
        random_state=RANDOM_STATE,
        n_init=3,
    ).fit(X_pca50)

    k_selection_rows.append(
        {
            "k": cluster_count,
            "silhouette_cosine": silhouette_score(
                X_l2_pca50, primary_partition, metric="cosine"
            ),
            "calinski_harabasz": calinski_harabasz_score(X_l2_pca50, primary_partition),
            "davies_bouldin": davies_bouldin_score(X_l2_pca50, primary_partition),
            "initialization_stability_ari": float(np.mean(pairwise_stability)),
            "gmm_bic": gmm.bic(X_pca50),
        }
    )

k_selection_df = pd.DataFrame(k_selection_rows)
selection_summary = {
    "best_silhouette_k": int(k_selection_df.loc[k_selection_df["silhouette_cosine"].idxmax(), "k"]),
    "best_calinski_harabasz_k": int(k_selection_df.loc[k_selection_df["calinski_harabasz"].idxmax(), "k"]),
    "best_davies_bouldin_k": int(k_selection_df.loc[k_selection_df["davies_bouldin"].idxmin(), "k"]),
    "best_stability_k": int(k_selection_df.loc[k_selection_df["initialization_stability_ari"].idxmax(), "k"]),
    "best_gmm_bic_k": int(k_selection_df.loc[k_selection_df["gmm_bic"].idxmin(), "k"]),
}
display(pd.Series(selection_summary, name="selected_k").to_frame())
k_selection_df
"""
    ),
    code(
        """
fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
selection_plots = [
    ("silhouette_cosine", "Silhouette (higher is better)"),
    ("initialization_stability_ari", "Initialization stability ARI (higher is better)"),
    ("davies_bouldin", "Davies–Bouldin (lower is better)"),
    ("gmm_bic", "GMM BIC (lower is better)"),
]
for axis, (column, title) in zip(axes.flat, selection_plots):
    sns.lineplot(data=k_selection_df, x="k", y=column, marker="o", ax=axis)
    axis.set_title(title)
    axis.set_xticks(k_selection_df["k"])
    axis.set_xlabel("Candidate number of clusters (k)")
    axis.set_ylabel("")

fig.savefig(OUTPUT_DIR / "natural_k_selection.png", dpi=180, bbox_inches="tight")
plt.show()
"""
    ),
    md(
        """
### 10. Test whether the ontology is linearly encoded

Clustering and representation quality are different questions. A balanced linear probe is evaluated with leave-one-temple-out cross-validation, so every prediction is made for a temple unseen during fitting. This is a supervised diagnostic, not an unsupervised result.
"""
    ),
    code(
        """
leave_one_temple_out = LeaveOneGroupOut()
linear_probe = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=1.0,
        max_iter=3000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
)
dummy_baseline = DummyClassifier(strategy="prior")

linear_predictions = cross_val_predict(
    linear_probe,
    X_l2,
    ground_truth_10,
    groups=temple_ids,
    cv=leave_one_temple_out,
    n_jobs=1,
)
dummy_predictions = cross_val_predict(
    dummy_baseline,
    X_l2,
    ground_truth_10,
    groups=temple_ids,
    cv=leave_one_temple_out,
    n_jobs=1,
)


def classification_metrics(model_name, truth, predictions):
    return {
        "model": model_name,
        "accuracy": accuracy_score(truth, predictions),
        "balanced_accuracy": balanced_accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, average="macro"),
        "weighted_f1": f1_score(truth, predictions, average="weighted"),
    }


linear_probe_df = pd.DataFrame(
    [
        classification_metrics("Prior-only baseline", ground_truth_10, dummy_predictions),
        classification_metrics(
            "Balanced linear probe (leave-one-temple-out)",
            ground_truth_10,
            linear_predictions,
        ),
    ]
)
linear_probe_df
"""
    ),
    md("### 11. Export compact, auditable results"),
    code(
        """
assignments_df = pd.DataFrame(
    {
        "filepath": embeddings_df["filepath"],
        "ground_truth_10": ground_truth_10,
        "ground_truth_10_name": [LABEL_NAMES[label] for label in ground_truth_10],
        "kmeans_10_cluster": clusters_10,
        "kmeans_10_aligned_label": aligned_10,
        "ground_truth_4": ground_truth_4,
        "ground_truth_4_name": [GROUP4_NAMES[group] for group in ground_truth_4],
        "kmeans_4_cluster": clusters_4,
        "kmeans_4_aligned_group": aligned_4,
        "temple": temple_ids,
        "linear_probe_prediction_10": linear_predictions,
    }
)

metrics_df.to_csv(OUTPUT_DIR / "experiment_metrics.csv", index=False)
assignments_df.to_csv(OUTPUT_DIR / "cluster_assignments.csv", index=False, encoding="utf-8-sig")
confusion_10_df.to_csv(OUTPUT_DIR / "confusion_k10.csv", encoding="utf-8-sig")
confusion_4_df.to_csv(OUTPUT_DIR / "confusion_k4.csv", encoding="utf-8-sig")
mapping_10_df.to_csv(OUTPUT_DIR / "hungarian_mapping_k10.csv", index=False, encoding="utf-8-sig")
mapping_4_df.to_csv(OUTPUT_DIR / "hungarian_mapping_k4.csv", index=False, encoding="utf-8-sig")
temple_class_counts.to_csv(OUTPUT_DIR / "temple_class_counts.csv", encoding="utf-8-sig")
ablation_df.to_csv(OUTPUT_DIR / "clustering_ablation.csv", index=False)
k_selection_df.to_csv(OUTPUT_DIR / "natural_k_selection.csv", index=False)
linear_probe_df.to_csv(OUTPUT_DIR / "linear_probe_metrics.csv", index=False)

sorted(path.name for path in OUTPUT_DIR.iterdir())
"""
    ),
    md(
        """
## Takeaways

The metrics above quantify two distinct questions:

- **External agreement:** ARI, NMI, V-measure, and Hungarian-matched accuracy show how closely the unsupervised partition matches the chosen human taxonomy.
- **Internal separation:** silhouette measures whether the embedding-space clusters are compact and separated, independent of the human labels.

Compare the label-free choices of k with the ten categories, and compare the leave-one-temple-out probe with its prior baseline. The manual four-group mapping belongs to the historical experiment. See `ontology.py` for its relationship to the proposed semantic hierarchy.
"""
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
)

nbf.validate(notebook)
nbf.write(notebook, OUTPUT_NOTEBOOK)
print(f"Wrote {OUTPUT_NOTEBOOK}")
