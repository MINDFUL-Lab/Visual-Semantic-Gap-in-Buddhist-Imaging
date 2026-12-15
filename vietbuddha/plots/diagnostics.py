"""Build figures that reconcile the latest role-weighted clustering results.

The heatmaps use row-normalized color so classes with different support can be
compared, while annotations retain the exact counts used by the audit bundle.
Hungarian matching is applied only to order cluster columns for display.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, balanced_accuracy_score, confusion_matrix,
    f1_score, normalized_mutual_info_score, recall_score,
)

from vietbuddha import ROOT
from vietbuddha.benchmarks.common import evaluation_splits
from vietbuddha.benchmarks.classification import classifiers, load_features


FIGURES = ROOT / "outputs" / "diagnostics"

PRETTY_LABELS = {
    1: "Entrances",
    2: "Vihara",
    3: "Stupas",
    4: "Shrines",
    5: "Other halls",
    6: "Funerary monuments",
    7: "Statues",
    9: "Murals and pictures",
    10: "Other symbolic items",
    11: "Layout",
}

LABELS = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11]
SHORT_NAMES = [
    "Entrance",
    "Vihara",
    "Stupa",
    "Shrine",
    "Other hall",
    "Funerary",
    "Statue",
    "Mural",
    "Other symbol",
    "Layout",
]


def aligned_matrix(path: Path, label_column: str) -> tuple[np.ndarray, list[str], str]:
    frame = pd.read_csv(path)
    clusters = sorted(frame["cluster"].unique())
    counts = pd.crosstab(frame[label_column], frame["cluster"]).reindex(
        index=LABELS, columns=clusters, fill_value=0
    )
    row_index, column_index = linear_sum_assignment(-counts.to_numpy())
    label_to_cluster = {
        LABELS[row]: clusters[column] for row, column in zip(row_index, column_index)
    }
    ordered_clusters = [label_to_cluster[label] for label in LABELS]
    ordered = counts[ordered_clusters].to_numpy(dtype=int)
    column_names = [f"C{cluster}→{name}" for cluster, name in zip(ordered_clusters, SHORT_NAMES)]
    ari = adjusted_rand_score(frame[label_column], frame["cluster"])
    nmi = normalized_mutual_info_score(frame[label_column], frame["cluster"])
    return ordered, column_names, f"ARI {ari:.3f} · NMI {nmi:.3f}"


def role_weight_confusion_comparison() -> None:
    uniform, uniform_columns, uniform_score = aligned_matrix(
        ROOT / "outputs/detail-feature-benchmark/best_k10_assignments.csv", "label"
    )
    weighted, weighted_columns, weighted_score = aligned_matrix(
        ROOT / "outputs/role-weight-fusion/best_k10_assignments.csv", "target_label"
    )

    fig, axes = plt.subplots(2, 1, figsize=(13.2, 10.4), sharex=False, sharey=True)
    panels = [
        (axes[0], uniform, uniform_columns, "Selected unweighted configuration", uniform_score),
        (axes[1], weighted, weighted_columns, "Role-weighted six-view fusion", weighted_score),
    ]
    image = None
    for ax, counts, columns, title, subtitle in panels:
        row_totals = counts.sum(axis=1, keepdims=True)
        normalized = np.divide(
            counts,
            row_totals,
            out=np.zeros_like(counts, dtype=float),
            where=row_totals != 0,
        )
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(title, fontsize=12, weight="bold", color="#17324D", pad=24)
        ax.text(
            0.5,
            1.015,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="#52606D",
        )
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels(columns, rotation=48, ha="right", fontsize=8.3)
        ax.set_yticks(range(len(SHORT_NAMES)))
        ax.set_yticklabels(SHORT_NAMES, fontsize=9.2)
        ax.set_xlabel("AI cluster (Hungarian-ordered for display only)", fontsize=10)
        ax.set_ylabel("Expert ontology leaf", fontsize=10)
        for row in range(counts.shape[0]):
            for column in range(counts.shape[1]):
                value = counts[row, column]
                ax.text(
                    column,
                    row,
                    str(value) if value else "·",
                    ha="center",
                    va="center",
                    fontsize=7.7,
                    color="white" if normalized[row, column] >= 0.48 else "#243B53",
                    weight="bold" if normalized[row, column] >= 0.48 else "normal",
                )
        for spine in ax.spines.values():
            spine.set_color("#BCCCDC")
            spine.set_linewidth(0.8)

    color_axis = fig.add_axes([0.91, 0.19, 0.017, 0.66])
    colorbar = fig.colorbar(image, cax=color_axis)
    colorbar.set_label("Share of each expert class", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    fig.suptitle(
        "Expert-label composition before and after view-role weighting",
        x=0.06,
        ha="left",
        fontsize=15,
        weight="bold",
        color="#102A43",
    )
    fig.text(
        0.06,
        0.012,
        f"Color shows row proportions. Cells show counts across {uniform.sum()} images. "
        "ARI and NMI are computed on original cluster IDs before display alignment.",
        fontsize=8.8,
        color="#52606D",
    )
    fig.subplots_adjust(left=0.12, right=0.88, top=0.86, bottom=0.17, hspace=0.62)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "role_weight_confusion_comparison.png", dpi=300)
    fig.savefig(FIGURES / "role_weight_confusion_comparison.pdf")
    plt.close(fig)


def hierarchy_evaluation_comparison() -> None:
    """Contrast independent flat parent cuts with ontology-coarsened leaf cuts."""
    source = ROOT / "outputs/hierarchy-consistency/protocol_metrics_with_intervals.csv"
    frame = pd.read_csv(source).set_index("protocol")
    protocols = [
        "uniform_parent_selected_k4__flat_parent4",
        "uniform_leaf_selected_k10__coarsened_parent4",
        "role_parent_selected_k4__flat_parent4",
        "role_leaf_selected_k10__coarsened_parent4",
    ]
    labels = [
        "Uniform\nflat k=4",
        "Uniform\nk=10→parents",
        "Role weighted\nflat k=4",
        "Role weighted\nk=10→parents",
    ]
    colors = ["#9FB3C8", "#486581", "#7CC4A5", "#087F5B"]
    selected = frame.loc[protocols]

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.5), gridspec_kw={"width_ratios": [1, 1.22]})
    x = np.arange(len(protocols))
    width = 0.24
    metric_specs = [
        ("ari", "ARI", -width),
        ("accuracy", "Accuracy", 0.0),
        ("balanced_accuracy", "Balanced accuracy", width),
    ]
    for metric, label, offset in metric_specs:
        bars = axes[0].bar(x + offset, selected[metric], width, label=label)
        for bar, value in zip(bars, selected[metric]):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                rotation=90,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(min(0, selected[["ari"]].min().iloc[0] - 0.05), 1.12)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Agreement depends on the hierarchy question", loc="left", weight="bold")
    axes[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")

    recall_columns = ["recall_1", "recall_2", "recall_3", "recall_4"]
    parent_labels = ["Spatial", "Buildings", "Ritual", "Symbolic"]
    recall_values = selected[recall_columns].to_numpy()
    parent_x = np.arange(len(parent_labels))
    recall_width = 0.18
    for index, (label, color) in enumerate(zip(labels, colors)):
        axes[1].bar(
            parent_x + (index - 1.5) * recall_width,
            recall_values[index],
            recall_width,
            label=label.replace("\n", " "),
            color=color,
        )
    axes[1].set_xticks(parent_x)
    axes[1].set_xticklabels(parent_labels)
    axes[1].set_ylim(0, 1.18)
    axes[1].set_ylabel("Recall after display alignment")
    axes[1].set_title("Recall by semantic parent", loc="left", weight="bold")
    axes[1].legend(frameon=False, fontsize=7.6, loc="upper center", ncol=2)

    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Flat parent discovery versus ontology-aware coarsening",
        x=0.06,
        ha="left",
        fontsize=15,
        weight="bold",
        color="#102A43",
    )
    fig.text(
        0.06,
        0.015,
        "Flat k=4 asks whether four natural visual groups emerge. Coarsening aligns the same k=10 leaf partition, "
        "then maps predicted leaves to declared parents. Neither procedure trains on the hierarchy.",
        fontsize=8.7,
        color="#52606D",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.22, wspace=0.26)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "hierarchy_evaluation_comparison.png", dpi=300)
    fig.savefig(FIGURES / "hierarchy_evaluation_comparison.pdf")
    plt.close(fig)


def classification_breakdown() -> None:
    """Report class-wise recall for balanced within-domain and site-shift probes."""
    manifest, matrices = load_features(ROOT)
    y = manifest["label"].to_numpy(np.int64)
    groups = manifest["temple"].astype(str).to_numpy()
    labels = sorted(np.unique(y).tolist())
    protocols = evaluation_splits(y, groups)
    configs = [
        (
            "Within collection",
            "DINOv2-518 class+patch, view mean",
            "linear_svm",
            protocols["stratified_3fold"],
        ),
        (
            "Unseen temple",
            "DINOv2-518 class+patch, view mean",
            "linear_svm",
            protocols["leave_one_temple_out"],
        ),
    ]
    rows = []
    prediction_frames = []
    confusion_by_protocol = {}
    metric_by_protocol = {}
    for protocol_name, feature_name, classifier_name, splits in configs:
        estimator = classifiers()[classifier_name]
        prediction = np.empty_like(y)
        fold_id = np.empty_like(y)
        for fold_index, (train, test) in enumerate(splits):
            estimator.fit(matrices[feature_name][train], y[train])
            predicted = estimator.predict(matrices[feature_name][test])
            prediction[test] = predicted
            fold_id[test] = fold_index
        recalls = recall_score(y, prediction, labels=labels, average=None, zero_division=0)
        confusion_by_protocol[protocol_name] = confusion_matrix(y, prediction, labels=labels)
        metric_by_protocol[protocol_name] = {
            "accuracy": accuracy_score(y, prediction),
            "balanced_accuracy": balanced_accuracy_score(y, prediction),
            "macro_f1": f1_score(y, prediction, average="macro", zero_division=0),
        }
        prediction_frame = manifest[
            ["source_index", "filepath", "resolved_path", "temple", "label"]
        ].copy()
        prediction_frame["protocol"] = protocol_name
        prediction_frame["fold"] = fold_id
        prediction_frame["predicted_label"] = prediction
        prediction_frame["correct"] = prediction == y
        prediction_frames.append(prediction_frame)
        for label, recall in zip(labels, recalls):
            rows.append(
                {
                    "protocol": protocol_name,
                    "label": label,
                    "label_name": PRETTY_LABELS[label],
                    "n": int(np.sum(y == label)),
                    "recall": float(recall),
                }
            )
    frame = pd.DataFrame(rows)
    output_dir = ROOT / "outputs" / "detail-classification"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "per_class_recall.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        output_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig"
    )
    for protocol_name, matrix in confusion_by_protocol.items():
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
            output_dir / f"confusion_{protocol_name.lower().replace(' ', '_')}.csv"
        )

    order = labels[::-1]
    positions = np.arange(len(order))
    figure, axis = plt.subplots(figsize=(9.5, 5.8))
    width = 0.36
    colors = {"Within collection": "#3f77ad", "Unseen temple": "#d1845b"}
    for offset, protocol_name in zip((-width / 2, width / 2), colors):
        lookup = frame.loc[frame["protocol"].eq(protocol_name)].set_index("label")
        values = [lookup.loc[label, "recall"] for label in order]
        axis.barh(positions + offset, values, height=width, label=protocol_name, color=colors[protocol_name])
    names = [f"{PRETTY_LABELS[label]} (n={int(np.sum(y == label))})" for label in order]
    axis.set_yticks(positions, names)
    axis.set_xlim(0, 1)
    axis.set_xlabel("Recall")
    axis.set_title("Which expert concepts transfer across temples?")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="lower right", frameon=True)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURES / f"classification_per_class.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(figure)

    short_names = {
        1: "Entry",
        2: "Vihara",
        3: "Stupa",
        4: "Shrine",
        5: "Halls",
        6: "Funerary",
        7: "Statue",
        9: "Mural",
        10: "Symbolic",
        11: "Layout",
    }
    figure, axes = plt.subplots(1, 2, figsize=(15.5, 6.6), constrained_layout=True)
    image = None
    for axis, protocol_name in zip(axes, ("Within collection", "Unseen temple")):
        matrix = confusion_by_protocol[protocol_name]
        normalized = matrix / np.clip(matrix.sum(axis=1, keepdims=True), 1, None)
        image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for row in range(len(labels)):
            for column in range(len(labels)):
                value = normalized[row, column]
                if value >= 0.015:
                    axis.text(
                        column,
                        row,
                        f"{value:.0%}",
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        color="white" if value > 0.55 else "#263746",
                        fontweight="bold" if row == column else "normal",
                    )
        axis.set_xticks(range(len(labels)), [short_names[label] for label in labels], rotation=52, ha="right")
        axis.set_yticks(
            range(len(labels)),
            [f"{short_names[label]} (n={int(np.sum(y == label))})" for label in labels],
        )
        metrics = metric_by_protocol[protocol_name]
        axis.set_title(
            f"{protocol_name}: accuracy {metrics['accuracy']:.3f}, balanced {metrics['balanced_accuracy']:.3f}",
            fontsize=11.5,
        )
        axis.set_xlabel("Predicted expert class")
        axis.set_ylabel("True expert class")
    if image is not None:
        figure.colorbar(image, ax=axes, fraction=0.025, pad=0.025, label="Row-normalized fraction")
    figure.suptitle(
        "Supervised confusion under collection overlap and complete-temple holdout",
        fontsize=14,
        fontweight="bold",
    )
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURES / f"classification_confusion.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    role_weight_confusion_comparison()
    hierarchy_evaluation_comparison()
    classification_breakdown()


if __name__ == "__main__":
    main()
