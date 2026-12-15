"""Figures created by the single-view, parent and six-view benchmarks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment

from vietbuddha.benchmarks.common import MODEL_DISPLAY
from vietbuddha.ontology import LEAF_LABEL_NAMES as LABEL_NAMES, SEMANTIC_PARENT_NAMES


def plot_foundation(clustering: pd.DataFrame, natural_k: pd.DataFrame, probes: pd.DataFrame, output: Path):
    sns.set_theme(style="whitegrid", context="talk")
    best = clustering.sort_values("ari", ascending=False).groupby(["encoder", "k"], as_index=False).first()
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(data=best, x="encoder", y="ari", hue="k", ax=ax)
    ax.set_title("Best adjusted Rand index by encoder and historical label set")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output / "best_clustering_ari.png", dpi=200)
    plt.close(fig)

    km = natural_k.loc[natural_k["algorithm"] == "kmeans"]
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.lineplot(data=km, x="k", y="silhouette", hue="encoder", marker="o", ax=ax)
    ax.axvline(10, color="black", linestyle="--", linewidth=1, label="expert k=10")
    ax.set_title("Natural-k diagnostic on L2 + PCA50 features")
    fig.tight_layout()
    fig.savefig(output / "natural_k_silhouette.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(data=probes, x="encoder", y="balanced_accuracy", hue="classifier", ax=ax)
    ax.axhline(0.1, color="black", linestyle="--", linewidth=1)
    ax.set_title("Leave-one-temple-out generalization")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output / "grouped_probe_balanced_accuracy.png", dpi=200)
    plt.close(fig)


def plot_parents(best: pd.DataFrame, n_images: int, output: Path) -> None:
    order = best.sort_values("ari_parent")["encoder"].tolist()
    plot = best.set_index("encoder").loc[order]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    bars = ax.barh(
        [MODEL_DISPLAY[name] for name in order],
        plot["ari_parent"],
        color="#4477AA",
        edgecolor="white",
    )
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    ax.set_xlim(min(0, plot["ari_parent"].min() - 0.04), plot["ari_parent"].max() + 0.08)
    ax.set_xlabel("Adjusted Rand index with proposed parent ontology")
    ax.set_title("Four-parent hierarchical ontology recovery", loc="left", weight="bold", pad=27)
    ax.text(
        0,
        1.015,
        f"Best configuration per encoder on the common subset, n={n_images}",
        transform=ax.transAxes,
        color="#555555",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "hierarchical_ontology_best.png", dpi=220)
    fig.savefig(output / "hierarchical_ontology_best.pdf")
    plt.close(fig)

def plot_improvement(best: pd.DataFrame, metadata: pd.DataFrame, output_dir: Path) -> None:
    merged = best.merge(metadata, on="candidate", how="left")
    legacy = merged.loc[merged["protocol"].eq("legacy")]
    detail = merged.loc[merged["protocol"].eq("detail")]
    family_rules = {
        "CLIP": "clip",
        "SigLIP": "siglip",
        "DINOv2": "dino",
        "ResNet-50": "resnet",
    }
    rows = []
    for family, token in family_rules.items():
        for k in (4, 10):
            old = legacy.loc[
                legacy["candidate"].str.lower().str.contains(token) & legacy["k"].eq(k), "ari"
            ]
            new = detail.loc[
                detail["model_variant"].str.lower().str.contains(token) & detail["k"].eq(k)
            ].sort_values("ari", ascending=False)
            if old.empty or new.empty:
                continue
            rows.extend(
                [
                    {"family": family, "k": str(k), "protocol": "Legacy", "ari": old.max()},
                    {"family": family, "k": str(k), "protocol": "Best detail-aware", "ari": new.iloc[0]["ari"]},
                ]
            )
    chart = pd.DataFrame(rows)
    chart.to_csv(output_dir / "family_improvement.csv", index=False)
    if chart.empty:
        return
    sns.set_theme(style="whitegrid", context="talk")
    grid = sns.catplot(
        data=chart,
        x="family",
        y="ari",
        hue="protocol",
        col="k",
        kind="bar",
        height=4.7,
        aspect=1.25,
        palette=["#9aa0a6", "#276FBF"],
    )
    grid.set_axis_labels("", "Best adjusted Rand index")
    grid.set_titles("Ontology level: k={col_name}")
    for axis in grid.axes.flat:
        axis.axhline(0, color="black", linewidth=0.8)
        axis.tick_params(axis="x", rotation=15)
    grid.figure.suptitle("Detail-aware extraction versus the original cached features", y=1.04)
    grid.savefig(output_dir / "family_improvement.png", dpi=220, bbox_inches="tight")
    plt.close(grid.figure)


def plot_best_confusions(manifest: pd.DataFrame, output_dir: Path) -> None:
    for k in (4, 10):
        assignments = pd.read_csv(output_dir / f"best_k{k}_assignments.csv")
        target = assignments["target_label"].to_numpy()
        predicted = assignments["cluster"].to_numpy()
        target_values = sorted(np.unique(target))
        cluster_values = sorted(np.unique(predicted))
        matrix = pd.crosstab(
            pd.Categorical(target, categories=target_values),
            pd.Categorical(predicted, categories=cluster_values),
            dropna=False,
        ).to_numpy()
        # Map clusters to label columns only for readable display; ARI remains permutation invariant.
        _, col_ind = linear_sum_assignment(-matrix)
        ordered_clusters = [cluster_values[index] for index in col_ind]
        ordered_matrix = matrix[:, col_ind]
        row_names = (
            [f"{label}: {LABEL_NAMES[label]}" for label in target_values]
            if k == 10
            else [SEMANTIC_PARENT_NAMES[label] for label in target_values]
        )
        plt.figure(figsize=(12 if k == 10 else 8, 8 if k == 10 else 5.5))
        sns.heatmap(
            ordered_matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[f"C{value}" for value in ordered_clusters],
            yticklabels=row_names,
            cbar_kws={"label": "Number of images"},
        )
        plt.xlabel("AI cluster ID (Hungarian-ordered for display only)")
        plt.ylabel("Expert ontology label")
        plt.title(f"Best detail-aware alignment at k={k} (n={len(manifest)})")
        plt.tight_layout()
        plt.savefig(output_dir / f"best_k{k}_confusion.png", dpi=220, bbox_inches="tight")
        plt.close()


def plot_cluster_montages(output_dir: Path, samples_per_cluster: int = 5) -> None:
    """Show real upright images grouped by AI cluster with expert labels overlaid."""
    for k in (4, 10):
        assignments = pd.read_csv(output_dir / f"best_k{k}_assignments.csv")
        clusters = sorted(assignments["cluster"].unique())
        figure, axes = plt.subplots(
            len(clusters),
            samples_per_cluster,
            figsize=(3.1 * samples_per_cluster, 2.75 * len(clusters)),
            squeeze=False,
        )
        for row_index, cluster in enumerate(clusters):
            subset = assignments.loc[assignments["cluster"].eq(cluster)].copy()
            # Fixed seed makes the visual audit reproducible while avoiding only
            # the earliest temple/image in each cluster.
            chosen = subset.sample(min(samples_per_cluster, len(subset)), random_state=42)
            for column_index, axis in enumerate(axes[row_index]):
                axis.axis("off")
                if column_index >= len(chosen):
                    continue
                record = chosen.iloc[column_index]
                with Image.open(record["resolved_path"]) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                # Bound display memory to the rendered panel size. The encoders use original pixels.
                image.thumbnail((720, 720), Image.Resampling.LANCZOS)
                axis.imshow(image)
                label = int(record["label"])
                axis.set_title(f"Expert {label}: {LABEL_NAMES[label]}", fontsize=9)
            axes[row_index, 0].text(
                -0.16,
                0.5,
                f"AI cluster {cluster}\n(n={len(subset)})",
                transform=axes[row_index, 0].transAxes,
                ha="right",
                va="center",
                fontsize=11,
                fontweight="bold",
            )
        figure.suptitle(
            f"What the best k={k} AI clusters contain (upright source photographs)",
            fontsize=16,
            y=0.997,
        )
        figure.tight_layout(rect=(0.02, 0, 1, 0.99))
        figure.savefig(output_dir / f"best_k{k}_image_montage.png", dpi=200, bbox_inches="tight")
        plt.close(figure)
