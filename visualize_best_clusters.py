"""Publication-oriented comparisons of expert labels and best AI clusters."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, confusion_matrix
from sklearn.preprocessing import Normalizer

from run_foundation_benchmark import (
    LABEL_NAMES,
    cluster_labels,
    load_common_features,
    transform_features,
)


MODEL_DISPLAY = {
    "openai_clip_vit_b32": "CLIP ViT-B/32",
    "siglip_base_patch16_224": "SigLIP Base",
    "dinov2_base": "DINOv2 Base",
    "resnet50_imagenet1k_v2": "ResNet-50",
}
LABEL_ORDER = list(LABEL_NAMES)
LABEL_COLORS = dict(
    zip(
        LABEL_ORDER,
        [
            "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
            "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#79706E",
        ],
    )
)
LABEL_MARKERS = dict(zip(LABEL_ORDER, ["o", "s", "^", "D", "P", "X", "v", "<", ">", "h"]))


def hungarian_align(y_true: np.ndarray, y_cluster: np.ndarray):
    clusters = np.sort(np.unique(y_cluster))
    contingency = np.zeros((len(LABEL_ORDER), len(clusters)), dtype=int)
    for row, label in enumerate(LABEL_ORDER):
        for col, cluster in enumerate(clusters):
            contingency[row, col] = np.sum((y_true == label) & (y_cluster == cluster))
    rows, cols = linear_sum_assignment(-contingency)
    mapping = {int(clusters[col]): int(LABEL_ORDER[row]) for row, col in zip(rows, cols)}
    aligned = np.asarray([mapping[int(cluster)] for cluster in y_cluster], dtype=int)
    return mapping, aligned


def embed_2d(x: np.ndarray) -> np.ndarray:
    try:
        from umap import UMAP

        return UMAP(
            n_components=2,
            n_neighbors=20,
            min_dist=0.15,
            metric="cosine",
            random_state=42,
        ).fit_transform(x)
    except ImportError:
        from sklearn.decomposition import PCA

        return PCA(n_components=2, random_state=42).fit_transform(x)


def scatter_by_label(ax, points, labels, title, show_legend=False):
    for label in LABEL_ORDER:
        mask = labels == label
        ax.scatter(
            points[mask, 0], points[mask, 1], s=19, alpha=0.78,
            c=LABEL_COLORS[label], marker=LABEL_MARKERS[label],
            linewidths=0.25, edgecolors="white", label=f"{label}. {LABEL_NAMES[label]}",
        )
    ax.set_title(title, fontsize=11, weight="semibold")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if show_legend:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)


def choose_representatives(x: np.ndarray, clusters: np.ndarray, count: int = 3):
    selected = {}
    normalized = Normalizer().fit_transform(x)
    for cluster in np.sort(np.unique(clusters)):
        idx = np.flatnonzero(clusters == cluster)
        centroid = normalized[idx].mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        distance = 1 - normalized[idx] @ centroid
        selected[int(cluster)] = idx[np.argsort(distance)[:count]].tolist()
    return selected


def thumbnail(path: str, size=(260, 180)) -> Image.Image:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def save_figure(fig, stem: Path, dpi=240):
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")


def pretty_setup(row: pd.Series, n: int) -> str:
    preprocessing = {
        "raw": "raw features",
        "l2": "L2 normalization",
        "l2_pca50": "L2 + PCA-50",
    }[row["preprocessing"]]
    algorithm = {
        "kmeans": "K-means",
        "agglomerative_cosine": "cosine agglomerative",
        "gmm": "diagonal GMM",
    }[row["algorithm"]]
    return f"{preprocessing} + {algorithm} | ARI={row['ari']:.3f}, n={n}"


def build_visualizations(
    feature_root: Path,
    benchmark_root: Path,
    output_root: Path,
    model_names: list[str],
):
    output_root.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="paper", font_scale=1.05)
    manifest, matrices = load_common_features(feature_root, model_names)
    y_true = manifest["label"].to_numpy(int)
    benchmark = pd.read_csv(benchmark_root / "clustering_benchmark.csv", encoding="utf-8-sig")
    best = (
        benchmark.loc[benchmark["k"] == 10]
        .sort_values("ari", ascending=False)
        .groupby("encoder", as_index=False)
        .first()
        .set_index("encoder")
    )
    results, assignments, target_diagnostics = {}, [], []
    temple_ids = pd.factorize(manifest["temple"].astype(str))[0]

    for model_name in model_names:
        row = best.loc[model_name]
        x_cluster = transform_features(matrices[model_name], row["preprocessing"])
        predicted = cluster_labels(x_cluster, row["algorithm"], 10)
        mapping, aligned = hungarian_align(y_true, predicted)
        points = embed_2d(Normalizer().fit_transform(matrices[model_name]))
        results[model_name] = {
            "row": row, "x": x_cluster, "predicted": predicted,
            "aligned": aligned, "mapping": mapping, "points": points,
        }
        target_diagnostics.extend(
            [
                {
                    "encoder": model_name,
                    "target": "Expert functional label",
                    "ari": adjusted_rand_score(y_true, predicted),
                    "ami": adjusted_mutual_info_score(y_true, predicted),
                },
                {
                    "encoder": model_name,
                    "target": "Temple identity",
                    "ari": adjusted_rand_score(temple_ids, predicted),
                    "ami": adjusted_mutual_info_score(temple_ids, predicted),
                },
            ]
        )
        for i, record in manifest.iterrows():
            assignments.append(
                {
                    "encoder": model_name,
                    "filepath": record["filepath"],
                    "resolved_path": record["resolved_path"],
                    "temple": record["temple"],
                    "true_label": int(y_true[i]),
                    "true_label_name": LABEL_NAMES[int(y_true[i])],
                    "raw_cluster": int(predicted[i]),
                    "aligned_label": int(aligned[i]),
                    "aligned_label_name": LABEL_NAMES[int(aligned[i])],
                    "umap_x": float(points[i, 0]),
                    "umap_y": float(points[i, 1]),
                }
            )

        display_name = MODEL_DISPLAY[model_name]
        setup = pretty_setup(row, len(y_true))
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), constrained_layout=True)
        scatter_by_label(axes[0], points, y_true, "Expert functional labels")
        scatter_by_label(axes[1], points, aligned, "AI clusters after label alignment", show_legend=True)
        fig.suptitle(f"{display_name}: expert labels versus best 10-cluster solution", fontsize=14, weight="bold")
        fig.text(0.5, -0.01, setup + ". UMAP changes only the display; metrics use the original feature space.",
                 ha="center", fontsize=9, color="#4A4A4A")
        save_figure(fig, output_root / f"{model_name}_labels_vs_clusters")
        plt.close(fig)

        matrix = confusion_matrix(y_true, aligned, labels=LABEL_ORDER, normalize="true") * 100
        fig, ax = plt.subplots(figsize=(10.5, 8.2), constrained_layout=True)
        annotations = np.where(matrix >= 5, np.rint(matrix).astype(int).astype(str), "")
        sns.heatmap(
            matrix, cmap="Blues", vmin=0, vmax=100, annot=annotations, fmt="",
            linewidths=0.45, linecolor="white", cbar_kws={"label": "Share of true class (%)"}, ax=ax,
        )
        names = [f"{label}. {LABEL_NAMES[label]}" for label in LABEL_ORDER]
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(names, rotation=0, fontsize=8)
        ax.set_xlabel("Aligned AI cluster"); ax.set_ylabel("Expert label")
        ax.set_title(f"{display_name}: normalized label–cluster composition\n{setup}", fontsize=12, weight="semibold")
        save_figure(fig, output_root / f"{model_name}_aligned_confusion")
        plt.close(fig)

        representatives = choose_representatives(x_cluster, predicted, count=3)
        fig, axes = plt.subplots(10, 3, figsize=(10.5, 23), constrained_layout=True)
        for row_index, cluster in enumerate(sorted(representatives)):
            mapped = mapping[cluster]
            for col_index, image_index in enumerate(representatives[cluster]):
                ax = axes[row_index, col_index]
                ax.imshow(thumbnail(manifest.iloc[image_index]["resolved_path"]))
                true_label = int(y_true[image_index])
                ax.set_title(
                    f"True: {true_label}. {LABEL_NAMES[true_label]}", fontsize=8,
                    color=LABEL_COLORS[true_label], weight="semibold",
                )
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color(LABEL_COLORS[mapped]); spine.set_linewidth(2)
            axes[row_index, 0].set_ylabel(
                f"AI C{cluster + 1}\n→ {mapped}. {LABEL_NAMES[mapped]}",
                rotation=0, ha="right", va="center", fontsize=8, labelpad=10,
            )
        fig.suptitle(
            f"{display_name}: three centroid-nearest images per AI cluster\n{setup}",
            fontsize=14, weight="bold",
        )
        fig.savefig(output_root / f"{model_name}_cluster_exemplars.png", dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    assignments_df = pd.DataFrame(assignments)
    assignments_df.to_csv(output_root / "best_cluster_assignments.csv", index=False, encoding="utf-8-sig")
    diagnostics_df = pd.DataFrame(target_diagnostics)
    diagnostics_df.to_csv(output_root / "cluster_target_diagnostics.csv", index=False, encoding="utf-8-sig")

    plot_diagnostics = diagnostics_df.copy()
    plot_diagnostics["encoder"] = plot_diagnostics["encoder"].map(MODEL_DISPLAY)
    fig, ax = plt.subplots(figsize=(9.2, 4.8), constrained_layout=True)
    sns.barplot(
        data=plot_diagnostics, y="encoder", x="ami", hue="target",
        palette={"Expert functional label": "#4E79A7", "Temple identity": "#F28E2B"}, ax=ax,
    )
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlim(0, max(0.45, plot_diagnostics["ami"].max() + 0.05))
    ax.set_xlabel("Adjusted mutual information with AI clusters")
    ax.set_ylabel("")
    ax.set_title(
        "Do AI clusters follow function or temple identity?",
        fontsize=12, weight="bold", loc="left", pad=28,
    )
    ax.text(
        0, 1.01, f"Best 10-cluster setup per encoder, chance-adjusted agreement, n={len(y_true)}",
        transform=ax.transAxes, fontsize=9, color="#4A4A4A",
    )
    ax.legend(title="Comparison target", frameon=False, loc="upper right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8)
    sns.despine(ax=ax)
    save_figure(fig, output_root / "clusters_function_vs_temple")
    plt.close(fig)

    fig, axes = plt.subplots(2, len(model_names), figsize=(16, 8.8))
    for col, model_name in enumerate(model_names):
        result = results[model_name]
        scatter_by_label(axes[0, col], result["points"], y_true, MODEL_DISPLAY[model_name])
        scatter_by_label(axes[1, col], result["points"], result["aligned"], MODEL_DISPLAY[model_name])
        axes[0, col].text(0.02, 0.02, "Expert labels", transform=axes[0, col].transAxes, fontsize=8, weight="bold")
        axes[1, col].text(0.02, 0.02, "Aligned AI clusters", transform=axes[1, col].transAxes, fontsize=8, weight="bold")
    handles = [
        plt.Line2D([], [], color=LABEL_COLORS[label], marker=LABEL_MARKERS[label], linestyle="None",
                   markersize=6, label=f"{label}. {LABEL_NAMES[label]}")
        for label in LABEL_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=5, frameon=False, fontsize=8)
    fig.suptitle(
        "Expert labels versus each encoder’s best 10-cluster solution",
        fontsize=15, weight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.105,
        f"Common available subset: n={len(y_true)}, {manifest.temple.nunique()} temples. Coordinates are encoder-specific UMAP projections; compare overlap within columns only.",
        ha="center", fontsize=9, color="#4A4A4A",
    )
    fig.subplots_adjust(left=0.025, right=0.99, top=0.90, bottom=0.17, wspace=0.035, hspace=0.12)
    save_figure(fig, output_root / "all_encoders_labels_vs_best_clusters")
    plt.close(fig)
    return best.reset_index(), assignments_df, diagnostics_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", type=Path, default=Path("encoded_features"))
    parser.add_argument("--benchmark-root", type=Path, default=Path("outputs/foundation-benchmark"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/foundation-benchmark/cluster-visualizations"))
    parser.add_argument("--models", nargs="+", default=list(MODEL_DISPLAY))
    args = parser.parse_args()
    best, assignments, diagnostics = build_visualizations(
        args.feature_root, args.benchmark_root, args.output_root, args.models
    )
    print(best[["encoder", "preprocessing", "algorithm", "ari", "nmi"]].to_string(index=False))
    print(diagnostics.to_string(index=False))
    print(f"Saved {len(assignments)} aligned assignment rows to {args.output_root}")


if __name__ == "__main__":
    main()
