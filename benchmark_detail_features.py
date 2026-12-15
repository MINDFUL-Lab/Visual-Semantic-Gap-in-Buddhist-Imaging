"""Compare legacy and detail-preserving cached features on the fixed BUDDA subset.

The script is intentionally cache-only: it never invokes an encoder. It aligns
every candidate by canonical manifest filepath, evaluates ontology agreement at
four and ten classes, and saves the exact winning predictions for inspection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment

from ontology import SEMANTIC_PARENT_MAP, SEMANTIC_PARENT_NAMES, map_leaf_labels

from run_foundation_benchmark import (
    LABEL_NAMES,
    cluster_labels,
    cluster_metrics,
    run_grouped_probes,
    transform_features,
)


BASELINE_NAMES = {
    "openai_clip_vit_b32": "CLIP B/32 legacy",
    "siglip_base_patch16_224": "SigLIP B/16@224 legacy",
    "dinov2_base": "DINOv2-B legacy",
    "resnet50_imagenet1k_v2": "ResNet-50 legacy",
}

# Two-level ontology shown in the paper.  Keep this separate from the inherited
# four-way consolidation in the legacy reproduction notebook: that historical
# mapping is useful for reproducing the original analysis but does not match the
# semantically named parent branches used in the revised study.
PROPOSED_ONTOLOGY_TO_PARENT4 = SEMANTIC_PARENT_MAP
PARENT4_NAMES = SEMANTIC_PARENT_NAMES


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def discover_candidates(
    baseline_root: Path, detail_root: Path
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Return aligned manifest, candidate matrices, and candidate metadata."""
    stores: list[tuple[str, str, str, dict[str, np.ndarray]]] = []
    metadata_rows: list[dict[str, str | int]] = []
    for directory, display in BASELINE_NAMES.items():
        path = baseline_root / directory / "features.npz"
        if not path.exists():
            continue
        data = load_npz(path)
        candidate = display
        stores.append((candidate, directory, "features", data))
        metadata_rows.append(
            {
                "candidate": candidate,
                "model_variant": directory,
                "descriptor": "legacy",
                "aggregation": "legacy",
                "dimension": int(data["features"].shape[1]),
                "protocol": "legacy",
            }
        )
    for model_dir in sorted(path for path in detail_root.iterdir() if path.is_dir()):
        path = model_dir / "features_detail.npz"
        if not path.exists():
            continue
        data = load_npz(path)
        for key in sorted(data):
            if "__" not in key or key.endswith("__view_features"):
                continue
            descriptor, aggregation = key.split("__", 1)
            short_aggregation = aggregation.removesuffix("_features")
            candidate = f"{model_dir.name} | {descriptor} | {short_aggregation}"
            stores.append((candidate, model_dir.name, key, data))
            metadata_rows.append(
                {
                    "candidate": candidate,
                    "model_variant": model_dir.name,
                    "descriptor": descriptor,
                    "aggregation": short_aggregation,
                    "dimension": int(data[key].shape[1]),
                    "protocol": "detail",
                }
            )
    if not stores:
        raise FileNotFoundError("No consolidated feature caches were found")

    common = set(stores[0][3]["filepath"].astype(str))
    for _, _, _, data in stores[1:]:
        common &= set(data["filepath"].astype(str))
    manifest = pd.read_csv(detail_root / "manifest.csv", encoding="utf-8-sig")
    manifest = manifest.loc[manifest["filepath"].isin(common)].sort_values("source_index")
    ordered = manifest["filepath"].astype(str).tolist()
    matrices: dict[str, np.ndarray] = {}
    for candidate, _, key, data in stores:
        lookup = {path: index for index, path in enumerate(data["filepath"].astype(str))}
        matrices[candidate] = np.stack([data[key][lookup[path]] for path in ordered]).astype(np.float32)
    return manifest.reset_index(drop=True), matrices, pd.DataFrame(metadata_rows)


def run_cluster_grid(matrices: dict[str, np.ndarray], y10: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    y4 = map_leaf_labels(y10, SEMANTIC_PARENT_MAP)
    for candidate_index, (candidate, raw) in enumerate(matrices.items(), start=1):
        print(f"clustering [{candidate_index}/{len(matrices)}] {candidate}", flush=True)
        for preprocessing in ("raw", "l2", "l2_pca50"):
            x = transform_features(raw, preprocessing)
            for algorithm in ("kmeans", "agglomerative_cosine", "gmm"):
                for k, target in ((4, y4), (10, y10)):
                    predicted = cluster_labels(x, algorithm, k)
                    rows.append(
                        {
                            "candidate": candidate,
                            "preprocessing": preprocessing,
                            "algorithm": algorithm,
                            "k": k,
                            "target_definition": (
                                "semantic_parent4" if k == 4 else "expert_leaf_10"
                            ),
                            **cluster_metrics(target, predicted, x),
                        }
                    )
    return pd.DataFrame(rows)


def select_best(cluster_results: pd.DataFrame) -> pd.DataFrame:
    ranked = cluster_results.sort_values(
        ["candidate", "k", "ari", "nmi", "silhouette"],
        ascending=[True, True, False, False, False],
    )
    return ranked.groupby(["candidate", "k"], as_index=False).first()


def save_winning_predictions(
    manifest: pd.DataFrame,
    matrices: dict[str, np.ndarray],
    best: pd.DataFrame,
    output_dir: Path,
) -> None:
    y10 = manifest["label"].to_numpy(np.int64)
    y4 = map_leaf_labels(y10, SEMANTIC_PARENT_MAP)
    overall = best.sort_values(["k", "ari", "nmi"], ascending=[True, False, False]).groupby("k").head(1)
    for row in overall.itertuples(index=False):
        x = transform_features(matrices[row.candidate], row.preprocessing)
        predicted = cluster_labels(x, row.algorithm, int(row.k))
        target = y4 if int(row.k) == 4 else y10
        frame = manifest[["source_index", "filepath", "resolved_path", "temple", "label"]].copy()
        frame["target_label"] = target
        frame["cluster"] = predicted
        frame.to_csv(output_dir / f"best_k{row.k}_assignments.csv", index=False, encoding="utf-8-sig")
        (output_dir / f"best_k{row.k}_setup.json").write_text(
            json.dumps(
                {
                    "candidate": row.candidate,
                    "preprocessing": row.preprocessing,
                    "algorithm": row.algorithm,
                    "ari": row.ari,
                    "nmi": row.nmi,
                    "homogeneity": row.homogeneity,
                    "completeness": row.completeness,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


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
        row_ind, col_ind = linear_sum_assignment(-matrix)
        ordered_clusters = [cluster_values[index] for index in col_ind]
        lookup = {cluster: index for index, cluster in enumerate(cluster_values)}
        ordered_matrix = matrix[:, [lookup[cluster] for cluster in ordered_clusters]]
        row_names = (
            [f"{label}: {LABEL_NAMES[label]}" for label in target_values]
            if k == 10
            else [PARENT4_NAMES[label] for label in target_values]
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", type=Path, default=Path("encoded_features"))
    parser.add_argument("--detail-root", type=Path, default=Path("encoded_features_detail"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/detail-feature-benchmark"))
    parser.add_argument("--skip-probes", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest, matrices, metadata = discover_candidates(args.baseline_root, args.detail_root)
    metadata.to_csv(args.output_dir / "feature_candidates.csv", index=False, encoding="utf-8-sig")
    manifest.to_csv(args.output_dir / "evaluation_manifest.csv", index=False, encoding="utf-8-sig")
    cluster_results = run_cluster_grid(matrices, manifest["label"].to_numpy(np.int64))
    cluster_results.to_csv(args.output_dir / "clustering_grid.csv", index=False)
    best = select_best(cluster_results)
    best.to_csv(args.output_dir / "best_by_candidate.csv", index=False)

    # A temple-held-out cosine probe is diagnostic only: it is not used to select
    # the unsupervised winner and therefore cannot inflate the clustering result.
    if not args.skip_probes:
        best_with_meta = best.merge(metadata, on="candidate", how="left")
        selected_detail = (
            best_with_meta.loc[
                best_with_meta["k"].eq(10) & best_with_meta["protocol"].eq("detail")
            ]
            .sort_values(["model_variant", "ari", "nmi"], ascending=[True, False, False])
            .groupby("model_variant", as_index=False)
            .head(1)["candidate"]
            .tolist()
        )
        selected_legacy = metadata.loc[metadata["protocol"].eq("legacy"), "candidate"].tolist()
        probe_names = selected_legacy + selected_detail
        probe_matrices = {name: matrices[name] for name in probe_names}
        pd.DataFrame({"candidate": probe_names}).to_csv(
            args.output_dir / "grouped_probe_candidates.csv", index=False
        )
        probe_summary, probe_folds, probe_per_class = run_grouped_probes(
            probe_matrices,
            manifest["label"].to_numpy(np.int64),
            manifest["temple"].astype(str).to_numpy(),
        )
        probe_summary.to_csv(args.output_dir / "grouped_probe_summary.csv", index=False)
        probe_folds.to_csv(args.output_dir / "grouped_probe_folds.csv", index=False)
        probe_per_class.to_csv(args.output_dir / "grouped_probe_per_class.csv", index=False)

    save_winning_predictions(manifest, matrices, best, args.output_dir)
    plot_improvement(best, metadata, args.output_dir)
    plot_best_confusions(manifest, args.output_dir)
    plot_cluster_montages(args.output_dir)
    summary = {
        "n_images": len(manifest),
        "n_temples": int(manifest["temple"].nunique()),
        "n_candidates": len(matrices),
        "selection_rule": "maximum ARI, with NMI and silhouette as deterministic tie-breakers",
        "parent_target": "proposed four-parent ontology shown in the paper",
    }
    (args.output_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
