"""Compare legacy and detail-preserving cached features on the fixed BUDDA subset.

The script is intentionally cache-only: it never invokes an encoder. It aligns
every candidate by canonical manifest filepath, evaluates ontology agreement at
four and ten classes, and saves the exact winning predictions for inspection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vietbuddha import ROOT
from vietbuddha.benchmarks.common import (
    align_features,
    cluster_labels,
    clustering_grid,
    load_npz,
    run_grouped_probes,
    transform_features,
)
from vietbuddha.ontology import SEMANTIC_PARENT_MAP, map_leaf_labels
from vietbuddha.plots.benchmarks import plot_best_confusions, plot_cluster_montages, plot_improvement


BASELINE_NAMES = {
    "openai_clip_vit_b32": "CLIP B/32 legacy",
    "siglip_base_patch16_224": "SigLIP B/16@224 legacy",
    "dinov2_base": "DINOv2-B legacy",
    "resnet50_imagenet1k_v2": "ResNet-50 legacy",
}


def discover_candidates(
    baseline_root: Path, detail_root: Path
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Return aligned manifest, candidate matrices, and candidate metadata."""
    stores: dict[str, tuple[dict[str, np.ndarray], str]] = {}
    metadata_rows: list[dict[str, str | int]] = []
    for directory, display in BASELINE_NAMES.items():
        path = baseline_root / directory / "features.npz"
        if not path.exists():
            continue
        data = load_npz(path)
        candidate = display
        stores[candidate] = (data, "features")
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
            stores[candidate] = (data, key)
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
    manifest, matrices = align_features(detail_root / "manifest.csv", stores)
    return manifest, matrices, pd.DataFrame(metadata_rows)


def run_cluster_grid(matrices: dict[str, np.ndarray], y10: np.ndarray) -> pd.DataFrame:
    targets = {
        4: ("semantic_parent4", map_leaf_labels(y10, SEMANTIC_PARENT_MAP)),
        10: ("expert_leaf_10", y10),
    }
    rows = []
    for index, (candidate, raw) in enumerate(matrices.items(), start=1):
        print(f"clustering [{index}/{len(matrices)}] {candidate}", flush=True)
        rows.extend({"candidate": candidate, **row} for row in clustering_grid(raw, targets))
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, default=ROOT / "encoded_features")
    parser.add_argument("--detail-root", type=Path, default=ROOT / "encoded_features_detail")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/detail-feature-benchmark")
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
        "parent_target": "proposed four-parent ontology",
    }
    (args.output_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
