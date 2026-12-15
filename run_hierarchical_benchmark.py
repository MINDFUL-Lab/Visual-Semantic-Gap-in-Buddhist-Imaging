"""Evaluate a proposed four-parent hierarchy over the fixed expert labels.

The parent mapping is an analytical proposal and must be
validated by the architectural annotators before it is treated as ground truth.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from run_foundation_benchmark import (
    cluster_labels,
    load_common_features,
    transform_features,
)
from ontology import SEMANTIC_PARENT_MAP, map_leaf_labels


ROOT = Path(__file__).resolve().parent
FEATURE_ROOT = ROOT / "encoded_features"
OUTPUT = ROOT / "outputs" / "foundation-benchmark"
MODELS = [
    "openai_clip_vit_b32",
    "siglip_base_patch16_224",
    "dinov2_base",
    "resnet50_imagenet1k_v2",
]
DISPLAY = {
    "openai_clip_vit_b32": "CLIP ViT-B/32",
    "siglip_base_patch16_224": "SigLIP Base",
    "dinov2_base": "DINOv2 Base",
    "resnet50_imagenet1k_v2": "ResNet-50",
}

def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest, matrices = load_common_features(FEATURE_ROOT, MODELS)
    target = map_leaf_labels(manifest["label"].to_numpy(), SEMANTIC_PARENT_MAP)
    rows = []
    for encoder, raw in matrices.items():
        for preprocessing in ["raw", "l2", "l2_pca50"]:
            features = transform_features(raw, preprocessing)
            for algorithm in ["kmeans", "agglomerative_cosine", "gmm"]:
                predicted = cluster_labels(features, algorithm, 4)
                rows.append(
                    {
                        "encoder": encoder,
                        "preprocessing": preprocessing,
                        "algorithm": algorithm,
                        "k": 4,
                        "target_definition": "semantic_parent4",
                        "ari_parent": adjusted_rand_score(target, predicted),
                        "ami_parent": adjusted_mutual_info_score(target, predicted),
                        "n_images": len(target),
                        "n_temples": manifest["temple"].nunique(),
                        "status": "proposed hierarchy; expert validation pending",
                    }
                )

    results = pd.DataFrame(rows).sort_values(
        ["encoder", "ari_parent"], ascending=[True, False]
    )
    results.to_csv(OUTPUT / "hierarchical_ontology_benchmark.csv", index=False)
    best = results.groupby("encoder", as_index=False).first()
    best.to_csv(OUTPUT / "hierarchical_ontology_best.csv", index=False)

    order = best.sort_values("ari_parent")["encoder"].tolist()
    plot = best.set_index("encoder").loc[order]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    bars = ax.barh(
        [DISPLAY[name] for name in order],
        plot["ari_parent"],
        color="#4477AA",
        edgecolor="white",
    )
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    ax.set_xlim(0, max(0.45, plot["ari_parent"].max() + 0.08))
    ax.set_xlabel("Adjusted Rand index with proposed parent ontology")
    ax.set_title("Four-parent hierarchical ontology recovery", loc="left", weight="bold")
    ax.text(
        0,
        1.02,
        f"Best configuration per encoder on the common subset, n={len(manifest)}",
        transform=ax.transAxes,
        color="#555555",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT / "hierarchical_ontology_best.png", dpi=220)
    fig.savefig(OUTPUT / "hierarchical_ontology_best.pdf")
    plt.close(fig)
    print(best[["encoder", "preprocessing", "algorithm", "ari_parent", "ami_parent"]])


if __name__ == "__main__":
    main()
