"""Evaluate a proposed four-parent hierarchy over the fixed expert labels.

The parent mapping is an analytical proposal and must be
validated by the architectural annotators before it is treated as ground truth.
"""

import argparse

import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from vietbuddha import ROOT
from vietbuddha.benchmarks.common import (
    ALGORITHMS,
    MODEL_DISPLAY,
    PREPROCESSING,
    cluster_labels,
    load_common_features,
    transform_features,
)
from vietbuddha.ontology import SEMANTIC_PARENT_MAP, map_leaf_labels
from vietbuddha.plots.benchmarks import plot_parents


FEATURE_ROOT = ROOT / "encoded_features"
OUTPUT = ROOT / "outputs" / "foundation-benchmark"
MODELS = list(MODEL_DISPLAY)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest, matrices = load_common_features(FEATURE_ROOT, MODELS)
    target = map_leaf_labels(manifest["label"].to_numpy(), SEMANTIC_PARENT_MAP)
    rows = []
    for encoder, raw in matrices.items():
        for preprocessing in PREPROCESSING:
            features = transform_features(raw, preprocessing)
            for algorithm in ALGORITHMS:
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

    plot_parents(best, len(manifest), OUTPUT)
    print(best[["encoder", "preprocessing", "algorithm", "ari_parent", "ami_parent"]])


if __name__ == "__main__":
    main()
