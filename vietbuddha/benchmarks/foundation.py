"""Benchmark cached foundation-model features on the fixed BUDDA manifest.

This module never scans arbitrary raw images: it only uses rows in the saved
manifest and the intersection present in every requested feature cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import Normalizer

from vietbuddha import ROOT
from vietbuddha.benchmarks.common import (
    ALGORITHMS,
    MODEL_DISPLAY,
    cluster_labels,
    clustering_grid,
    load_common_features,
    run_grouped_probes,
    transform_features,
)
from vietbuddha.features.models import BASELINE_MODELS
from vietbuddha.ontology import HISTORICAL_GROUP4_MAP, LEAF_LABEL_NAMES, map_leaf_labels
from vietbuddha.plots.benchmarks import plot_foundation


LABEL_NAMES = LEAF_LABEL_NAMES

PROMPTS = {
    1: {
        "en": ["a photograph of a temple entrance", "the gateway of a Theravada Buddhist temple"],
        "vi": ["ảnh chụp lối vào chùa", "cổng của một ngôi chùa Phật giáo Nam Tông"],
    },
    2: {
        "en": ["a photograph of a vihara", "the main worship hall of a Theravada Buddhist temple"],
        "vi": ["ảnh chụp chánh điện", "chánh điện của một ngôi chùa Phật giáo Nam Tông"],
    },
    3: {
        "en": ["a photograph of a Buddhist stupa", "a stupa at a Theravada Buddhist temple"],
        "vi": ["ảnh chụp bảo tháp Phật giáo", "bảo tháp tại một ngôi chùa Phật giáo Nam Tông"],
    },
    4: {
        "en": ["a photograph of a Buddhist shrine", "a shrine at a Theravada Buddhist temple"],
        "vi": ["ảnh chụp điện thờ Phật giáo", "điện thờ tại một ngôi chùa Phật giáo Nam Tông"],
    },
    5: {
        "en": ["a photograph of another temple hall", "a secondary hall at a Buddhist temple"],
        "vi": ["ảnh chụp một điện khác trong chùa", "một hội trường phụ tại chùa Phật giáo"],
    },
    6: {
        "en": ["a photograph of a funerary monument", "a memorial monument at a Buddhist temple"],
        "vi": ["ảnh chụp công trình tang lễ", "công trình tưởng niệm tại một ngôi chùa Phật giáo"],
    },
    7: {
        "en": ["a photograph of a Buddhist statue", "a sacred statue at a Theravada Buddhist temple"],
        "vi": ["ảnh chụp tượng Phật", "tượng thờ tại một ngôi chùa Phật giáo Nam Tông"],
    },
    9: {
        "en": ["a photograph of a Buddhist mural or picture", "religious wall art at a Buddhist temple"],
        "vi": ["ảnh chụp tranh tường hoặc tranh Phật giáo", "tranh tôn giáo trên tường chùa"],
    },
    10: {
        "en": ["a photograph of another Buddhist symbolic item", "a religious symbol at a Buddhist temple"],
        "vi": ["ảnh chụp một biểu tượng Phật giáo khác", "biểu tượng tôn giáo tại một ngôi chùa Phật giáo"],
    },
    11: {
        "en": ["a photograph showing the overall temple layout", "a wide view of a Buddhist temple complex"],
        "vi": ["ảnh chụp bố cục tổng thể của ngôi chùa", "toàn cảnh quần thể chùa Phật giáo"],
    },
}


def prompt_table() -> pd.DataFrame:
    """Return the exact zero-shot text queries in a reviewable long table."""
    rows = []
    for label, language_queries in PROMPTS.items():
        for language, queries in language_queries.items():
            for template_index, query in enumerate(queries, start=1):
                rows.append(
                    {
                        "leaf_id": label,
                        "leaf_name": LABEL_NAMES[label],
                        "language": language,
                        "template_index": template_index,
                        "query_text": query,
                        "query_role": "class text prototype component",
                    }
                )
    return pd.DataFrame(rows)


def run_clustering(matrices: dict[str, np.ndarray], y10: np.ndarray) -> pd.DataFrame:
    targets = {
        10: ("expert_leaf_10", y10),
        4: ("historical_group4_reproduction_only", map_leaf_labels(y10, HISTORICAL_GROUP4_MAP)),
    }
    return pd.DataFrame(
        {"encoder": model_name, **row}
        for model_name, raw in matrices.items()
        for row in clustering_grid(raw, targets)
    )


def run_natural_k(matrices: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for model_name, raw in matrices.items():
        x = transform_features(raw, "l2_pca50")
        for algorithm in ALGORITHMS:
            for k in range(2, 16):
                labels = cluster_labels(x, algorithm, k)
                row = {
                    "encoder": model_name,
                    "preprocessing": "l2_pca50",
                    "algorithm": algorithm,
                    "k": k,
                    "silhouette": silhouette_score(x, labels),
                    "calinski_harabasz": calinski_harabasz_score(x, labels),
                    "davies_bouldin": davies_bouldin_score(x, labels),
                    "bic": np.nan,
                    "stability_ari": np.nan,
                }
                if algorithm == "gmm":
                    row["bic"] = GaussianMixture(
                        n_components=k, covariance_type="diag", n_init=5, random_state=42
                    ).fit(x).bic(x)
                if algorithm == "kmeans":
                    alternatives = [cluster_labels(x, "kmeans", k, seed) for seed in range(5)]
                    row["stability_ari"] = np.mean(
                        [adjusted_rand_score(alternatives[0], other) for other in alternatives[1:]]
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def run_hdbscan(matrices: dict[str, np.ndarray], y: np.ndarray) -> pd.DataFrame:
    rows = []
    for model_name, raw in matrices.items():
        x = transform_features(raw, "l2_pca50")
        for min_cluster_size in [5, 10, 20, 30]:
            labels = HDBSCAN(
                min_cluster_size=min_cluster_size,
                metric="euclidean",
                cluster_selection_method="eom",
                copy=False,
            ).fit_predict(x)
            non_noise = labels >= 0
            n_clusters = len(set(labels[non_noise]))
            silhouette = np.nan
            if non_noise.sum() > n_clusters > 1:
                silhouette = silhouette_score(x[non_noise], labels[non_noise])
            rows.append(
                {
                    "encoder": model_name,
                    "preprocessing": "l2_pca50",
                    "min_cluster_size": min_cluster_size,
                    "n_clusters": n_clusters,
                    "noise_fraction": float((~non_noise).mean()),
                    "silhouette_non_noise": silhouette,
                    "ari_including_noise": adjusted_rand_score(y, labels),
                    "nmi_including_noise": normalized_mutual_info_score(y, labels),
                }
            )
    return pd.DataFrame(rows)


def _cached_text_features(
    path: Path, inventory: dict[str, np.ndarray], expected_dim: int
) -> np.ndarray | None:
    """Use a saved text matrix only when its rows match the complete prompt inventory."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as cache:
            if not all(np.array_equal(cache[key], values) for key, values in inventory.items()):
                return None
            vectors = cache["features"]
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        return None
    if (
        vectors.shape != (len(inventory["prompt"]), expected_dim)
        or not np.issubdtype(vectors.dtype, np.floating)
        or not np.isfinite(vectors).all()
    ):
        return None
    return vectors


def zero_shot_text_features(
    model_name: str, feature_root: Path, device: str = "cpu", *, expected_dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read aligned text embeddings or encode the prompts on a cache miss."""
    table = prompt_table()
    inventory = {
        "label": table["leaf_id"].to_numpy(dtype=np.int64),
        "language": table["language"].to_numpy(dtype=str),
        "prompt": table["query_text"].to_numpy(dtype=str),
    }
    path = feature_root / model_name / "text_prompt_features.npz"
    cached = _cached_text_features(path, inventory, expected_dim)
    if cached is not None:
        return cached, inventory["label"], inventory["language"]

    import torch
    from transformers import AutoProcessor, CLIPModel, SiglipModel

    checkpoint = BASELINE_MODELS[model_name]["checkpoint"]
    processor = AutoProcessor.from_pretrained(checkpoint)
    model_class = {"clip": CLIPModel, "siglip": SiglipModel}[BASELINE_MODELS[model_name]["kind"]]
    model = model_class.from_pretrained(checkpoint).eval().to(device)
    prompts = inventory["prompt"].tolist()
    tokens = processor(text=prompts, padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        vectors = model.get_text_features(**{k: v.to(device) for k, v in tokens.items()})
    if not isinstance(vectors, torch.Tensor):
        vectors = vectors.pooler_output
    vectors = vectors.detach().float().cpu().numpy()
    if vectors.shape != (len(prompts), expected_dim) or not np.isfinite(vectors).all():
        raise ValueError(f"Text features for {model_name} are invalid or incompatible with image features")
    np.savez_compressed(path, features=vectors, **inventory)
    return vectors, inventory["label"], inventory["language"]


def run_zero_shot(
    matrices: dict[str, np.ndarray], y: np.ndarray, feature_root: Path, device: str = "cpu"
) -> pd.DataFrame:
    rows = []
    class_order = np.asarray(list(LABEL_NAMES), dtype=np.int64)
    for model_name in ["openai_clip_vit_b32", "siglip_base_patch16_224"]:
        if model_name not in matrices:
            continue
        text, prompt_labels, languages = zero_shot_text_features(
            model_name, feature_root, device, expected_dim=matrices[model_name].shape[1]
        )
        image = Normalizer().fit_transform(matrices[model_name])
        text = Normalizer().fit_transform(text)
        for language in ["en", "vi", "en+vi"]:
            selected_languages = [language] if language != "en+vi" else ["en", "vi"]
            prototypes = []
            for label in class_order:
                mask = (prompt_labels == label) & np.isin(languages, selected_languages)
                prototype = text[mask].mean(axis=0, keepdims=True)
                prototypes.append(Normalizer().fit_transform(prototype)[0])
            predicted = class_order[np.argmax(image @ np.stack(prototypes).T, axis=1)]
            rows.append(
                {
                    "encoder": model_name,
                    "prompt_language": language,
                    "accuracy": accuracy_score(y, predicted),
                    "balanced_accuracy": balanced_accuracy_score(y, predicted),
                    "macro_f1": f1_score(y, predicted, average="macro", zero_division=0),
                }
            )
    return pd.DataFrame(rows)


def run_all(feature_root: Path, output: Path, model_names: list[str], include_zero_shot: bool = True):
    output.mkdir(parents=True, exist_ok=True)
    manifest, matrices = load_common_features(feature_root, model_names)
    y = manifest["label"].to_numpy(np.int64)
    groups = manifest["temple"].astype(str).to_numpy()
    clustering = run_clustering(matrices, y)
    natural_k = run_natural_k(matrices)
    hdbscan = run_hdbscan(matrices, y)
    probes, probe_folds, probe_per_class = run_grouped_probes(matrices, y, groups)
    clustering.to_csv(output / "clustering_benchmark.csv", index=False, encoding="utf-8-sig")
    natural_k.to_csv(output / "natural_k_benchmark.csv", index=False, encoding="utf-8-sig")
    hdbscan.to_csv(output / "hdbscan_benchmark.csv", index=False, encoding="utf-8-sig")
    probes.to_csv(output / "grouped_probe_summary.csv", index=False, encoding="utf-8-sig")
    probe_folds.to_csv(output / "grouped_probe_folds.csv", index=False, encoding="utf-8-sig")
    probe_per_class.to_csv(output / "grouped_probe_per_class.csv", index=False, encoding="utf-8-sig")
    prompt_table().to_csv(output / "zero_shot_prompts.csv", index=False, encoding="utf-8-sig")
    zero_shot = pd.DataFrame()
    if include_zero_shot:
        zero_shot = run_zero_shot(matrices, y, feature_root)
        zero_shot.to_csv(output / "zero_shot_bilingual.csv", index=False, encoding="utf-8-sig")
    plot_foundation(clustering, natural_k, probes, output)
    summary = {
        "analysis_scope": "partial common subset" if len(manifest) < 577 else "full fixed manifest",
        "n_images": len(manifest),
        "n_temples": int(manifest["temple"].nunique()),
        "n_classes": int(manifest["label"].nunique()),
        "models": model_names,
        "warning": "Do not use partial-subset metrics as final paper results." if len(manifest) < 577 else "",
    }
    (output / "benchmark_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest, clustering, natural_k, probes, probe_folds, zero_shot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", type=Path, default=ROOT / "encoded_features")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "foundation-benchmark")
    parser.add_argument("--models", nargs="+", default=list(MODEL_DISPLAY))
    parser.add_argument("--skip-zero-shot", action="store_true")
    args = parser.parse_args()
    run_all(args.feature_root, args.output, args.models, not args.skip_zero_shot)


if __name__ == "__main__":
    main()
