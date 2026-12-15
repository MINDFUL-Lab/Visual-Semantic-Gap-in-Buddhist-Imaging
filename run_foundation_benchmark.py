"""Benchmark cached foundation-model features on the fixed BUDDA manifest.

This module never scans arbitrary raw images: it only uses rows in the saved
manifest and the intersection present in every requested feature cache.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    f1_score,
    homogeneity_score,
    normalized_mutual_info_score,
    recall_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from ontology import HISTORICAL_GROUP4_MAP, LEAF_LABEL_NAMES, map_leaf_labels

warnings.filterwarnings(
    "ignore", message="y_pred contains classes not in y_true", category=UserWarning
)


LABEL_NAMES = LEAF_LABEL_NAMES
ORIGINAL_TO_GROUP4 = HISTORICAL_GROUP4_MAP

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


def load_common_features(feature_root: Path, model_names: list[str]):
    loaded = {}
    common: set[str] | None = None
    for name in model_names:
        with np.load(feature_root / name / "features.npz", allow_pickle=False) as data:
            loaded[name] = {key: data[key].copy() for key in data.files}
        paths = set(loaded[name]["filepath"].astype(str))
        common = paths if common is None else common & paths
    manifest = pd.read_csv(feature_root / "manifest.csv", encoding="utf-8-sig")
    manifest = manifest.loc[manifest["filepath"].isin(common)].sort_values("source_index")
    ordered_paths = manifest["filepath"].astype(str).tolist()
    matrices = {}
    for name, data in loaded.items():
        index = {path: i for i, path in enumerate(data["filepath"].astype(str))}
        matrices[name] = np.stack([data["features"][index[path]] for path in ordered_paths]).astype(np.float32)
    return manifest.reset_index(drop=True), matrices


def transform_features(x: np.ndarray, mode: str) -> np.ndarray:
    normalized = Normalizer().fit_transform(x)
    if mode == "raw":
        return x
    if mode == "l2":
        return normalized
    if mode == "l2_pca50":
        n_components = min(50, normalized.shape[1], normalized.shape[0] - 1)
        return PCA(n_components=n_components, whiten=False, random_state=42).fit_transform(normalized)
    raise ValueError(mode)


def cluster_labels(x: np.ndarray, algorithm: str, k: int, seed: int = 42) -> np.ndarray:
    if algorithm == "kmeans":
        return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
    if algorithm == "agglomerative_cosine":
        return AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(x)
    if algorithm == "gmm":
        return GaussianMixture(n_components=k, covariance_type="diag", n_init=5, random_state=seed).fit_predict(x)
    raise ValueError(algorithm)


def cluster_metrics(y: np.ndarray, predicted: np.ndarray, x: np.ndarray) -> dict:
    return {
        "ari": adjusted_rand_score(y, predicted),
        "nmi": normalized_mutual_info_score(y, predicted),
        "homogeneity": homogeneity_score(y, predicted),
        "completeness": completeness_score(y, predicted),
        "silhouette": silhouette_score(x, predicted) if len(np.unique(predicted)) > 1 else np.nan,
    }


def run_clustering(matrices: dict[str, np.ndarray], y10: np.ndarray) -> pd.DataFrame:
    rows = []
    y4 = map_leaf_labels(y10, HISTORICAL_GROUP4_MAP)
    for model_name, raw in matrices.items():
        for preprocessing in ["raw", "l2", "l2_pca50"]:
            x = transform_features(raw, preprocessing)
            for algorithm in ["kmeans", "agglomerative_cosine", "gmm"]:
                for k, target in [(10, y10), (4, y4)]:
                    predicted = cluster_labels(x, algorithm, k)
                    rows.append(
                        {
                            "encoder": model_name,
                            "preprocessing": preprocessing,
                            "algorithm": algorithm,
                            "k": k,
                            "target_definition": (
                                "expert_leaf_10" if k == 10 else "historical_group4_reproduction_only"
                            ),
                            **cluster_metrics(target, predicted, x),
                        }
                    )
    return pd.DataFrame(rows)


def run_natural_k(matrices: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for model_name, raw in matrices.items():
        x = transform_features(raw, "l2_pca50")
        for algorithm in ["kmeans", "agglomerative_cosine", "gmm"]:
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


def run_grouped_probes(
    matrices: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary, folds, per_class = [], [], []
    logo = LeaveOneGroupOut()
    for model_name, x in matrices.items():
        for classifier in ["balanced_logistic", "cosine_5nn"]:
            true_all, predicted_all = [], []
            for train, test in logo.split(x, y, groups):
                if classifier == "balanced_logistic":
                    estimator = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42),
                    )
                else:
                    estimator = make_pipeline(Normalizer(), KNeighborsClassifier(n_neighbors=5, metric="cosine"))
                estimator.fit(x[train], y[train])
                predicted = estimator.predict(x[test])
                true_all.extend(y[test]); predicted_all.extend(predicted)
                folds.append(
                    {
                        "encoder": model_name,
                        "classifier": classifier,
                        "held_out_temple": str(groups[test][0]),
                        "n_test": len(test),
                        "accuracy": accuracy_score(y[test], predicted),
                        "balanced_accuracy": balanced_accuracy_score(y[test], predicted),
                        "macro_f1": f1_score(y[test], predicted, average="macro", zero_division=0),
                    }
                )
            summary.append(
                {
                    "encoder": model_name,
                    "classifier": classifier,
                    "accuracy": accuracy_score(true_all, predicted_all),
                    "balanced_accuracy": balanced_accuracy_score(true_all, predicted_all),
                    "macro_f1": f1_score(true_all, predicted_all, average="macro", zero_division=0),
                }
            )
            recalls = recall_score(
                true_all, predicted_all, labels=list(LABEL_NAMES), average=None, zero_division=0
            )
            per_class.extend(
                {
                    "encoder": model_name,
                    "classifier": classifier,
                    "label": label,
                    "label_name": LABEL_NAMES[label],
                    "recall": recall,
                }
                for label, recall in zip(LABEL_NAMES, recalls)
            )
    return pd.DataFrame(summary), pd.DataFrame(folds), pd.DataFrame(per_class)


def zero_shot_text_features(model_name: str, feature_root: Path, device: torch.device):
    from transformers import AutoProcessor, CLIPModel, SiglipModel

    checkpoint = {
        "openai_clip_vit_b32": "openai/clip-vit-base-patch32",
        "siglip_base_patch16_224": "google/siglip-base-patch16-224",
    }[model_name]
    processor = AutoProcessor.from_pretrained(checkpoint)
    model_class = CLIPModel if model_name.startswith("openai_clip") else SiglipModel
    model = model_class.from_pretrained(checkpoint).eval().to(device)
    labels, languages, prompts = [], [], []
    for label in LABEL_NAMES:
        for language in ["en", "vi"]:
            for prompt in PROMPTS[label][language]:
                labels.append(label); languages.append(language); prompts.append(prompt)
    tokens = processor(text=prompts, padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        vectors = model.get_text_features(**{k: v.to(device) for k, v in tokens.items()})
    if not isinstance(vectors, torch.Tensor):
        vectors = vectors.pooler_output
    vectors = vectors.detach().float().cpu().numpy()
    np.savez_compressed(
        feature_root / model_name / "text_prompt_features.npz",
        features=vectors.astype(np.float32),
        label=np.asarray(labels, dtype=np.int64),
        language=np.asarray(languages, dtype=str),
        prompt=np.asarray(prompts, dtype=str),
    )
    del model
    return vectors, np.asarray(labels), np.asarray(languages)


def run_zero_shot(
    matrices: dict[str, np.ndarray], y: np.ndarray, feature_root: Path, device: torch.device
) -> pd.DataFrame:
    rows = []
    class_order = np.asarray(list(LABEL_NAMES), dtype=np.int64)
    for model_name in ["openai_clip_vit_b32", "siglip_base_patch16_224"]:
        if model_name not in matrices:
            continue
        text, prompt_labels, languages = zero_shot_text_features(model_name, feature_root, device)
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


def make_figures(clustering: pd.DataFrame, natural_k: pd.DataFrame, probes: pd.DataFrame, output: Path):
    sns.set_theme(style="whitegrid", context="talk")
    best = clustering.sort_values("ari", ascending=False).groupby(["encoder", "k"], as_index=False).first()
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(data=best, x="encoder", y="ari", hue="k", ax=ax)
    ax.set_title("Best adjusted Rand index by encoder and ontology granularity")
    ax.tick_params(axis="x", rotation=20); fig.tight_layout()
    fig.savefig(output / "best_clustering_ari.png", dpi=200); plt.close(fig)

    km = natural_k.loc[natural_k["algorithm"] == "kmeans"]
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.lineplot(data=km, x="k", y="silhouette", hue="encoder", marker="o", ax=ax)
    ax.axvline(10, color="black", linestyle="--", linewidth=1, label="expert k=10")
    ax.set_title("Natural-k diagnostic on L2 + PCA50 features"); fig.tight_layout()
    fig.savefig(output / "natural_k_silhouette.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(data=probes, x="encoder", y="balanced_accuracy", hue="classifier", ax=ax)
    ax.axhline(0.1, color="black", linestyle="--", linewidth=1)
    ax.set_title("Leave-one-temple-out generalization"); ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(output / "grouped_probe_balanced_accuracy.png", dpi=200); plt.close(fig)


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
        zero_shot = run_zero_shot(matrices, y, feature_root, torch.device("cpu"))
        zero_shot.to_csv(output / "zero_shot_bilingual.csv", index=False, encoding="utf-8-sig")
    make_figures(clustering, natural_k, probes, output)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-root", type=Path, default=Path("encoded_features"))
    parser.add_argument("--output", type=Path, default=Path("outputs") / "foundation-benchmark")
    parser.add_argument("--models", nargs="+", default=[
        "openai_clip_vit_b32", "siglip_base_patch16_224", "dinov2_base", "resnet50_imagenet1k_v2"
    ])
    parser.add_argument("--skip-zero-shot", action="store_true")
    args = parser.parse_args()
    run_all(args.feature_root, args.output, args.models, not args.skip_zero_shot)


if __name__ == "__main__":
    main()
