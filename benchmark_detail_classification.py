"""Supervised diagnostics for cached detail-aware BUDDA representations.

Reports two deliberately separate protocols: stratified within-domain
cross-validation and leave-one-temple-out generalization. The former must not be
presented as evidence of transfer to unseen temples.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC, SVC


def read_matrix(path: Path, key: str, ordered_paths: list[str]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        lookup = {value: index for index, value in enumerate(data["filepath"].astype(str))}
        # Read a compressed array once, then reorder it by the manifest.
        matrix = data[key][[lookup[value] for value in ordered_paths]].astype(np.float32)
    return matrix.reshape(len(ordered_paths), -1)


def l2_rows(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12, None)


def load_features(root: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    manifest = pd.read_csv(
        root / "outputs" / "detail-feature-benchmark" / "evaluation_manifest.csv",
        encoding="utf-8-sig",
    ).sort_values("source_index")
    paths = manifest["filepath"].astype(str).tolist()
    detail = root / "encoded_features_detail"
    legacy = root / "encoded_features"
    matrices = {
        "DINOv2 legacy": read_matrix(legacy / "dinov2_base" / "features.npz", "features", paths),
        "DINOv2-518 class+patch, view mean": read_matrix(
            detail / "dinov2_base_detail518" / "features_detail.npz",
            "cls_patchmean__view_mean_features",
            paths,
        ),
        "DINOv2-registers-518 class, global+local": read_matrix(
            detail / "dinov2_registers_base_detail518" / "features_detail.npz",
            "cls__global_local_features",
            paths,
        ),
        "DINOv2-518 ordered six-view class+patch": read_matrix(
            detail / "dinov2_base_detail518" / "features_detail.npz",
            "cls_patchmean__view_features",
            paths,
        ),
        "DINOv2-registers ordered six-view class+patch": read_matrix(
            detail / "dinov2_registers_base_detail518" / "features_detail.npz",
            "cls_patchmean__view_features",
            paths,
        ),
        "CLIP-B16 vision, global+local": read_matrix(
            detail / "clip_vit_b16_detail224" / "features_detail.npz",
            "vision_pool__global_local_features",
            paths,
        ),
        "SigLIP-384 vision, global": read_matrix(
            detail / "siglip_base_p16_detail384" / "features_detail.npz",
            "vision_pool__global_features",
            paths,
        ),
    }
    fusion_names = [
        "DINOv2-518 class+patch, view mean",
        "DINOv2-registers-518 class, global+local",
        "CLIP-B16 vision, global+local",
        "SigLIP-384 vision, global",
    ]
    matrices["Four-encoder detail fusion"] = np.concatenate(
        [l2_rows(matrices[name]) for name in fusion_names], axis=1
    ).astype(np.float32)
    return manifest.reset_index(drop=True), matrices


def classifiers() -> dict[str, object]:
    return {
        "balanced_logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42),
        ),
        "linear_svm": make_pipeline(
            Normalizer(), LinearSVC(C=1.0, class_weight="balanced", dual="auto", random_state=42)
        ),
        "rbf_svm": make_pipeline(
            Normalizer(), SVC(C=10.0, gamma="scale", kernel="rbf", class_weight="balanced")
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=500,
            class_weight="balanced",
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
    }


def evaluate(
    matrices: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows, fold_rows = [], []
    protocols = {
        "stratified_3fold": list(StratifiedKFold(3, shuffle=True, random_state=42).split(y, y)),
        "leave_one_temple_out": list(LeaveOneGroupOut().split(y, y, groups)),
    }
    for feature_name, matrix in matrices.items():
        for classifier_name, estimator in classifiers().items():
            for protocol, splits in protocols.items():
                print(feature_name, classifier_name, protocol, flush=True)
                true_all, predicted_all = [], []
                for fold_index, (train, test) in enumerate(splits):
                    estimator.fit(matrix[train], y[train])
                    predicted = estimator.predict(matrix[test])
                    true_all.extend(y[test])
                    predicted_all.extend(predicted)
                    fold_rows.append(
                        {
                            "features": feature_name,
                            "classifier": classifier_name,
                            "protocol": protocol,
                            "fold": fold_index,
                            "held_out_temple": groups[test][0] if protocol == "leave_one_temple_out" else "",
                            "n_test": len(test),
                            "accuracy": accuracy_score(y[test], predicted),
                            "balanced_accuracy": balanced_accuracy_score(y[test], predicted),
                            "macro_f1": f1_score(y[test], predicted, average="macro", zero_division=0),
                        }
                    )
                summary_rows.append(
                    {
                        "features": feature_name,
                        "dimension": matrix.shape[1],
                        "classifier": classifier_name,
                        "protocol": protocol,
                        "accuracy": accuracy_score(true_all, predicted_all),
                        "balanced_accuracy": balanced_accuracy_score(true_all, predicted_all),
                        "macro_f1": f1_score(true_all, predicted_all, average="macro", zero_division=0),
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(fold_rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/detail-classification"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    manifest, matrices = load_features(root)
    summary, folds = evaluate(
        matrices,
        manifest["label"].to_numpy(np.int64),
        manifest["temple"].astype(str).to_numpy(),
    )
    summary.to_csv(args.output_dir / "classification_summary.csv", index=False)
    folds.to_csv(args.output_dir / "classification_folds.csv", index=False, encoding="utf-8-sig")
    print(summary.sort_values(["protocol", "accuracy"], ascending=[True, False]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
