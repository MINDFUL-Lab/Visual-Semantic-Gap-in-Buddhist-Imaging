"""Resumable, provenance-aware image feature extraction for the BUDDA dataset.

The Excel embedding export is treated as the authoritative 577-image manifest.
Raw files are resolved by temple directory plus filename because the available
image copy is flattened relative to the category directories in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm


MODEL_SPECS = {
    "openai_clip_vit_b32": {
        "checkpoint": "openai/clip-vit-base-patch32",
        "kind": "clip",
    },
    "siglip_base_patch16_224": {
        "checkpoint": "google/siglip-base-patch16-224",
        "kind": "siglip",
    },
    "dinov2_base": {
        "checkpoint": "facebook/dinov2-base",
        "kind": "dinov2",
    },
    "resnet50_imagenet1k_v2": {
        "checkpoint": "torchvision/resnet50/IMAGENET1K_V2",
        "kind": "resnet50",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_manifest(manifest_xlsx: Path, raw_root: Path, output_root: Path) -> pd.DataFrame:
    source = pd.read_excel(manifest_xlsx, usecols=["filepath", "label"])
    rows = []
    for source_index, row in source.reset_index(drop=True).iterrows():
        canonical = str(row["filepath"]).replace("\\", "/")
        parts = PurePosixPath(canonical).parts
        if len(parts) < 3:
            raise ValueError(f"Unexpected manifest path: {canonical}")
        temple, category, filename = parts[0], parts[-2], parts[-1]
        candidate = raw_root / temple / filename
        available = candidate.is_file()
        rows.append(
            {
                "source_index": source_index,
                "filepath": canonical,
                "temple": temple,
                "category": category,
                "filename": filename,
                "label": int(row["label"]),
                "resolved_path": str(candidate.resolve()) if available else "",
                "status": "available" if available else "missing",
                "size_bytes": candidate.stat().st_size if available else pd.NA,
                "sha256": sha256_file(candidate) if available else "",
            }
        )
    resolved = pd.DataFrame(rows)
    output_root.mkdir(parents=True, exist_ok=True)
    resolved.to_csv(output_root / "manifest.csv", index=False, encoding="utf-8-sig")
    resolved.loc[resolved["status"] != "available"].to_csv(
        output_root / "missing_images.csv", index=False, encoding="utf-8-sig"
    )
    return resolved


def load_encoder(model_name: str, device: torch.device):
    spec = MODEL_SPECS[model_name]
    checkpoint, kind = spec["checkpoint"], spec["kind"]
    if kind == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.fc = torch.nn.Identity()
        model.eval().to(device)
        transform = weights.transforms()

        def encode(images: list[Image.Image]) -> torch.Tensor:
            pixels = torch.stack([transform(image) for image in images]).to(device)
            return model(pixels)

        return model, encode, {"processor": repr(transform)}

    from transformers import AutoImageProcessor, AutoModel, AutoProcessor, CLIPModel, SiglipModel

    if kind == "clip":
        processor = AutoProcessor.from_pretrained(checkpoint)
        model = CLIPModel.from_pretrained(checkpoint).eval().to(device)

        def encode(images: list[Image.Image]) -> torch.Tensor:
            inputs = processor(images=images, return_tensors="pt")
            output = model.get_image_features(**{k: v.to(device) for k, v in inputs.items()})
            return output if isinstance(output, torch.Tensor) else output.pooler_output

    elif kind == "siglip":
        processor = AutoProcessor.from_pretrained(checkpoint)
        model = SiglipModel.from_pretrained(checkpoint).eval().to(device)

        def encode(images: list[Image.Image]) -> torch.Tensor:
            inputs = processor(images=images, return_tensors="pt")
            output = model.get_image_features(**{k: v.to(device) for k, v in inputs.items()})
            return output if isinstance(output, torch.Tensor) else output.pooler_output

    elif kind == "dinov2":
        processor = AutoImageProcessor.from_pretrained(checkpoint)
        model = AutoModel.from_pretrained(checkpoint).eval().to(device)

        def encode(images: list[Image.Image]) -> torch.Tensor:
            inputs = processor(images=images, return_tensors="pt")
            outputs = model(**{k: v.to(device) for k, v in inputs.items()})
            return outputs.pooler_output

    else:  # pragma: no cover
        raise ValueError(kind)
    return model, encode, {"processor_class": processor.__class__.__name__}


def read_cached_shards(model_dir: Path) -> set[str]:
    cached: set[str] = set()
    for shard in sorted((model_dir / "shards").glob("*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            cached.update(data["filepath"].astype(str).tolist())
    return cached


def write_shard(model_dir: Path, records: pd.DataFrame, features: np.ndarray, number: int) -> Path:
    shard_dir = model_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    target = shard_dir / f"shard_{number:05d}.npz"
    np.savez_compressed(
        target,
        features=features.astype(np.float32),
        source_index=records["source_index"].to_numpy(np.int64),
        filepath=records["filepath"].astype(str).to_numpy(dtype=str),
        resolved_path=records["resolved_path"].astype(str).to_numpy(dtype=str),
        label=records["label"].to_numpy(np.int64),
        temple=records["temple"].astype(str).to_numpy(dtype=str),
    )
    return target


def consolidate(model_dir: Path) -> tuple[int, int]:
    collected: dict[str, dict] = {}
    for shard in sorted((model_dir / "shards").glob("*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            for i, filepath in enumerate(data["filepath"].astype(str)):
                collected[filepath] = {
                    "feature": data["features"][i],
                    "source_index": data["source_index"][i],
                    "resolved_path": data["resolved_path"][i],
                    "label": data["label"][i],
                    "temple": data["temple"][i],
                }
    ordered = sorted(collected.items(), key=lambda item: int(item[1]["source_index"]))
    if not ordered:
        return 0, 0
    features = np.stack([item[1]["feature"] for item in ordered]).astype(np.float32)
    np.savez_compressed(
        model_dir / "features.npz",
        features=features,
        source_index=np.asarray([item[1]["source_index"] for item in ordered], dtype=np.int64),
        filepath=np.asarray([item[0] for item in ordered], dtype=str),
        resolved_path=np.asarray([item[1]["resolved_path"] for item in ordered], dtype=str),
        label=np.asarray([item[1]["label"] for item in ordered], dtype=np.int64),
        temple=np.asarray([item[1]["temple"] for item in ordered], dtype=str),
    )
    return features.shape


def extract_model(
    model_name: str,
    manifest: pd.DataFrame,
    output_root: Path,
    batch_size: int,
    limit: int | None,
    device: torch.device,
) -> None:
    model_dir = output_root / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    cached = read_cached_shards(model_dir)
    pending = manifest.loc[
        (manifest["status"] == "available") & (~manifest["filepath"].isin(cached))
    ].copy()
    if limit is not None:
        pending = pending.head(limit)
    print(f"{model_name}: {len(cached)} cached; {len(pending)} pending")
    if pending.empty and (model_dir / "features.npz").exists() and (model_dir / "metadata.json").exists():
        print(f"{model_name}: cache complete for all currently available manifest rows; skipping model load")
        return
    model, encode, processor_info = load_encoder(model_name, device)
    existing_shards = list((model_dir / "shards").glob("*.npz"))
    shard_number = len(existing_shards)
    failures: list[dict] = []
    for start in tqdm(range(0, len(pending), batch_size), desc=model_name):
        batch = pending.iloc[start : start + batch_size]
        valid_rows, images = [], []
        for _, record in batch.iterrows():
            try:
                with Image.open(record["resolved_path"]) as source:
                    images.append(source.convert("RGB"))
                valid_rows.append(record)
            except Exception as exc:
                failures.append({"filepath": record["filepath"], "error": repr(exc)})
        if not images:
            continue
        with torch.inference_mode():
            features = encode(images).detach().float().cpu().numpy()
        shard_number += 1
        write_shard(model_dir, pd.DataFrame(valid_rows), features, shard_number)
    count, feature_dim = consolidate(model_dir)
    if failures:
        pd.DataFrame(failures).to_csv(model_dir / "failed_images.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "model_name": model_name,
        "checkpoint": MODEL_SPECS[model_name]["checkpoint"],
        "model_kind": MODEL_SPECS[model_name]["kind"],
        "feature_count": count,
        "feature_dim": feature_dim,
        "features_normalized": False,
        "manifest_rows": int(len(manifest)),
        "manifest_available": int((manifest["status"] == "available").sum()),
        "manifest_missing": int((manifest["status"] != "available").sum()),
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "processor": processor_info,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import transformers

        metadata["transformers"] = transformers.__version__
    except ImportError:
        pass
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    del model
    print(f"{model_name}: consolidated {count} x {feature_dim} into {model_dir / 'features.npz'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("clip_embeddings_export.xlsx"))
    parser.add_argument("--raw-root", type=Path, default=Path("..") / "budda-data-16")
    parser.add_argument("--output-root", type=Path, default=Path("encoded_features"))
    parser.add_argument("--models", nargs="+", choices=MODEL_SPECS, default=list(MODEL_SPECS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Limit newly encoded rows per model for testing")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    manifest = resolve_manifest(args.manifest, args.raw_root, args.output_root)
    print(
        f"Manifest: {len(manifest)} rows; "
        f"{(manifest.status == 'available').sum()} available; "
        f"{(manifest.status != 'available').sum()} missing; device={device}"
    )
    for model_name in args.models:
        extract_model(model_name, manifest, args.output_root, args.batch_size, args.limit, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
