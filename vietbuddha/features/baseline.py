"""Single-view extraction using each model's standard image transform."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from PIL import Image

from .common import (
    consolidated_rows,
    extraction_parser,
    image_batches,
    load_transformer,
    pending_rows,
    record_arrays,
    resolve_manifest,
    save_shard,
    select_device,
    write_metadata,
)
from .models import BASELINE_MODELS as MODEL_SPECS

if TYPE_CHECKING:
    import torch


def load_encoder(model_name: str, device: torch.device):
    import torch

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

    processor, model = load_transformer(kind, checkpoint)
    model.eval().to(device)

    def encode(images: list[Image.Image]) -> torch.Tensor:
        inputs = processor(images=images, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        if kind == "dinov2":
            return model(**inputs).pooler_output
        output = model.get_image_features(**inputs)
        return output if isinstance(output, torch.Tensor) else output.pooler_output

    return model, encode, {"processor_class": processor.__class__.__name__}


def write_shard(model_dir: Path, records: pd.DataFrame, features: np.ndarray, number: int) -> Path:
    payload = {"features": features.astype(np.float32), **record_arrays(records)}
    return save_shard(model_dir, number, payload)


def consolidate(model_dir: Path) -> tuple[int, int]:
    arrays = consolidated_rows(model_dir)
    if not arrays:
        return 0, 0
    np.savez_compressed(model_dir / "features.npz", **arrays)
    return arrays["features"].shape


def extract_model(
    model_name: str,
    manifest: pd.DataFrame,
    output_root: Path,
    batch_size: int,
    limit: int | None,
    device: torch.device,
) -> None:
    import torch

    model_dir = output_root / model_name
    pending = pending_rows(model_dir, manifest, limit)
    if pending.empty and (model_dir / "features.npz").exists() and (model_dir / "metadata.json").exists():
        print(f"{model_name}: cache complete for all currently available manifest rows; skipping model load")
        return

    model, encode, processor_info = load_encoder(model_name, device)
    batches = image_batches(model_dir, pending, batch_size, lambda source: [source.convert("RGB")])
    for number, records, images in batches:
        with torch.inference_mode():
            features = encode(images).detach().float().cpu().numpy()
        write_shard(model_dir, records, features, number)

    count, feature_dim = consolidate(model_dir)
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
        "processor": processor_info,
    }
    write_metadata(model_dir, metadata)
    del model
    print(f"{model_name}: consolidated {count} x {feature_dim} into {model_dir / 'features.npz'}")


def parse_args() -> argparse.Namespace:
    parser = extraction_parser(__doc__, MODEL_SPECS, "encoded_features")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = select_device(args.device)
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
    raise SystemExit(main())
