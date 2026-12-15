"""Extract an upright, padded full frame and five local crops per image.

Cache all six views so their aggregation can be changed without re-encoding.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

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
from .models import DETAIL_MODELS as MODEL_SPECS

if TYPE_CHECKING:
    import torch


VIEW_NAMES = np.asarray(
    ["global_pad", "center", "top_left", "top_right", "bottom_left", "bottom_right"],
    dtype=str,
)


def centered_square_box(width: int, height: int) -> tuple[int, int, int, int]:
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return left, top, left + side, top + side


def local_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    side = max(1, min(width, height) // 2)
    return [
        centered_square_box(width, height),
        (0, 0, side, side),
        (width - side, 0, width, side),
        (0, height - side, side, height),
        (width - side, height - side, width, height),
    ]


def make_views(image: Image.Image, size: int, fill: tuple[int, int, int]) -> list[Image.Image]:
    upright = ImageOps.exif_transpose(image).convert("RGB")
    contained = ImageOps.contain(upright, (size, size), method=Image.Resampling.BICUBIC)
    global_view = Image.new("RGB", (size, size), fill)
    global_view.paste(contained, ((size - contained.width) // 2, (size - contained.height) // 2))
    local_views = [
        upright.crop(box).resize((size, size), Image.Resampling.BICUBIC)
        for box in local_boxes(*upright.size)
    ]
    return [global_view, *local_views]


def aggregate_views(view_features: np.ndarray) -> dict[str, np.ndarray]:
    """Aggregate [images, views, dim] while preserving every normalized view."""
    norms = np.linalg.norm(view_features, axis=2, keepdims=True).clip(min=1e-12)
    normalized_views = view_features / norms
    global_features = normalized_views[:, 0]
    local_mean = normalized_views[:, 1:].mean(axis=1)
    local_mean /= np.linalg.norm(local_mean, axis=1, keepdims=True).clip(min=1e-12)
    view_mean = normalized_views.mean(axis=1)
    view_mean /= np.linalg.norm(view_mean, axis=1, keepdims=True).clip(min=1e-12)
    global_local = np.concatenate([global_features, local_mean], axis=1)
    global_local /= np.linalg.norm(global_local, axis=1, keepdims=True).clip(min=1e-12)
    return {
        "view_features": normalized_views.astype(np.float32),
        "global_features": global_features.astype(np.float32),
        "local_mean_features": local_mean.astype(np.float32),
        "view_mean_features": view_mean.astype(np.float32),
        "global_local_features": global_local.astype(np.float32),
    }


class LoadedEncoder:
    def __init__(self, model_name: str, device: torch.device, amp: bool):
        import torch

        spec = MODEL_SPECS[model_name]
        self.model_name = model_name
        self.checkpoint = spec["checkpoint"]
        self.kind = spec["kind"]
        self.input_size = int(spec["input_size"])
        self.device = device
        self.amp = amp and device.type == "cuda"
        self.processor = None
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

        if self.kind == "resnet50":
            from torchvision.models import ResNet50_Weights, resnet50

            weights = ResNet50_Weights.IMAGENET1K_V2
            self.mean = tuple(float(value) for value in weights.transforms().mean)
            self.std = tuple(float(value) for value in weights.transforms().std)
            self.model = resnet50(weights=weights)
            self.model.fc = torch.nn.Identity()
        else:
            processor, self.model = load_transformer(self.kind, self.checkpoint)
            self.processor = processor if self.kind == "dinov2" else processor.image_processor
            self.mean = tuple(float(value) for value in self.processor.image_mean)
            self.std = tuple(float(value) for value in self.processor.image_std)

        self.model.eval().to(self.device)

    @property
    def fill(self) -> tuple[int, int, int]:
        return tuple(int(round(value * 255)) for value in self.mean)

    def _pixels(self, views: list[Image.Image]) -> torch.Tensor:
        import torch

        if self.kind == "resnet50":
            arrays = []
            mean = torch.tensor(self.mean).view(3, 1, 1)
            std = torch.tensor(self.std).view(3, 1, 1)
            for image in views:
                array = np.asarray(image, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(array).permute(2, 0, 1)
                arrays.append((tensor - mean) / std)
            return torch.stack(arrays).to(self.device, non_blocking=True)
        return self.processor(
            images=views,
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        ).pixel_values.to(self.device, non_blocking=True)

    def encode(self, views: list[Image.Image]) -> dict[str, torch.Tensor]:
        import torch

        pixels = self._pixels(views)
        context = torch.autocast("cuda", dtype=torch.float16) if self.amp else nullcontext()
        with torch.inference_mode(), context:
            if self.kind == "clip":
                output = self.model.vision_model(pixel_values=pixels)
                vision_pool = output.pooler_output
                projected = self.model.visual_projection(vision_pool)
                return {"projected": projected, "vision_pool": vision_pool}
            if self.kind == "siglip":
                output = self.model.vision_model(pixel_values=pixels)
                return {"vision_pool": output.pooler_output}
            if self.kind == "dinov2":
                output = self.model(pixel_values=pixels, output_hidden_states=True)
                register_count = int(getattr(self.model.config, "num_register_tokens", 0))
                patch_start = 1 + register_count
                cls = output.last_hidden_state[:, 0]
                patch_mean = output.last_hidden_state[:, patch_start:].mean(dim=1)
                last4_cls = torch.cat([hidden[:, 0] for hidden in output.hidden_states[-4:]], dim=1)
                return {
                    "cls": cls,
                    "cls_patchmean": torch.cat([cls, patch_mean], dim=1),
                    "last4_cls_patchmean": torch.cat([last4_cls, patch_mean], dim=1),
                }
            if self.kind == "resnet50":
                return {"avgpool": self.model(pixels)}
        raise ValueError(self.kind)  # pragma: no cover


def write_shard(
    model_dir: Path,
    records: pd.DataFrame,
    descriptors: dict[str, np.ndarray],
    shard_number: int,
) -> Path:
    payload = {**record_arrays(records), "view_names": VIEW_NAMES}
    for descriptor_name, view_features in descriptors.items():
        for aggregation_name, values in aggregate_views(view_features).items():
            payload[f"{descriptor_name}__{aggregation_name}"] = values
    return save_shard(model_dir, shard_number, payload)


def consolidate(model_dir: Path) -> tuple[int, dict[str, list[int]]]:
    arrays = consolidated_rows(model_dir)
    if not arrays:
        return 0, {}
    shapes = {key: list(array.shape) for key, array in arrays.items() if "__" in key}
    np.savez_compressed(model_dir / "features_detail.npz", **arrays, view_names=VIEW_NAMES)
    return len(arrays["filepath"]), shapes


def extract_model(
    model_name: str,
    manifest: pd.DataFrame,
    output_root: Path,
    image_batch_size: int,
    limit: int | None,
    device: torch.device,
    amp: bool,
) -> None:
    import torch

    model_dir = output_root / model_name
    pending = pending_rows(model_dir, manifest, limit)
    if pending.empty and (model_dir / "features_detail.npz").exists():
        return

    encoder = LoadedEncoder(model_name, device, amp)
    prepare = partial(make_views, size=encoder.input_size, fill=encoder.fill)
    for number, records, views in image_batches(model_dir, pending, image_batch_size, prepare):
        encoded = encoder.encode(views)
        descriptors = {
            name: tensor.detach().float().cpu().numpy().reshape(len(records), len(VIEW_NAMES), -1)
            for name, tensor in encoded.items()
        }
        write_shard(model_dir, records, descriptors, number)

    count, shapes = consolidate(model_dir)
    metadata = {
        "model_name": model_name,
        **MODEL_SPECS[model_name],
        "feature_count": count,
        "feature_shapes": shapes,
        "view_names": VIEW_NAMES.tolist(),
        "view_protocol": {
            "orientation": "PIL.ImageOps.exif_transpose before RGB conversion",
            "global": "whole image, aspect preserved, neutral-mean padding to square",
            "local": "center square plus four half-short-side corner squares",
            "resampling": "bicubic",
            "aggregation": "per-view L2; save global, local mean, all-view mean, and global+local concat",
        },
        "device": str(device),
        "amp": "float16" if amp and device.type == "cuda" else "off",
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }
    write_metadata(model_dir, metadata)
    print(f"{model_name}: consolidated {count} images -> {model_dir / 'features_detail.npz'}")
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = extraction_parser(__doc__, MODEL_SPECS, "encoded_features_detail")
    parser.add_argument("--image-batch-size", type=int, default=4)
    parser.add_argument("--amp", choices=["auto", "off"], default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = select_device(args.device)
    amp = args.amp == "auto" and device.type == "cuda"
    manifest = resolve_manifest(args.manifest, args.raw_root, args.output_root)
    orientation_counts: dict[int, int] = {}
    for path in manifest.loc[manifest["status"].eq("available"), "resolved_path"]:
        with Image.open(path) as image:
            orientation = int(image.getexif().get(274, 1))
        orientation_counts[orientation] = orientation_counts.get(orientation, 0) + 1
    print(
        f"Manifest={len(manifest)} available={manifest['status'].eq('available').sum()} "
        f"missing={manifest['status'].ne('available').sum()} device={device} amp={amp} "
        f"EXIF-orientation={orientation_counts}"
    )
    for model_name in args.models:
        extract_model(
            model_name,
            manifest,
            args.output_root,
            args.image_batch_size,
            args.limit,
            device,
            amp,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
