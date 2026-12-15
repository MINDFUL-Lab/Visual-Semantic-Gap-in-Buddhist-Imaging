"""Detail-preserving, resumable feature extraction for the BUDDA dataset.

This pipeline deliberately writes to a new cache. It corrects EXIF orientation,
preserves the full image in a neutral-padded global view, and adds five native-
resolution local crops. Per-view features are saved so aggregation choices can
be re-evaluated without running the encoders again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm.auto import tqdm


MODEL_SPECS = {
    # Same checkpoints as the first benchmark, but with corrected/detail-aware input.
    "clip_vit_b32_detail224": {
        "checkpoint": "openai/clip-vit-base-patch32",
        "kind": "clip",
        "input_size": 224,
    },
    "siglip_base_p16_detail224": {
        "checkpoint": "google/siglip-base-patch16-224",
        "kind": "siglip",
        "input_size": 224,
    },
    "dinov2_base_detail518": {
        "checkpoint": "facebook/dinov2-base",
        "kind": "dinov2",
        "input_size": 518,
    },
    "resnet50_v2_detail224": {
        "checkpoint": "torchvision/resnet50/IMAGENET1K_V2",
        "kind": "resnet50",
        "input_size": 224,
    },
    # Recommended higher-detail checkpoints/variants.
    "clip_vit_b16_detail224": {
        "checkpoint": "openai/clip-vit-base-patch16",
        "kind": "clip",
        "input_size": 224,
    },
    "siglip_base_p16_detail384": {
        "checkpoint": "google/siglip-base-patch16-384",
        "kind": "siglip",
        "input_size": 384,
    },
    "dinov2_registers_base_detail518": {
        "checkpoint": "facebook/dinov2-with-registers-base",
        "kind": "dinov2",
        "input_size": 518,
    },
    "resnet50_v2_detail384": {
        "checkpoint": "torchvision/resnet50/IMAGENET1K_V2",
        "kind": "resnet50",
        "input_size": 384,
    },
}

VIEW_NAMES = np.asarray(
    ["global_pad", "center", "top_left", "top_right", "bottom_left", "bottom_right"],
    dtype=str,
)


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
            from transformers import AutoImageProcessor, AutoModel, AutoProcessor, CLIPModel, SiglipModel

            if self.kind == "clip":
                full_processor = AutoProcessor.from_pretrained(self.checkpoint)
                self.processor = full_processor.image_processor
                self.model = CLIPModel.from_pretrained(self.checkpoint)
            elif self.kind == "siglip":
                full_processor = AutoProcessor.from_pretrained(self.checkpoint)
                self.processor = full_processor.image_processor
                self.model = SiglipModel.from_pretrained(self.checkpoint)
            elif self.kind == "dinov2":
                self.processor = AutoImageProcessor.from_pretrained(self.checkpoint)
                self.model = AutoModel.from_pretrained(self.checkpoint)
            else:  # pragma: no cover
                raise ValueError(self.kind)
            self.mean = tuple(float(value) for value in self.processor.image_mean)
            self.std = tuple(float(value) for value in self.processor.image_std)

        self.model.eval().to(self.device)

    @property
    def fill(self) -> tuple[int, int, int]:
        return tuple(int(round(value * 255)) for value in self.mean)

    def _pixels(self, views: list[Image.Image]) -> torch.Tensor:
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


def cached_paths(model_dir: Path) -> set[str]:
    found: set[str] = set()
    for shard in sorted((model_dir / "shards").glob("*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            found.update(data["filepath"].astype(str).tolist())
    return found


def write_shard(
    model_dir: Path,
    records: pd.DataFrame,
    descriptors: dict[str, np.ndarray],
    shard_number: int,
) -> Path:
    target_dir = model_dir / "shards"
    target_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "source_index": records["source_index"].to_numpy(np.int64),
        "filepath": records["filepath"].astype(str).to_numpy(dtype=str),
        "resolved_path": records["resolved_path"].astype(str).to_numpy(dtype=str),
        "label": records["label"].to_numpy(np.int64),
        "temple": records["temple"].astype(str).to_numpy(dtype=str),
        "view_names": VIEW_NAMES,
    }
    for descriptor_name, view_features in descriptors.items():
        aggregated = aggregate_views(view_features)
        for aggregation_name, values in aggregated.items():
            payload[f"{descriptor_name}__{aggregation_name}"] = values
    target = target_dir / f"shard_{shard_number:05d}.npz"
    np.savez_compressed(target, **payload)
    return target


def consolidate(model_dir: Path) -> tuple[int, dict[str, list[int]]]:
    shards = sorted((model_dir / "shards").glob("*.npz"))
    if not shards:
        return 0, {}
    rows: dict[str, dict[str, np.ndarray | int | str]] = {}
    feature_keys: list[str] = []
    for shard in shards:
        with np.load(shard, allow_pickle=False) as data:
            if not feature_keys:
                feature_keys = [key for key in data.files if "__" in key]
            for index, filepath in enumerate(data["filepath"].astype(str)):
                rows[filepath] = {
                    "source_index": int(data["source_index"][index]),
                    "resolved_path": str(data["resolved_path"][index]),
                    "label": int(data["label"][index]),
                    "temple": str(data["temple"][index]),
                    **{key: data[key][index].copy() for key in feature_keys},
                }
    ordered = sorted(rows.items(), key=lambda item: int(item[1]["source_index"]))
    payload: dict[str, np.ndarray] = {
        "source_index": np.asarray([row[1]["source_index"] for row in ordered], dtype=np.int64),
        "filepath": np.asarray([row[0] for row in ordered], dtype=str),
        "resolved_path": np.asarray([row[1]["resolved_path"] for row in ordered], dtype=str),
        "label": np.asarray([row[1]["label"] for row in ordered], dtype=np.int64),
        "temple": np.asarray([row[1]["temple"] for row in ordered], dtype=str),
        "view_names": VIEW_NAMES,
    }
    shapes: dict[str, list[int]] = {}
    for key in feature_keys:
        payload[key] = np.stack([row[1][key] for row in ordered]).astype(np.float32)
        shapes[key] = list(payload[key].shape)
    np.savez_compressed(model_dir / "features_detail.npz", **payload)
    return len(ordered), shapes


def extract_model(
    model_name: str,
    manifest: pd.DataFrame,
    output_root: Path,
    image_batch_size: int,
    limit: int | None,
    device: torch.device,
    amp: bool,
) -> None:
    model_dir = output_root / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    cached = cached_paths(model_dir)
    pending = manifest.loc[
        manifest["status"].eq("available") & ~manifest["filepath"].isin(cached)
    ].copy()
    if limit is not None:
        pending = pending.head(limit)
    print(f"{model_name}: {len(cached)} cached; {len(pending)} pending")
    if pending.empty and (model_dir / "features_detail.npz").exists():
        return

    encoder = LoadedEncoder(model_name, device, amp)
    next_shard = len(list((model_dir / "shards").glob("*.npz"))) + 1
    failures: list[dict[str, str]] = []
    for start in tqdm(range(0, len(pending), image_batch_size), desc=model_name):
        batch = pending.iloc[start : start + image_batch_size]
        valid_records = []
        all_views: list[Image.Image] = []
        for _, record in batch.iterrows():
            try:
                with Image.open(record["resolved_path"]) as source:
                    all_views.extend(make_views(source, encoder.input_size, encoder.fill))
                valid_records.append(record)
            except Exception as exc:
                failures.append({"filepath": str(record["filepath"]), "error": repr(exc)})
        if not valid_records:
            continue
        encoded = encoder.encode(all_views)
        descriptors = {
            name: tensor.detach().float().cpu().numpy().reshape(len(valid_records), len(VIEW_NAMES), -1)
            for name, tensor in encoded.items()
        }
        write_shard(model_dir, pd.DataFrame(valid_records), descriptors, next_shard)
        next_shard += 1

    count, shapes = consolidate(model_dir)
    if failures:
        pd.DataFrame(failures).to_csv(model_dir / "failed_images.csv", index=False, encoding="utf-8-sig")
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
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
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
    print(f"{model_name}: consolidated {count} images -> {model_dir / 'features_detail.npz'}")
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("clip_embeddings_export.xlsx"))
    parser.add_argument("--raw-root", type=Path, default=Path("..") / "budda-data-16")
    parser.add_argument("--output-root", type=Path, default=Path("encoded_features_detail"))
    parser.add_argument("--models", nargs="+", choices=MODEL_SPECS, default=list(MODEL_SPECS))
    parser.add_argument("--image-batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--amp", choices=["auto", "off"], default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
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
    sys.exit(main())
