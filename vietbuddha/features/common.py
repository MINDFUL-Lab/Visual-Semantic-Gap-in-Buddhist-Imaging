"""Shared manifest, input batching and cache handling for both feature protocols."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from vietbuddha import ROOT

if TYPE_CHECKING:
    import torch


def extraction_parser(description: str, models: dict, output: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--manifest", type=Path, default=ROOT / "private/manifest.xlsx")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "private/images")
    parser.add_argument("--output-root", type=Path, default=ROOT / output)
    parser.add_argument("--models", nargs="+", choices=models, default=list(models))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--limit", type=int, help="Limit newly encoded rows per model for testing")
    return parser


def select_device(requested: str) -> torch.device:
    import torch

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def load_transformer(kind: str, checkpoint: str):
    """Load matching processors and encoders before protocol-specific preprocessing."""
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor, CLIPModel, SiglipModel

    if kind == "dinov2":
        return AutoImageProcessor.from_pretrained(checkpoint), AutoModel.from_pretrained(checkpoint)
    if kind in {"clip", "siglip"}:
        model_class = CLIPModel if kind == "clip" else SiglipModel
        return AutoProcessor.from_pretrained(checkpoint), model_class.from_pretrained(checkpoint)
    raise ValueError(kind)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_manifest(manifest_xlsx: Path, raw_root: Path, output_root: Path) -> pd.DataFrame:
    """Resolve each manifest row to its flattened temple folder and record availability."""
    source = pd.read_excel(manifest_xlsx, usecols=["filepath", "label"])
    if source.empty or source.isna().any().any():
        raise ValueError("The manifest requires a filepath and label for every row.")
    source["filepath"] = source["filepath"].astype(str).str.replace("\\", "/", regex=False)
    if not source["filepath"].is_unique:
        raise ValueError("Duplicate filepaths in the manifest would reuse image features.")
    rows = []
    for source_index, row in source.reset_index(drop=True).iterrows():
        canonical = row["filepath"]
        parts = PurePosixPath(canonical).parts
        if len(parts) < 3 or ".." in parts or ":" in canonical or canonical.startswith("/"):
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
    if resolved.duplicated(["temple", "filename"]).any():
        raise ValueError("Each filename must be unique within its temple folder.")
    if not resolved["status"].eq("available").any():
        raise FileNotFoundError(f"No manifest images found under {raw_root}. Check --raw-root.")
    output_root.mkdir(parents=True, exist_ok=True)
    resolved.to_csv(output_root / "manifest.csv", index=False, encoding="utf-8-sig")
    resolved.loc[resolved["status"] != "available"].to_csv(
        output_root / "missing_images.csv", index=False, encoding="utf-8-sig"
    )
    return resolved


def cached_paths(model_dir: Path) -> set[str]:
    cached: set[str] = set()
    for shard in sorted((model_dir / "shards").glob("*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            cached.update(data["filepath"].astype(str).tolist())
    return cached


def pending_rows(model_dir: Path, manifest: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    model_dir.mkdir(parents=True, exist_ok=True)
    cached = cached_paths(model_dir)
    pending = manifest.loc[manifest["status"].eq("available") & ~manifest["filepath"].isin(cached)]
    if limit is not None:
        pending = pending.head(limit)
    print(f"{model_dir.name}: {len(cached)} cached; {len(pending)} pending")
    return pending


def image_batches(
    model_dir: Path,
    pending: pd.DataFrame,
    batch_size: int,
    prepare: Callable[[Image.Image], list[Image.Image]],
) -> Iterator[tuple[int, pd.DataFrame, list[Image.Image]]]:
    """Yield a shard number, one row per valid image, and the flattened views."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    numbers = (int(path.stem.removeprefix("shard_")) for path in (model_dir / "shards").glob("shard_*.npz"))
    number = max(numbers, default=0)
    failures = []
    for start in tqdm(range(0, len(pending), batch_size), desc=model_dir.name):
        batch = pending.iloc[start : start + batch_size]
        valid_rows, views = [], []
        for _, record in batch.iterrows():
            try:
                with Image.open(record["resolved_path"]) as source:
                    views.extend(prepare(source))
                valid_rows.append(record)
            except Exception as exc:
                failures.append({"filepath": record["filepath"], "error": repr(exc)})
        if valid_rows:
            number += 1
            yield number, pd.DataFrame(valid_rows), views
    if failures:
        pd.DataFrame(failures).to_csv(model_dir / "failed_images.csv", index=False, encoding="utf-8-sig")


def record_arrays(records: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "source_index": records["source_index"].to_numpy(np.int64),
        "filepath": records["filepath"].astype(str).to_numpy(dtype=str),
        "resolved_path": records["resolved_path"].astype(str).to_numpy(dtype=str),
        "label": records["label"].to_numpy(np.int64),
        "temple": records["temple"].astype(str).to_numpy(dtype=str),
    }


def save_shard(model_dir: Path, number: int, arrays: dict[str, np.ndarray]) -> Path:
    target = model_dir / "shards" / f"shard_{number:05d}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    return target


def consolidated_rows(model_dir: Path) -> dict[str, np.ndarray]:
    """Read each compressed array once, keeping the latest row per path in manifest order."""
    rows = {}
    for shard in sorted((model_dir / "shards").glob("*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files if key != "view_names"}
        for index, filepath in enumerate(arrays["filepath"]):
            rows[filepath] = {key: values[index] for key, values in arrays.items()}
    if not rows:
        return {}
    ordered = sorted(rows.values(), key=lambda row: row["source_index"])
    return {key: np.asarray([row[key] for row in ordered]) for key in ordered[0]}


def write_metadata(model_dir: Path, metadata: dict) -> None:
    import torch

    metadata.update(
        python=platform.python_version(),
        torch=torch.__version__,
        updated_utc=datetime.now(timezone.utc).isoformat(),
    )
    try:
        import transformers

        metadata["transformers"] = transformers.__version__
    except ImportError:
        pass
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
