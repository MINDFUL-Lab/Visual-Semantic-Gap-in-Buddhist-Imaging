"""Run each stage in its own process so encoder memory is released between stages."""

from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import subprocess
import sys

from vietbuddha import REPO, ROOT
from vietbuddha.features.models import BASELINE_MODELS, DETAIL_MODELS


BASELINE = ("encoded_features/manifest.csv",) + tuple(
    f"encoded_features/{model}/features.npz" for model in BASELINE_MODELS
)
MULTIVIEW = ("encoded_features_detail/manifest.csv",) + tuple(
    f"encoded_features_detail/{model}/features_detail.npz" for model in DETAIL_MODELS
)
DETAIL = "outputs/detail-feature-benchmark"
ROLES = "outputs/role-weight-fusion"
EVALUATION = f"{DETAIL}/evaluation_manifest.csv"
ALL_IMAGES = BASELINE + MULTIVIEW
PROBE_INPUTS = (
    EVALUATION,
    "encoded_features/dinov2_base/features.npz",
    "encoded_features_detail/dinov2_base_detail518/features_detail.npz",
    "encoded_features_detail/dinov2_registers_base_detail518/features_detail.npz",
    "encoded_features_detail/clip_vit_b16_detail224/features_detail.npz",
    "encoded_features_detail/siglip_base_p16_detail384/features_detail.npz",
)


@dataclass(frozen=True)
class Stage:
    name: str
    module: str
    inputs: tuple[str, ...] = ()

    @property
    def extraction(self) -> bool:
        return self.module.startswith("features.")


STAGES = (
    Stage("extract-baseline", "features.baseline"),
    Stage("foundation", "benchmarks.foundation", BASELINE),
    Stage("parents", "benchmarks.parents", BASELINE),
    Stage("clusters", "plots.clusters", BASELINE + ("outputs/foundation-benchmark/clustering_benchmark.csv",)),
    Stage("extract-detail", "features.detail"),
    Stage("detail", "benchmarks.detail", ALL_IMAGES),
    Stage("classification", "benchmarks.classification", PROBE_INPUTS),
    Stage("roles", "benchmarks.roles", (
        EVALUATION, "encoded_features_detail/dinov2_base_detail518/features_detail.npz",
    )),
    Stage("hierarchy", "benchmarks.hierarchy", ALL_IMAGES + (
        EVALUATION, f"{DETAIL}/best_k4_setup.json", f"{DETAIL}/best_k10_setup.json",
        f"{ROLES}/best_summary.json",
    )),
    Stage("validation", "benchmarks.validation", (
        "encoded_features/manifest.csv",
        "encoded_features/dinov2_base/features.npz",
        "encoded_features/siglip_base_patch16_224/features.npz",
        f"{DETAIL}/best_k4_assignments.csv", f"{ROLES}/best_k4_assignments.csv",
    )),
    Stage("diagnostics", "plots.diagnostics", PROBE_INPUTS + (
        f"{DETAIL}/best_k10_assignments.csv", f"{ROLES}/best_k10_assignments.csv",
        "outputs/hierarchy-consistency/protocol_metrics_with_intervals.csv",
    )),
)
NAMES = tuple(stage.name for stage in STAGES)


def select_stages(*, start=None, through=None, only=None, cached=False) -> list[Stage]:
    if only:
        if start or through:
            raise ValueError("Use --only by itself or specify a range with --from-stage and --through.")
        start = through = only
    first = NAMES.index(start) if start else 0
    last = NAMES.index(through) if through else len(STAGES) - 1
    if first > last:
        raise ValueError("--from-stage must be at or before --through.")
    plan = [stage for stage in STAGES[first:last + 1] if not (cached and stage.extraction)]
    if not plan:
        raise ValueError("--cached excludes both extraction stages. Remove it to run extraction.")
    return plan


def run(
    stages: list[Stage], *, manifest: Path, raw_root: Path, device: str | None,
    image_batch_size: int, dry_run: bool = False,
) -> int:
    # Propagate one absolute workspace even if the caller supplied a relative path.
    env = {**os.environ, "VIETBUDDHA_WORKSPACE": str(ROOT)}
    env.setdefault("MPLBACKEND", "Agg")
    # A held-out temple or bootstrap sample may lack a class predicted by the model.
    # Show that warning once per process instead of once per split.
    env.setdefault("PYTHONWARNINGS", "once:y_pred contains classes not in y_true:UserWarning")
    format_args = subprocess.list2cmdline if os.name == "nt" else shlex.join
    print(f"Workspace: {ROOT}", flush=True)
    for i, stage in enumerate(stages, 1):
        args = ["-m", f"vietbuddha.{stage.module}"]
        if stage.extraction:
            default_device = "cpu" if stage.name == "extract-baseline" else "auto"
            args.extend(["--manifest", str(manifest), "--raw-root", str(raw_root),
                         "--device", device or default_device])
            if stage.name == "extract-detail":
                args.extend(["--image-batch-size", str(image_batch_size)])
        print(f"[{i}/{len(stages)}] {stage.name}   python {format_args(args)}", flush=True)
        if dry_run:
            continue
        missing = [ROOT / item for item in stage.inputs if not (ROOT / item).is_file()]
        if stage.extraction:
            if not manifest.is_file():
                missing.append(manifest)
            if not raw_root.is_dir():
                missing.append(raw_root)
        if missing:
            print(f"Missing inputs for {stage.name}:", file=sys.stderr)
            for path in missing:
                print(f"  {path}", file=sys.stderr)
            print("Check the workspace and earlier stages. See docs/reproduction.md.", file=sys.stderr)
            return 2
        status = subprocess.run([sys.executable, *args], cwd=REPO, env=env).returncode
        if status:
            print(f"Stopped at {stage.name}. After fixing the error, resume with "
                  f"--from-stage {stage.name} and the same input options.", file=sys.stderr)
            return status
    return 0
