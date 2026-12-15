"""Run the VietBuddha experiments from the checkout root."""

import argparse
from pathlib import Path
import sys
import unittest

from vietbuddha import REPO, ROOT
from vietbuddha.pipeline import NAMES, run, select_stages


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vietbuddha", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="run the offline tests on generated inputs")
    execute = commands.add_parser(
        "run", help="run or preview the experiment pipeline",
        epilog="Stages in order: " + ", ".join(NAMES),
    )
    execute.add_argument("--dry-run", action="store_true", help="list commands without opening data")
    execute.add_argument("--cached", action="store_true", help="skip both image extraction stages")
    execute.add_argument("--only", choices=NAMES, metavar="STAGE", help="run just one stage")
    execute.add_argument("--from-stage", choices=NAMES, metavar="STAGE", help="start at this stage")
    execute.add_argument("--through", choices=NAMES, metavar="STAGE", help="stop after this stage")
    execute.add_argument("--manifest", type=Path, default=ROOT / "private/manifest.xlsx")
    execute.add_argument("--raw-root", type=Path, default=ROOT / "private/images")
    execute.add_argument("--device", choices=("cpu", "cuda", "auto"),
                         help="override extraction devices (baseline cpu, detail auto)")
    execute.add_argument("--image-batch-size", type=int, default=4, help="detail images per batch")
    args = parser.parse_args(argv)

    if args.command == "check":
        suite = unittest.defaultTestLoader.discover(str(REPO / "tests"))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1

    if args.image_batch_size < 1:
        execute.error("--image-batch-size must be positive")
    try:
        stages = select_stages(start=args.from_stage, through=args.through,
                               only=args.only, cached=args.cached)
    except ValueError as exc:
        execute.error(str(exc))
    return run(stages, manifest=args.manifest.expanduser().resolve(),
               raw_root=args.raw_root.expanduser().resolve(), device=args.device,
               image_batch_size=args.image_batch_size, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
