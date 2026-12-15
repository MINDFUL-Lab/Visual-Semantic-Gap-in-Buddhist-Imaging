"""Offline checks of the CLI, stage boundaries and notebook handoff."""

import ast
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import nbformat

from vietbuddha import REPO, pipeline
from vietbuddha.__main__ import main


class PipelineTests(unittest.TestCase):
    def test_cached_plan_and_boundaries(self):
        stages = pipeline.select_stages(cached=True, through="clusters")
        self.assertEqual([stage.name for stage in stages], ["foundation", "parents", "clusters"])
        self.assertFalse(any(stage.extraction for stage in pipeline.select_stages(cached=True)))
        tail = pipeline.select_stages(start="hierarchy", through="validation")
        self.assertEqual([stage.name for stage in tail], ["hierarchy", "validation"])
        self.assertEqual(len(pipeline.select_stages(only="classification")), 1)
        with self.assertRaises(ValueError):
            pipeline.select_stages(start="detail", through="foundation")
        with self.assertRaises(ValueError):
            pipeline.select_stages(only="extract-detail", cached=True)

    def test_dry_run_requires_no_inputs(self):
        output = io.StringIO()
        with patch.object(pipeline.subprocess, "run") as launch, redirect_stdout(output):
            self.assertEqual(main(["run", "--dry-run"]), 0)
            launch.assert_not_called()
        for stage in pipeline.STAGES:
            self.assertIn("vietbuddha." + stage.module, output.getvalue())
            self.assertTrue((REPO / "vietbuddha" / (stage.module.replace(".", "/") + ".py")).is_file())

    def test_missing_inputs_stop_before_launch(self):
        with TemporaryDirectory() as empty, patch.object(pipeline, "ROOT", Path(empty)):
            errors = io.StringIO()
            with patch.object(pipeline.subprocess, "run") as launch, redirect_stderr(errors), redirect_stdout(io.StringIO()):
                self.assertEqual(main(["run", "--cached"]), 2)
                launch.assert_not_called()
            self.assertIn("encoded_features", errors.getvalue())

    def test_extraction_honors_device_and_stops_on_failure(self):
        with TemporaryDirectory() as temp:
            manifest = Path(temp) / "example manifest.xlsx"
            manifest.touch()
            with patch.object(pipeline.subprocess, "run") as launch, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                launch.return_value.returncode = 3
                result = main(["run", "--manifest", str(manifest), "--raw-root", temp,
                               "--device", "cpu", "--image-batch-size", "2", "--from-stage", "extract-detail"])
                self.assertEqual(result, 3)
                launch.assert_called_once()
                args = launch.call_args.args[0]
                self.assertIn(str(manifest.resolve()), args)
                self.assertEqual(args[args.index("--device") + 1], "cpu")
                self.assertEqual(args[args.index("--image-batch-size") + 1], "2")

    def test_source_notebooks(self):
        files = sorted((REPO / "notebooks").rglob("*.ipynb"))
        self.assertTrue(files)
        for path in files:
            if ".ipynb_checkpoints" in path.parts:
                continue
            with self.subTest(notebook=path.name):
                nb = nbformat.read(path, as_version=4)
                nbformat.validate(nb)
                self.assertNotIn("widgets", nb.metadata)
                for cell in nb.cells:
                    self.assertFalse(cell.get("attachments"), "Remove embedded private images.")
                    if cell.cell_type == "code":
                        self.assertFalse(cell.outputs, "Clear source outputs before sharing.")
                        self.assertIsNone(cell.execution_count)
                        ast.parse(cell.source)
