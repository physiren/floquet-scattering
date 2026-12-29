"""Check that runs remain independent of archived plot inputs."""
import contextlib
import hashlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import reproduce
from floquet_scattering.storage import load


class Inputs(unittest.TestCase):
    def test_archive_integrity(self):
        manifest = json.loads((reproduce.ROOT / "docs/inputs.json").read_text())
        for entry in manifest:
            path = reproduce.ROOT / entry["file"]
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"], str(path)
            )

    def test_missing_run(self):
        with TemporaryDirectory() as tmp, patch.object(reproduce, "RUNS", Path(tmp)):
            args = SimpleNamespace(run="empty", action="plot")
            with self.assertRaisesRegex(SystemExit, "Missing or incomplete"):
                reproduce.render_or_check(5, reproduce.FIG / "fig05", args)
            self.assertEqual(list(Path(tmp).iterdir()), [])


class Resume(unittest.TestCase):
    def test_two_batch_restart(self):
        with TemporaryDirectory() as tmp, patch.object(
            reproduce, "RUNS", Path(tmp) / "runs"
        ), contextlib.redirect_stdout(io.StringIO()):
            src = Path(tmp) / "fig08"
            src.mkdir()
            params = src / "parameters.json"
            cfg = json.loads((reproduce.FIG / "fig08/parameters.json").read_text())
            cfg.update(
                chunk_points=12,
                n_bottom=-3,
                n_top=5,
                panels=[dict(V0=-1, epsilon_mesh=4, csv="trial.csv", paper_batches=4)],
            )
            params.write_text(json.dumps(cfg))

            def execute(run, batches, resume):
                args = SimpleNamespace(
                    run=run,
                    figure="8",
                    resume=resume,
                    workers=1,
                    batches=batches,
                    paper=False,
                    refine=False,
                    samples=None,
                )
                reproduce.compute(8, src, args)
                return load(reproduce.RUNS / run / "fig08/trial.npz")

            execute("split", 1, False)
            with self.assertRaisesRegex(SystemExit, "exists"):
                execute("split", 2, False)
            a = execute("split", 2, True)
            b = execute("whole", 2, False)
            for key in ("history", "ids", "sums"):
                np.testing.assert_array_equal(a[key], b[key])
            with self.assertRaisesRegex(SystemExit, "Incompatible"):
                execute("split", 1, True)
            cfg["seed"] += 1
            params.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(SystemExit, "Incompatible"):
                execute("split", 3, True)
