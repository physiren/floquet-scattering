"""Regression tests for the five extended midpoints without launching a large job."""
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from figures.check import check_extended
from figures.fig03 import finite
from floquet_scattering.storage import load
from reproduce import ROOT


class Fig3Paper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fig = ROOT / "figures/fig03"
        cls.cfg = json.loads((fig / "parameters.json").read_text())
        cls.paper = load(fig / "reference/figure3_plot_data.npz")
        cls.original = load(fig / "validation/before_extensions.npz")
        cls.counts = finite.extension_counts(cls.cfg)

    def test_paper_points(self):
        self.assertEqual(
            self.counts,
            {
                (2, 16): 8000000,
                (2, 26): 8000000,
                (4, 16): 160000000,
                (4, 19): 20000000,
                (4, 26): 20000000,
            },
        )
        for (length, j), target in self.counts.items():
            row = load(ROOT / "fig3_convergence/data" / f"lb{length}_{j}.npz")
            stats = check_extended(row, length, j, target, self.cfg, self.paper)
            self.assertLess(stats["max_weight_difference"], 1e-12)
            with self.assertRaises(AssertionError):
                check_extended(row, length, j, target, self.cfg, self.original)

    def test_unrelated_points_unchanged(self):
        self.assertEqual(set(self.original), set(self.paper))
        for key, values in self.original.items():
            if key.startswith(("finite2__", "finite4__")):
                prefix = key.split("__")[0]
                changed = [j for l, j in self.counts if prefix == f"finite{l}"]

                def keep(data):
                    indices = np.floor((data[prefix + "__E"] + 0.25) % 0.5 * 128).astype(int)
                    return data[key][~np.isin(indices, changed)]

                np.testing.assert_array_equal(keep(self.original), keep(self.paper))
            else:
                np.testing.assert_array_equal(values, self.paper[key])

    def test_phase_schedules(self):
        for (l, j), target in self.counts.items():
            panel = self.cfg["panels"][l // 2]
            jobs = finite.extension_schedule(self.cfg, panel, j)
            sizes = np.array([job[0] for job in jobs])
            self.assertEqual(sizes.sum(), target)
            self.assertEqual(np.count_nonzero(sizes.cumsum() == target // 2), 1)
            seeds = [base + i * 1000003 for _, chunks, base in jobs for i in range(chunks)]
            if l == 4:
                self.assertEqual(seeds, [300137 + j + i * 1000003 for i in range(target // 50000)])
            elif j == 16:
                self.assertEqual(seeds[:2], [7137 + 10007 * j + i * 1000003 for i in range(2)])
                self.assertEqual(len(seeds), 72)
            else:
                self.assertEqual(len(seeds), 80)
            if l == 2:
                self.assertEqual(seeds[-1], 931137 + 10007 * j + (70 if j == 16 else 80) * 1000003)

    def test_paper_block_restart(self):
        # Use a tiny copy of the schedule to exercise the real kernels and resume path.
        cfg = dict(
            self.cfg, paper_protocol=True, paper_extensions={"4": {"16": 100}}, chunk_size=10
        )
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = out, cfg, cfg["panels"][2], 16
            path = finite.block(args)
            first = load(path)
            self.assertEqual(first["samples"], 100)
            self.assertEqual(len(list((out / "phase_batches").rglob("*.npz"))), 2)
            path.unlink()
            with patch.object(finite, "mc_component_average", side_effect=AssertionError):
                second = load(finite.block(args))
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])
            with self.assertRaisesRegex(ValueError, "Incompatible extended block"):
                finite.block(
                    (out, dict(cfg, paper_extensions={"4": {"16": 200}}), cfg["panels"][2], 16)
                )
