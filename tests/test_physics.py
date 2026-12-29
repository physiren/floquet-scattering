"""Short convention and physics checks. Run with python -m unittest discover."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from figures.check import compare
from figures.fig02.bands import lowest
from figures.fig04.compute import three_seg_smoothed
from figures.fig06.saw import build_physical_scales
from figures.fig09.standing_wave import Bloch
from floquet_scattering.channels import (
    centered_quasienergy_midpoint_mesh,
    fold_energy_to_quasienergy,
)
from floquet_scattering.modes import build_free_medium
from floquet_scattering.phase_average import pair_time_reversal_bloch_modes, validate_phase_pairs
from floquet_scattering.scattering import build_interface_scattering, merge_scatterers
from floquet_scattering.storage import atomic, load, npz
from floquet_scattering.traveling import build_ramp_interface_boundary


class Channels(unittest.TestCase):
    def test_midpoints(self):
        mesh = centered_quasienergy_midpoint_mesh(0.5, 64)
        self.assertEqual(mesh[44], 0.09765625)
        np.testing.assert_array_equal(mesh, -mesh[::-1])
        for e in (*mesh, -0.25, 0.25, 0.75, 1.09765625):
            eps, n = fold_energy_to_quasienergy(e, 0.5)
            self.assertTrue(-0.25 < eps <= 0.25)
            self.assertEqual(e, eps + 0.5 * n)
        self.assertEqual(fold_energy_to_quasienergy(-0.25, 0.5), (0.25, -1))

    def test_time_reversal_matching(self):
        p, d = pair_time_reversal_bloch_modes(
            1j * np.array([0.4, 0.7]), 1j * np.array([-0.7, 2 * np.pi - 0.4])
        )
        np.testing.assert_array_equal(p, [[0, 1], [1, 0]])
        self.assertLess(d.max(), 1e-12)
        with self.assertRaises(ValueError):
            validate_phase_pairs(2, 2, np.array([[0, 0], [1, 0]]), True)

    def test_free_to_free(self):
        lead = build_free_medium(-1, 2, 0.05, 0.4)
        s = build_interface_scattering(lead, lead)
        for k in ("TL", "TR"):
            np.testing.assert_allclose(s[k], np.eye(4), atol=1e-13)
        for k in ("RL", "RR"):
            np.testing.assert_allclose(s[k], 0, atol=1e-13)

    def test_noncommuting_two_port(self):
        # Compare both directions to a direct elimination of the internal amplitudes.
        rng = np.random.default_rng(1023)

        def random_scatterer():
            return {
                key: 0.2 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
                for key in ("TL", "TR", "RL", "RR")
            }

        a, b = random_scatterer(), random_scatterer()
        merged = merge_scatterers(a, b)
        ident = np.eye(2)
        for left in (True, False):
            incoming_l, incoming_r = (ident, 0 * ident) if left else (0 * ident, ident)
            rightward, leftward = np.split(
                np.linalg.solve(
                    np.block([[ident, -a["RR"]], [-b["RL"], ident]]),
                    np.vstack([a["TL"] @ incoming_l, b["TR"] @ incoming_r]),
                ),
                2,
            )
            out_l = a["RL"] @ incoming_l + a["TR"] @ leftward
            out_r = b["TL"] @ rightward + b["RR"] @ incoming_r
            np.testing.assert_allclose(out_l, merged["RL" if left else "TR"], atol=1e-14)
            np.testing.assert_allclose(out_r, merged["TL" if left else "RR"], atol=1e-14)

    def test_free_ramp_flux(self):
        # A vacuum layer can add phases but cannot reflect or mix open channels.
        s = build_ramp_interface_boundary(1.0, -1, 2, 0.05, 0.4, 0.0, 0.0, side="left", x_mesh=2)
        np.testing.assert_allclose(s["RL"][1:, 1:], 0.0, atol=1e-10)


class Benchmarks(unittest.TestCase):
    def test_turning_point(self):
        edge = lowest(0.5, 2 / 3)
        self.assertAlmostEqual(edge, 0.653347326946315, places=11)
        self.assertLess(lowest(0.5, 0.68), edge)
        self.assertGreater(lowest(0.5, 0.68, band=1), edge)

    def test_channel_peaks_and_conservation(self):
        n, tl, rl, tr, rr = three_seg_smoothed(1.25, N=12, n_phase=100, seed=202602)
        self.assertEqual(n[rl.argmax()], -1)
        self.assertEqual(n[rr.argmax()], 1)
        for t, r in ((tl, rl), (tr, rr)):
            self.assertAlmostEqual(t.sum() + r.sum(), 1.0, places=10)

    def test_experimental_units(self):
        scales = build_physical_scales(0.014, 160.0, 25.0)
        self.assertAlmostEqual(scales["E_unit_meV"] * np.pi**2, 1.04919, places=5)
        self.assertAlmostEqual(scales["omega"] / np.pi**2, 0.098544, places=6)

    def test_gap(self):
        band = Bloch(8, 10)
        lo, hi = band.edges()
        np.testing.assert_allclose(
            [lo, hi], [0.63376848163052, 0.63377754213029], atol=1e-11, rtol=0
        )
        self.assertEqual(band.positive_velocity((lo + hi) / 2), 0.0)
        self.assertGreater(Bloch(4, 10).positive_velocity((lo + hi) / 2), 1.16)


class RunFiles(unittest.TestCase):
    def test_interrupted_write(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "block.npz"
            npz(path, value=[1])
            with self.assertRaises(InterruptedError):
                with atomic(path) as tmp:
                    tmp.write_bytes(b"partial")
                    raise InterruptedError()
            self.assertEqual(load(path)["value"][0], 1)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_mask_change_is_an_error(self):
        with self.assertRaises(AssertionError):
            compare([np.nan, 1], [0.0, 1.0], 0.01, "closed channel")
