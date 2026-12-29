"""Standing-wave benchmark for Appendix H, in units of E_R, G and v_R.
Run with NumPy and SciPy. Sideband truncations are part of the comparison.
No transfer-matrix spatial discretization enters the plotted curves.
"""
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq, root


class Bloch:
    """Fixed epsilon/E_R=-0.4, photon energy 1.2. q = k/G; a = xi V/E_R.
    In the even r+n block, |r,n> has momentum (q+r)G and sideband n.
    Keep (0,2) and, when present, (-2,6) explicitly. Eliminate all other
    coefficients by a Schur complement of H_F - epsilon at the trial q.
    """

    def __init__(self, cutoff, spatial):
        basis = [
            (r, n)
            for r in range(-spatial, spatial + 1)
            for n in range(-cutoff, cutoff + 1)
            if (r + n) % 2 == 0
        ]
        keep = [(0, 2)] + ([(-2, 6)] if cutoff >= 6 else [])
        basis = keep + [pair for pair in basis if pair not in keep]
        self.m = len(keep)
        r, n = np.array(basis).T
        self.r = r.astype(float)
        self.offset = 0.4 - 1.2 * n
        C = ((abs(r[:, None] - r) == 1) & (abs(n[:, None] - n) == 1)) * 0.25
        self.B = C[self.m :, : self.m].copy()
        ii, jj = np.nonzero(C[self.m :, self.m :])
        self.width = h = int(max(abs(ii - jj)))
        self.band = np.zeros((2 * h + 1, len(r) - self.m))
        self.band[h + ii - jj, jj] = 0.25

    def eval(self, q, a):
        m, h = self.m, self.width
        p = self.r + q
        diag = 4 * p**2 + self.offset
        band = self.band * a
        band[h] = diag[m:]
        b = self.B * a
        y = solve_banded((h, h), band, -b, overwrite_ab=True, check_finite=False)
        H = np.diag(diag[:m]) + b.T @ y
        Hq = np.diag(8 * p[:m]) + y.T @ ((8 * p[m:])[:, None] * y)
        metric = np.eye(m) + y.T @ y
        return H, Hq, metric

    def det(self, q, a):
        h, u, _ = self.eval(q, a)
        if self.m == 1:
            return h[0, 0], u[0, 0]
        return (
            h[0, 0] * h[1, 1] - h[0, 1] ** 2,
            u[0, 0] * h[1, 1] + h[0, 0] * u[1, 1] - 2 * h[0, 1] * u[0, 1],
        )

    def velocity(self, q, a):
        H, Hq, metric = self.eval(q, a)
        w, U = np.linalg.eigh(H)
        j = np.argmin(abs(w))
        assert abs(w[j]) < 1.0e-10, (q, a, w)
        c = U[:, j]
        return (c @ Hq @ c) / (4 * (c @ metric @ c))

    def stationary(self, a):
        return brentq(lambda q: self.det(q, a)[1], 0.693, 0.701, xtol=2e-15)

    def edges(self):
        # Solve det=0 and d(det)/dq=0. Both roots have zero velocity.
        q0, a0 = root(lambda x: np.diag(self.eval(*x)[0]), [0.697, 0.63377], tol=1e-12).x

        def extremum(a):
            return self.det(self.stationary(a), a)[0]

        assert extremum(a0) < 0
        return np.array([brentq(extremum, a0, a0 + d, xtol=2.0e-15) for d in (-2e-5, 2e-5)])

    def positive_velocity(self, a):
        # At the fourth-order crossing, one unit-flux mode goes each way.
        # The two roots merge at the edge, where the indicator is defined as 0.
        if self.m == 1:
            q = brentq(lambda q: self.det(q, a)[0], 0.692, 0.712, xtol=1.0e-15)
            v = self.velocity(q, a)
            assert v > 0
            return v
        qm = self.stationary(a)
        if self.det(qm, a)[0] <= 0:
            return 0.0
        roots = [brentq(lambda q: self.det(q, a)[0], qm, qb, xtol=1.0e-15) for qb in (0.693, 0.701)]
        v = sorted(self.velocity(q, a) for q in roots)
        assert v[0] < 0 < v[1], v
        return v[1]


def spectral(out, cfg):
    edges = []
    for n in cfg["sidebands"]:
        for spatial in cfg["harmonics"]:
            lo, hi = Bloch(n, spatial).edges()
            print("sideband ±%d, spatial ±%d: %.13f %.13f" % (n, spatial, lo, hi))
            edges.append((n, spatial, lo, hi))
    np.savetxt(
        out / "spectral_edges.csv",
        edges,
        delimiter=",",
        fmt=["%d", "%d", "%.14f", "%.14f"],
        header="n_max,r_max,lower,upper",
        comments="",
    )
    assert np.ptp(np.array(edges)[2:6, 2:], axis=0).max() < 1e-12
    lo, hi = Bloch(8, 10).edges()
    assert max(abs(np.array([lo, hi]) - Bloch(12, 12).edges())) < 1e-8
    # Concentrate points on the square-root parts next to both turning points.
    s = np.linspace(0.0, 1.0, 251)
    a = np.r_[
        lo - (lo - 0.633753) * s[:0:-1] ** 2,
        np.linspace(lo, hi, 51),
        hi + (0.633793 - hi) * s[1:] ** 2,
    ]

    def sweep(n, r):
        band = Bloch(n, r)
        return np.array([0.0 if n == 8 and lo <= z <= hi else band.positive_velocity(z) for z in a])

    v4, v8 = sweep(4, 10), sweep(8, 10)
    for j in [4, 8]:
        ref = sweep(j, 8)
        err = max(abs(ref - (v4 if j == 4 else v8)))
        print(
            "velocity comparison at all plot points: n = ±%d, max spatial change = %.3g" % (j, err)
        )
        assert err < 1e-6
    for z in np.linspace(lo + 1e-11, hi - 1e-11, 31):
        assert Bloch(8, 10).positive_velocity(z) == 0.0
    assert np.all(v4 > 1.16) and np.all(v8[a < lo] > 0) and np.all(v8[a > hi] > 0)
    np.savetxt(
        out / "fig9c.csv",
        np.c_[a, v4, v8],
        delimiter=",",
        fmt="%.14f",
        header="xi_V_over_ER,velocity_over_vR_cut4,velocity_over_vR_cut8",
        comments="",
    )
    print("center %.13f, width %.13g" % ((lo + hi) / 2, hi - lo))
