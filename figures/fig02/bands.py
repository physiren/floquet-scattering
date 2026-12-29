"""Static first-band branches and the two paths in panel (c)."""
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

from floquet_scattering.storage import npz


@lru_cache(maxsize=32000)
def lowest(q, xi, cutoff=12, band=0):
    n = np.arange(-cutoff, cutoff + 1)
    return float(
        eigh_tridiagonal(
            4 * (q + n) ** 2,
            np.full(2 * cutoff, xi / 2),
            select="i",
            select_range=(band, band),
            eigvals_only=True,
        )[0]
    )


def branch(xi, energy):
    """Cut at the zone boundary and retain the segment containing the incident mode."""
    grid = np.linspace(0, 1, 2001)
    raw = np.array([lowest(q if q <= 0.5 else q - 1, xi) for q in grid])
    band = np.r_[raw[1000:], raw[1:1001]]
    folded = ((band + 0.25) % 0.5 - 0.25) / 0.5
    folded[np.r_[False, abs(np.diff(folded)) > 0.5]] = np.nan
    replica = int(np.floor((energy + 0.25) / 0.5))
    lo, hi = 0.5 * replica - 0.25, 0.5 * replica + 0.25
    cut = (lo > lowest(0, xi), hi < lowest(0.5, xi))
    qlo = brentq(lambda q: lowest(q, xi) - lo, 0, 0.5) if cut[0] else 0.0
    qhi = brentq(lambda q: lowest(q, xi) - hi, 0, 0.5) if cut[1] else 0.5
    q = np.linspace(qlo, qhi, 501)
    eps = np.array([lowest(x, xi) for x in q]) / 0.5 - replica
    marker = brentq(lambda x: lowest(x, xi) - energy, 0, 0.5, xtol=1e-13)
    return raw, folded, q, eps, cut, marker


def solve(out, energy):
    star = 2 / 3
    edge = lowest(0.5, star)
    path = np.linspace(0, star, 201)
    roots = np.array(
        [0.5 if v == star else brentq(lambda q: lowest(q, v) - edge, 0, 0.5) for v in path]
    )
    second = lowest(0.5, 0.68, band=1)
    if not lowest(0.5, 0.68) < edge < second:
        raise ValueError("Missing turning point")
    xi = [0.0, 0.33, star, 1.0, star, 0.33, 0.0]
    bands, folded, q, eps, cut, markers = map(np.array, zip(*(branch(x, energy) for x in xi)))
    npz(
        out / "reflection_data.npz",
        q_grid=np.linspace(0, 1, 2001),
        xi_panels=xi[:3] + xi[-2:],
        band_energy_ER=bands[[0, 1, 2, 5, 6]],
        xi_incoming=path,
        q_incoming=roots,
        q_reflected_unfolded=1 - roots,
        energy_ER=edge,
        xi_star=star,
        V_ER=1.0,
        V0_ER=0.5,
        omega_ER=0.5,
        second_band_bottom_xi_068=second,
    )
    reflected = [brentq(lambda q: lowest(q, v) - edge, 0, 0.5) for v in xi[:2]] + [0.5]
    npz(
        out / "branches.npz",
        folded=folded,
        q=q,
        eps=eps,
        cut=cut,
        markers=markers,
        energy=energy,
        xi=xi,
        edge=edge,
        reflected=reflected,
    )
