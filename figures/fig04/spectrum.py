"""Lab-frame replicas with both endpoint limits retained."""

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq


def spec(q, xi, V, W, V0=0.25, N=10):
    n = np.arange(-N, N + 1)
    return eigh_tridiagonal(4 * (q + n) ** 2 + xi * V0 - n * W, np.full(2 * N, xi * V / 2))


def velocity(q, xi, V, W, band, N=10):
    ev, u = spec(q, xi, V, W, N=N)
    n = np.arange(-N, N + 1)
    return float(np.sum(8 * (q + n) * abs(u[:, band]) ** 2))


def boundaries(xi, V, W):
    b = {}
    for order in [1, 2, 3]:
        center = order / 2 + W / 8
        for label, band in [("max", order - 1), ("min", order)]:
            qe = (
                center
                if xi == 0
                else brentq(
                    lambda q: velocity(q, xi, V, W, band), center - 0.10, center + 0.10, xtol=5e-15
                )
            )
            b[label + str(order)] = float(qe)
    return b


def extended(q, band, b):
    q = np.asarray(q)
    upper = b["max" + str(band + 1)]
    canonical = q + np.floor(upper - q)
    if band == 0:
        return canonical
    return np.where(canonical < b["min" + str(band)], canonical - band, canonical)


def positions(q, band, b):
    return sorted(set(float(q + np.rint(extended(q + d, band, b) - q)) for d in [-2e-8, 2e-8]))


def prepare(xi, V, W, xlim, ylim):
    b = boundaries(xi, V, W)
    additions = []
    for qe in b.values():
        qc = (qe + 0.5) % 1 - 0.5
        additions.extend([qc])
        for d in np.geomspace(1e-8, 0.01, 45):
            additions.extend([((qc + d + 0.5) % 1) - 0.5, ((qc - d + 0.5) % 1) - 0.5])
    q = np.unique(np.r_[np.linspace(-0.5, 0.5, 2001)[:-1], additions])
    if xi == 0:
        # A free degeneracy is not a zero-velocity endpoint: do not duplicate it.
        for qe in b.values():
            q = q[abs(q - ((qe + 0.5) % 1 - 0.5)) > 1e-12]
    s = [spec(v, xi, V, W) for v in q]
    ev = np.array([v[0][:4] for v in s])
    wt = np.array([abs(v[1][:, :4]) ** 2 for v in s])
    n = np.arange(-10, 11)
    rows = []
    for j in range(3):
        xx = extended(q, j, b)
        for il, l in enumerate(n):
            yy = ev[:, j] + l * W
            w = wt[:, il, j]
            mask = (xx >= xlim[0]) & (xx <= xlim[1]) & (yy >= ylim[0]) & (yy <= ylim[1]) & (w > 0)
            rows.extend(np.column_stack([xx[mask], yy[mask], w[mask]]).tolist())
    # Sample true endpoints in both neighboring branches, never bridge a gap.
    ends = []
    for order in [1, 2, 3]:
        for label, j in [("max", order - 1), ("min", order)]:
            if j >= 3 or xi == 0:
                continue
            qe = b[label + str(order)]
            values, vectors = spec(qe, xi, V, W)
            weights = abs(vectors[:, j]) ** 2
            for x in positions(qe, j, b):
                for l, w in zip(n, weights):
                    y = values[j] + l * W
                    if xlim[0] <= x <= xlim[1] and ylim[0] <= y <= ylim[1] and w > 0:
                        rows.append([x, y, w])
                        ends.append([order, j, x, y, w, l, qe])
    # The next band's actual inner boundary is outside the horizontal window.
    assert min(abs(b["min3"]), abs(b["min3"] - 3)) > max(abs(xlim[0]), abs(xlim[1]))
    data = dict(
        q=q,
        ev=ev,
        wt=wt,
        points=np.array(rows),
        endpoints=np.array(ends),
        boundary_names=np.array(list(b)),
        boundary_values=np.array(list(b.values())),
        xi=xi,
        V=V,
        W=W,
    )

    return data
