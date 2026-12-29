"""Compare the conditional formula with uniform angular quadrature of the full system."""
import numpy as np
from . import conditional


def check(s, seed):
    pairs = s["pairs"]
    left, right = s["T1L"], s["T1R"]
    r3, r2 = s["R3"], s["R2"]
    n, m = left.shape
    angles = np.random.default_rng(seed).uniform(0, 2 * np.pi, (1, n))
    q = np.argmax(abs(r2[pairs[:, 1], pairs[:, 0]]))
    target = conditional.integrated(s, angles)[0]
    f = conditional.reduced(s, angles)[3][0]
    rho = max(abs(np.linalg.eigvals(f)))
    steps = max(256, int(np.ceil(38 / (-np.log(rho)))))
    direct = np.zeros_like(target)
    rhs = np.zeros((2 * n, 2 * m), complex)
    rhs[:n, :m], rhs[n:, m:] = left, right
    scattering = np.zeros((2 * n, 2 * n), complex)
    scattering[:n, n:], scattering[n:, :n] = r3, r2
    for lo in range(0, steps, 64):
        grid = np.arange(lo, min(steps, lo + 64))
        p = np.repeat(np.exp(1j * angles), len(grid), axis=0)
        p[:, q] = np.exp(2j * np.pi * grid / steps)
        v = np.empty((len(grid), 2 * n, 1), complex)
        v[:, pairs[:, 0], 0] = p
        v[:, n + pairs[:, 1], 0] = p
        waves = np.linalg.solve(np.eye(2 * n) - v * scattering, v * rhs)
        direct += (abs(waves) ** 2).sum(axis=0)
    diff = abs(direct / steps - target)[:, np.tile(s["open_mask"], 2)]
    return dict(angular_points=steps, maximum_difference=float(diff.max()), rho=float(rho))
