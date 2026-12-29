"""Independently integrate out the common phase of the most reflective TR pair."""
import numpy as np


def reduced(s, angles):
    pairs = s["pairs"]
    l, r = s["T1L"], s["T1R"]
    f, g = s["R3"], s["R2"]
    n, m = l.shape
    ip, im = pairs[np.argmax(abs(g[pairs[:, 1], pairs[:, 0]]))]
    pc = np.exp(1j * angles)
    dp = np.empty_like(pc)
    dm = np.empty_like(pc)
    dp[:, pairs[:, 0]] = pc
    dm[:, pairs[:, 1]] = pc
    dp[:, ip] = dm[:, im] = 0.0
    a, b = dp[:, :, None] * f, dm[:, :, None] * g
    lp, lm = [np.zeros((len(pc), n, 2 * m + 2), complex) for _ in range(2)]
    lp[:, :, :m] = dp[:, :, None] * l
    lm[:, :, m : 2 * m] = dm[:, :, None] * r
    lp[:, ip, -2] = lm[:, im, -1] = 1.0
    yp = np.linalg.solve(np.eye(n) - a @ b, lp + a @ lm)
    ym = lm + b @ yp
    full = np.concatenate((yp, ym), axis=1)
    rows = np.stack((f[ip] @ ym, g[im] @ yp), axis=1)
    rows[:, 0, :m] += l[ip]
    rows[:, 1, m : 2 * m] += r[im]
    return full[:, :, :-2], full[:, :, -2:], rows[:, :, :-2], rows[:, :, -2:]


def outer_rows(x):
    return (x[:, :, None, :] * x[:, None, :, :].conj()).reshape(len(x), 4, -1)


def integrated(s, angles):
    # Response X + W z (I - z F)^(-1) B, common phase z uniform on the circle.
    # For every input column, solve Q = B B* + F Q F* by a 4-by-4 solve.
    # Conditional mean squared amplitude = |X|^2 + diag(W Q W*).
    x, w, b, f = reduced(s, angles)
    ff = (f[:, :, None, :, None] * f[:, None, :, None, :].conj()).reshape(-1, 4, 4)
    q = np.linalg.solve(np.eye(4) - ff, outer_rows(b))
    ww = outer_rows(w.transpose(0, 2, 1)).transpose(0, 2, 1)
    add = (ww @ q).real
    return abs(x) ** 2 + add


def compute(s, count, seed):
    rng = np.random.default_rng(seed)
    n, m = s["T1L"].shape
    acc = np.zeros((2 * n, 2 * m))
    for start in range(0, count, 64):
        phase = rng.uniform(0.0, 2 * np.pi, (min(count - start, 64), n))
        acc += integrated(s, phase).sum(axis=0)
    return np.stack([acc[:n, :m], acc[:n, m:], acc[n:, :m], acc[n:, m:]]) / count
