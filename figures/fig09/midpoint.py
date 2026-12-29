"""Independent midpoint transfer propagation for the resonance edges."""
import numpy as np
from scipy.optimize import brentq

from .standing_wave import Bloch


def multipliers(strength, steps, cutoff=8):
    # d = hbar = 1, m = 1/2, E_R = pi**2. strength = xi V / E_R.
    n = np.arange(-cutoff, cutoff + 1)
    x = (np.arange(steps) + 0.5) / steps
    coupling = np.eye(len(n), k=1) + np.eye(len(n), k=-1)
    local = 0.5 * strength * np.cos(2 * np.pi * x)
    M = np.pi**2 * (np.diag(0.4 - n * 1.2) + local[:, None, None] * coupling)
    eig, u = np.linalg.eigh(M)
    root = np.sqrt(eig + 0j)
    c = np.cosh(root / steps).real
    s = np.sinc(1j * root / (np.pi * steps)).real / steps

    def rotate(a):
        return (u * a[:, None, :]) @ u.transpose(0, 2, 1)

    # exp([[0,1],[eig,0]] / steps) in each eigenchannel of M.
    C, S, MS = map(rotate, (c, s, eig * s))
    F = np.eye(2 * len(n))
    for step in np.block([[C, S], [MS, C]]):
        F = step @ F
    return np.linalg.eigvals(F)


def discriminant(a, steps):
    z = multipliers(a, steps, 8)
    i, j = np.argsort(np.abs(z - np.exp(2j * np.pi * 0.6966)))[:2]
    return (-((z[i] - z[j]) ** 2) / (z[i] * z[j])).real


def check_incident_mode(out):
    """Follow the simple right-moving root up to the first plotted point."""
    band = Bloch(8, 10)
    start, v4, v8 = np.loadtxt(out / "fig9c.csv", delimiter=",", skiprows=1, max_rows=1)
    previous = 1 / np.sqrt(2)
    for a in np.linspace(0.0, start, 321):
        turn = brentq(lambda q: band.det(q, a)[1], 0.693, 0.711, xtol=2e-15)
        q = brentq(lambda q: band.det(q, a)[0], turn, 0.711, xtol=2e-15)
        v = band.velocity(q, a)
        assert abs(q - previous) < 1e-4 and v > 0
        if a == 0:
            assert abs(q - 1 / np.sqrt(2)) < 1e-12 and abs(v - np.sqrt(2)) < 1e-12
        previous = q
    assert abs(v - v8) < 1e-9
    assert abs(Bloch(4, 10).positive_velocity(start) - v4) < 1e-9
    print("Incident root at first point, q = %.12f, v/v_R = %.12f" % (q, v))


def validate(out, cfg):
    check_incident_mode(out)
    reference = Bloch(8, 10).edges()
    rows = []
    for steps in cfg["midpoint_steps"]:
        # The midpoint sampling of the sinusoid gives a useful initial guess.
        center = reference.mean() / np.sinc(1.0 / steps)
        assert discriminant(center, steps) < 0
        bounds = np.array(
            [
                brentq(discriminant, center, center + d, args=(steps,), xtol=1.0e-12)
                for d in (-1.0e-5, 1.0e-5)
            ]
        )
        if steps > 24:
            extrap = (4 * bounds - np.array(rows[-1][1:3])) / 3
        else:
            extrap = np.full(2, np.nan)
        rows.append([steps, *bounds, *extrap])
        print(
            steps,
            "%.12f %.12f" % (tuple(bounds)),
            "max extrap. error %.2g" % max(abs(extrap - reference)),
            flush=True,
        )
    np.savetxt(
        out / "midpoint_edges.csv",
        rows,
        fmt=["%d"] + ["%.13f"] * 4,
        delimiter=",",
        header="steps,lower,upper,richardson_lower,richardson_upper",
        comments="",
    )
    assert max(abs(bounds - reference)) < 3.0e-8
    assert max(abs(extrap - reference)) < 1.0e-10
    for at in (reference[0] - 2e-7, *reference, reference.mean(), reference[1] + 2e-7):
        z = multipliers(at, 1536, 4)
        assert abs(1 - abs(z[np.argmin(abs(z - np.exp(2j * np.pi * 0.6966)))])) < 1e-9
