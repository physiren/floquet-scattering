"""Independent Fig. 3(b) supplement. Run with python -m fig3_convergence.run."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from reproduce import ROOT, single_thread

single_thread()

import numpy as np
from figures.fig03.compute import finite
from figures.fig03.finite import static_for_point, extended_result, extension_counts, measure
from floquet_scattering.channels import E_R
from floquet_scattering.storage import load, npz, parallel, record
from . import conditional, quadrature

HERE = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "figures/fig03/parameters.json").read_text())
REF = ROOT / "figures/fig03/reference"
OUT = ROOT / "runs/fig3_convergence"
# ramp length, zero-based midpoint, samples per component
BUDGET = extension_counts(CFG)
BEFORE = REF.parent / "validation/before_extensions.npz"


@lru_cache(None)
def static(length, j):
    return static_for_point(CFG, CFG["panels"][length // 2], j)


def summarize(s, a, b, total):
    mean = (a + b) * 0.5
    _, err, split = measure(mean, abs(a - b), s, s["epsilon"][0])
    return dict(
        c=mean,
        half_difference=abs(a - b),
        kp=s["K_plus"],
        km=s["K_minus"],
        eps=s["epsilon"][0] / E_R,
        samples=total,
        modal=err,
        split=split,
    )


def direct(workers):
    for (length, j), count in BUDGET.items():
        result = extended_result(CFG, CFG["panels"][length // 2], j, static(length, j), workers)
        npz(OUT / "direct" / f"lb{length}_{j}.npz", **result)
        print(length, j, count, result["modal"], result["split"], flush=True)


def integrate(pair):
    length, j = pair
    i = length // 2 + 1
    s = static(length, j)
    count = 32768 if length in (2, 4) and 16 <= j <= 31 else 4096
    data = np.stack(
        [
            conditional.compute(s, count, np.random.SeedSequence([20261229, i, j, h]))
            for h in range(8)
        ]
    )
    result = summarize(s, data[:4].mean(axis=0), data[4:].mean(axis=0), count * 8)
    npz(OUT / "conditional" / f"lb{length}_{j}.npz", **result, batches=data)
    return [length, j, count * 8, result["modal"], result["split"]]


def render(folder, out):
    from figures.fig03.plot import plot

    data = load(BEFORE)
    for (length, j), count in BUDGET.items():
        row = load(folder / f"lb{length}_{j}.npz")
        if row["samples"] != count:
            raise ValueError("Unexpected sample count")
        s = static(length, j)
        _, err, split = measure(row["c"], row["half_difference"], s, s["epsilon"][0])
        np.testing.assert_allclose([err, split], [row["modal"], row["split"]], atol=1e-11)
        if not (err <= 0.03 and split <= 0.015):
            raise ValueError(f"Failed {length} {j}")
        points = np.vstack(list(finite(row, CFG, length)))
        keys = [f"finite{length}__{key}" for key in ("k", "E", "w", "sign")]
        # Replace the full energy block. Keep original rendering order elsewhere.
        ix = np.flatnonzero(abs((data[keys[1]] + 0.25) % 0.5 - (j + 0.5) / 128) < 1e-10)
        assert np.all(np.diff(ix) == 1) and len(ix) > 0
        for key, part in zip(keys, points.T):
            data[key] = np.r_[data[key][: ix[0]], part, data[key][ix[-1] + 1 :]]
    # Test the independent reconstruction against the paper file after assembly.
    from figures.check import maxima

    paper = load(REF / "figure3_plot_data.npz")
    print("Maximum difference from the paper", maxima(data, paper, paper.keys(), 1e-8))
    npz(out / "figure3_plot_data.npz", **data)
    record(out / "intersections.json", json.loads((REF / "intersections.json").read_text()))
    plot(out, out / "Figure3.pdf")


def replay_left(task):
    """Replay left incidence only; the diagnostic is on left-incident weights."""
    from figures.fig03.finite import trans_MC_on_wave_time_reversal

    j, k = task
    s = static(4, j)
    return np.stack(
        [
            trans_MC_on_wave_time_reversal(
                s["T1L"],
                s["R2"],
                s["R3"],
                direction,
                s["pairs"],
                50000,
                300137 + j + 1000003 * k + 40009 * direction,
            )
            for direction in (0, 1)
        ]
    )


def archived_split(j, first, ref):
    """Difference of halves equals twice the difference between first and overall means."""
    from figures.fig03.finite import k_to_first_bz_over_2pi

    s = static(4, j)
    keep = np.abs((ref["finite4__E"] + 0.25) % 0.5 - (j + 0.5) / 128) < 1e-10
    k, e, w, sign = [ref["finite4__" + key][keep] for key in ["k", "E", "w", "sign"]]
    signed = (sign < 0).astype(int)
    ks = np.stack([k_to_first_bz_over_2pi(s[key]) for key in ["K_plus", "K_minus"]])
    mode = abs(ks[signed] - k[:, None]).argmin(axis=1)
    np.testing.assert_allclose(ks[signed, mode], k, atol=1.0e-10)
    col = np.rint((e - s["epsilon"][0] / E_R) / 0.5).astype(int) - CFG["n_bottom"]
    mean = np.zeros_like(first)
    mean[signed, mode, col] = w
    delta = 2 * abs(first - mean)
    # Missing left weights are below 1e-6, so their half differences are <2e-6.
    mask = mean.max(axis=0) >= 0.001
    visible = np.zeros_like(mean, dtype=bool)
    visible[signed, mode, col] = True
    peak = delta[visible & mask[None, :, :]].max()
    if peak <= 2.0e-6:
        raise ValueError("An unstored weight might set the peak")
    return float(peak)


def halves(workers):
    ref = load(BEFORE)
    stream = parallel(replay_left, ((j, k) for j in range(16, 32) for k in range(100)), workers)
    report = {}
    for j in range(16, 32):
        first = np.mean([next(stream) for _ in range(100)], axis=0)
        report[str(j)] = archived_split(j, first, ref)
        print(j, report[str(j)], flush=True)
    record(OUT / "before_extension_half_differences.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["plot", "compute", "independent", "quadrature", "halves"]
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "halves":
        halves(args.workers)
    if args.action == "plot":
        render(HERE / "data", OUT)
    if args.action == "compute":
        direct(args.workers)
        render(OUT / "direct", OUT / "recomputed")
    if args.action == "independent":
        pairs = [(length, j) for length in (4, 2, 0) for j in range(64)]
        rows = list(parallel(integrate, pairs, args.workers))
        record(OUT / "conditional/summary.json", rows)
        print("Worst modal and split", np.max(np.array(rows)[:, 3:], axis=0))
    if args.action == "quadrature":
        for length, j in [(0, 44), (2, 26), (4, 19), (4, 26), (4, 16)]:
            result = quadrature.check(static(length, j), 20260000 + 100 * (length // 2 + 1) + j)
            print(length, j, result, flush=True)
            if result["maximum_difference"] >= 1.0e-9:
                raise ValueError("Quadrature mismatch")


if __name__ == "__main__":
    main()
