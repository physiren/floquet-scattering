"""Check how the half-sample diagnostic changes at Fig. 3(b), lb=2, index 16."""
import argparse
import json

from reproduce import ROOT, single_thread


def batch(job):
    import numpy as np

    from figures.fig03.finite import mc_component_average

    s, n, seed = job
    return np.stack(mc_component_average(s, n, 1, seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    single_thread()
    import numpy as np

    from figures.check import compare
    from figures.fig03.compute import finite
    from figures.fig03.finite import build_open_static_payload, measure
    from floquet_scattering.storage import load, npz, parallel, record

    folder = ROOT / "figures/fig03"
    cfg = json.loads((folder / "parameters.json").read_text())
    j = 16
    eps = (-0.25 + (j + 0.5) * 0.5 / 64) * np.pi**2
    static = build_open_static_payload(eps, cfg["panels"][1], cfg)
    jobs = [(static, 500000, 7137 + j * 10007 + i * 1000003) for i in range(2)]
    jobs.extend((static, 100000, 931137 + j * 10007 + i * 1000003) for i in range(1, 71))
    results = list(parallel(batch, jobs, args.workers))
    pilot = (results[0] + results[1]) / 2
    mean = pilot
    stats = []
    means = {}
    for lo, hi in ((0, 10), (10, 30), (30, 70)):
        fresh = np.mean(results[lo + 2 : hi + 2], axis=0)
        delta = abs(mean - fresh)
        mean = (mean + fresh) / 2
        _, err, split = measure(mean, delta, static, eps)
        samples = (hi + 10) * 100000
        stats.append(dict(samples=samples, modal_residual=err, split=split))
        means[str(samples)] = mean
    row = dict(eps=eps / np.pi**2, kp=static["K_plus"], km=static["K_minus"], c=means["2000000"])
    points = np.vstack(list(finite(row, cfg, 2)))
    original = load(folder / "validation/before_extensions.npz")
    energy = original["finite2__E"]
    selected = abs((energy + 0.25) % 0.5 - (j + 0.5) * 0.5 / 64) < 1e-10
    expected = original["finite2__w"][selected]
    stats[0]["max_display_weight_error"] = compare(points[:, 2], expected, 1e-8, "archived lb=2")
    row["c"] = means["8000000"]
    points = np.vstack(list(finite(row, cfg, 2)))
    paper = load(folder / "reference/figure3_plot_data.npz")
    selected = abs((paper["finite2__E"] + 0.25) % 0.5 - (j + 0.5) * 0.5 / 64) < 1e-10
    stats[-1]["max_display_weight_error"] = compare(
        points[:, 2], paper["finite2__w"][selected], 1e-8, "paper lb=2"
    )
    out = ROOT / "runs/paper_points/fig03"
    npz(out / "lb2.npz", **means)
    record(out / "lb2.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
