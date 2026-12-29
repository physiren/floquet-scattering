"""Full archived phase counts at the most sensitive Fig. 3 and 5 test points.

Run with python -m tests.paper_points --workers 8. Compute in independent
50,000-sample chunks and reduce in the historical order. No run data are read.
"""
import argparse
import json

from reproduce import ROOT, single_thread


def chunk(job):
    from figures.fig03.finite import mc_component_average
    from figures.fig05.compute import mc_chunk_average, mc_open_band_components

    fig, static, seed, k, n = job
    first = seed + 1000003 * k
    if fig == 3:
        return mc_component_average(static, n, 1, first)
    return (
        *mc_chunk_average(static, n, 1, first),
        *mc_open_band_components(static, n, 1, seed + 900001 + 700001 * k),
    )


def solve(fig, panel_index, eps_index, workers):
    import numpy as np

    from figures.fig03.finite import build_open_static_payload
    from figures.fig05.compute import build_static_payload
    from figures.fig05.observables import open_band_points_from_components, summarize_channel_matrix
    from floquet_scattering.channels import E_R, centered_quasienergy_midpoint_mesh
    from floquet_scattering.storage import parallel

    folder = ROOT / "figures" / f"fig{fig:02}"
    cfg = json.loads((folder / "parameters.json").read_text())
    panel = cfg["panels"][panel_index]
    eps = float(
        centered_quasienergy_midpoint_mesh(E_R * cfg["omega_over_ER"], cfg["eps_mesh"])[eps_index]
    )
    static = (build_open_static_payload if fig == 3 else build_static_payload)(eps, panel, cfg)
    seed = cfg["seed"] + 100000 * panel["seed_index"] + eps_index
    n = cfg["chunk_size"]
    count = cfg["paper_samples"] // n
    jobs = ((fig, static, seed, k, n) for k in range(count))
    for k, pieces in enumerate(parallel(chunk, jobs, workers)):
        if not k:
            total = [np.zeros_like(x) for x in pieces]
        for a, x in zip(total, pieces):
            a += (1 / count) * x
        if (k + 1) % 20 == 0:
            print(f"Fig. {fig} {k+1}/{count}", flush=True)
    if fig == 3:
        from figures.fig03.compute import finite

        row = dict(eps=eps / E_R, c=np.stack(total), kp=static["K_plus"], km=static["K_minus"])
        point = np.vstack(list(finite(row, cfg, 4)))
        return dict(zip(("k", "E", "w", "sign"), point.T))
    lr, rl, *comp = total
    cloud = open_band_points_from_components(static, *comp, cfg)
    p, chi = cloud["open_p"], cloud["open_chi"]
    return dict(
        k=cloud["open_k"],
        E=cloud["open_E"],
        left=p * (1 + chi) / 2,
        right=p * (1 - chi) / 2,
        TL=summarize_channel_matrix(lr, static["open_mask"])[0],
        TR=summarize_channel_matrix(rl, static["open_mask"])[0],
    )


def verify(fig, values):
    import numpy as np

    from figures.check import compare
    from floquet_scattering.storage import load

    ref = ROOT / "figures" / f"fig{fig:02}" / "reference"
    if fig == 3:
        data = load(ref / "figure3_plot_data.npz")
        e = data["finite4__E"]
        mask = np.abs((e + 0.25) % 0.5 - (17.5 * 0.5 / 64)) < 1e-10
        original = {k: data["finite4__" + k][mask] for k in ("k", "E", "w", "sign")}
    else:
        data = load(ref / "responses.npz")
        e = data["open_E_0"]
        mask = np.abs((e + 0.1) % 0.2 - (4.5 * 0.2 / 32)) < 1e-10
        original = {
            k: data[key][mask]
            for k, key in (
                ("k", "open_k_0"),
                ("E", "open_E_0"),
                ("left", "B_0_0"),
                ("right", "B_0_1"),
            )
        }
        t = data["T_E_0"]
        keep = np.abs((t + 0.1) % 0.2 - (4.5 * 0.2 / 32)) < 1e-10
        for k in ("TL", "TR"):
            original[k] = data["T_" + k[-1] + "_0"][keep]
            values[k] = values[k][np.isfinite(values[k])]
    return {k: compare(values[k], v, 1e-8, k) for k, v in original.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--figure", type=int, choices=[3, 5])
    args = parser.parse_args()
    single_thread()
    from floquet_scattering.storage import npz, record

    for fig, i, j in [(3, 2, 17), (5, 0, 4)]:
        if args.figure and args.figure != fig:
            continue
        out = ROOT / "runs" / "paper_points" / f"fig{fig:02}"
        values = solve(fig, i, j, args.workers)
        npz(out / "point.npz", **values)
        stats = verify(fig, values)
        print(fig, stats, flush=True)
        record(out / "check.json", stats)


if __name__ == "__main__":
    main()
