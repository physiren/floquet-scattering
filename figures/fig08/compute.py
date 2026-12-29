"""Convergence of the total injection weight in both Bloch sectors."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from floquet_scattering.channels import centered_quasienergy_midpoint_mesh
from floquet_scattering.modes import build_dual_space, build_free_medium, diagonalize_and_classify
from floquet_scattering.phase_average import trans_MC_on_wave
from floquet_scattering.scattering import build_interface_scattering
from floquet_scattering.storage import atomic, load, npz
from floquet_scattering.traveling import build_generator_matrix


def prepare(cfg, panel, j, eps):
    """Each propagating mode appears once, without repeated Fourier replicas."""
    lo, hi = cfg["n_bottom"], cfg["n_top"]
    G, n = build_generator_matrix(eps, cfg["V"], panel["V0"], cfg["omega"], lo, hi)
    modes = diagonalize_and_classify(G, n, tol=cfg["tol"])
    a, b, ap, bp, ne, nb = build_dual_space(modes, n)
    bulk = dict(A_plus=a, A_minus=b, A_sharp_plus=ap, A_sharp_minus=bp)
    free = build_free_medium(lo, hi, eps, cfg["omega"])
    left = build_interface_scattering(free, bulk)
    right = build_interface_scattering(bulk, free)
    keep = slice(ne, ne + nb)
    mask = eps + np.arange(lo, hi + 1) * cfg["omega"] > 0
    blocks = (
        left["TL"][keep, :],
        right["TR"][keep, :],
        right["RL"][keep, keep],
        left["RR"][keep, keep],
        mask,
    )
    ids = []
    for s, key in enumerate(("K_plus_bloch", "K_minus_bloch")):
        ids.extend((j, s, i, eps, k.real, k.imag) for i, k in enumerate(modes[key]))
    return blocks, np.array(ids)


def sample(task):
    blocks, sector, n, seed = task
    tl, tr, r2, r3, mask = blocks
    a = trans_MC_on_wave(tl, r2, r3, sector, n, seed)
    b = trans_MC_on_wave(tr, r3, r2, 1 - sector, n, seed + 10000019)
    return np.stack([a[:, mask].sum(axis=1), b[:, mask].sum(axis=1)])


def export(path, history):
    with atomic(path) as temp:
        np.savetxt(
            temp,
            history,
            fmt=("%d", "%.17g", "%.17g"),
            delimiter=",",
            header="scan_index,max_weight,min_weight",
            comments="",
        )


def scan(out, cfg, panel, mapper):
    path = out / panel["csv"]
    checkpoint = path.with_suffix(".npz")
    grid = centered_quasienergy_midpoint_mesh(cfg["omega"], panel["epsilon_mesh"])
    blocks, labels = zip(*(prepare(cfg, panel, j, eps) for j, eps in enumerate(grid)))
    ids = np.vstack(labels)
    total = np.zeros((3, len(ids)))
    history = []
    if checkpoint.exists():
        saved = load(checkpoint)
        if not np.array_equal(saved["ids"], ids):
            raise ValueError("The mode order has changed")
        total = saved["sums"]
        history = saved["history"].tolist()
        if total.shape != (3, len(ids)) or [row[0] for row in history] != list(
            range(1, len(history) + 1)
        ):
            raise ValueError("Inconsistent convergence checkpoint")
    target = cfg["batches"] or panel["paper_batches"]
    if target < len(history):
        raise ValueError("Run already past target")
    for batch in range(len(history), target):
        base = cfg["seed"] + 1000003 * batch
        jobs = (
            (block, s, cfg["chunk_points"], base + 10007 * j + 500000 * s)
            for j, block in enumerate(blocks)
            for s in (0, 1)
        )
        left, right = np.hstack(list(mapper(sample, jobs)))
        total += np.stack([left, right, left + right])
        mean = total[2] / (batch + 1)
        if not np.isfinite(mean).all():
            raise FloatingPointError("Non-finite modal weight")
        history.append([batch + 1, mean.max(), mean.min()])
        npz(checkpoint, ids=ids, sums=total, history=history)
        if batch < 10 or (batch + 1) % 50 == 0:
            print(path.name, history[-1], flush=True)
    export(path, history)


def compute(out, cfg, workers):
    if workers == 1:
        for panel in cfg["panels"]:
            scan(out, cfg, panel, map)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for panel in cfg["panels"]:
                scan(out, cfg, panel, pool.map)
