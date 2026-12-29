"""Use distinct phase streams for injection weights and transmission."""
from typing import Any

import numpy as np

from floquet_scattering.channels import E_R, centered_quasienergy_midpoint_mesh
from floquet_scattering.phase_average import trans_MC_on_wave, trans_MC_total
from floquet_scattering.storage import load, npz, parallel, record
from floquet_scattering.traveling import build_bulk_medium, build_ramp_interface_boundary

from .observables import (
    extract,
    open_band_points_from_components,
    summarize_channel_matrix,
    summary,
)


def compose_boundary(
    epsilon: float,
    panel: dict[str, Any],
    config: dict[str, Any],
    side: str,
) -> dict[str, np.ndarray]:
    V = float(config["V_over_ER"]) * E_R
    V0 = float(config["V0_over_ER"]) * E_R
    omega = float(config["omega_over_ER"]) * E_R
    n_bottom = int(config["n_bottom"])
    n_top = int(config["n_top"])
    movedirect = str(config.get("movedirect", "right"))
    ramp_x_mesh = int(config.get("ramp_x_mesh", 32))
    kind = str(panel.get("kind", "hard"))

    if kind not in ("hard", "ramp"):
        raise ValueError("Expected a hard interface or a linear ramp")
    ramp_length = 0.0
    if kind == "ramp":
        ramp_length = float(panel.get("ramp_length", 0.0))

    boundary = build_ramp_interface_boundary(
        ramp_length,
        n_bottom,
        n_top,
        epsilon,
        omega,
        V,
        V0,
        movedirect=movedirect,
        side=side,
        x_mesh=ramp_x_mesh,
    )
    return boundary


def build_static_payload(
    epsilon: float,
    panel: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    V = float(config["V_over_ER"]) * E_R
    V0 = float(config["V0_over_ER"]) * E_R
    omega = float(config["omega_over_ER"]) * E_R
    n_bottom = int(config["n_bottom"])
    n_top = int(config["n_top"])
    movedirect = str(config.get("movedirect", "right"))

    bulk = build_bulk_medium(epsilon, V, V0, omega, n_bottom, n_top, movedirect=movedirect)
    left = compose_boundary(epsilon, panel, config, "left")
    right = compose_boundary(epsilon, panel, config, "right")

    NE = int(bulk["NE"])
    NB = int(bulk["NB"])
    plus_bloch = slice(NE, NE + NB)
    minus_bloch = slice(NE, NE + NB)
    n_values = np.arange(n_bottom, n_top + 1, dtype=int)
    channel_energies = epsilon + n_values * omega

    return {
        "epsilon": np.array([float(epsilon)]),
        "n_values": n_values,
        "open_mask": channel_energies > 1e-12,
        "T1L": np.ascontiguousarray(left["TL"][plus_bloch, :]),
        "T2L": np.ascontiguousarray(right["TL"][:, plus_bloch]),
        "T1R": np.ascontiguousarray(right["TR"][minus_bloch, :]),
        "T2R": np.ascontiguousarray(left["TR"][:, minus_bloch]),
        "R2": np.ascontiguousarray(right["RL"][minus_bloch, plus_bloch]),
        "R3": np.ascontiguousarray(left["RR"][plus_bloch, minus_bloch]),
        "R1L": np.ascontiguousarray(left["RL"]),
        "R1R": np.ascontiguousarray(right["RR"]),
        "K_plus": np.asarray(bulk["K_plus_bloch"]),
        "K_minus": np.asarray(bulk["K_minus_bloch"]),
    }


def mc_chunk_average(
    static: dict[str, np.ndarray],
    N_MC: int,
    mc_chunks: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    chunks = max(1, int(mc_chunks))
    counts = np.full(chunks, int(N_MC) // chunks, dtype=int)
    counts[: int(N_MC) % chunks] += 1

    T_LR = None
    T_RL = None
    for ichunk, count in enumerate(counts):
        if count <= 0:
            continue
        chunk_seed = int(seed + 1000003 * ichunk)
        t_lr = trans_MC_total(
            static["T2L"],
            static["T1L"],
            static["R2"],
            static["R3"],
            0,
            N_MC=int(count),
            seed=chunk_seed,
        )
        t_rl = trans_MC_total(
            static["T2R"],
            static["T1R"],
            static["R2"],
            static["R3"],
            1,
            N_MC=int(count),
            seed=chunk_seed + 50021,
        )
        weight = count / float(N_MC)
        if T_LR is None:
            T_LR = weight * t_lr
            T_RL = weight * t_rl
        else:
            T_LR += weight * t_lr
            T_RL += weight * t_rl

    return T_LR, T_RL


def mc_open_band_components(
    static: dict[str, np.ndarray],
    N_MC: int,
    mc_chunks: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """MC-averaged injection weights into plus/minus Bloch sectors.

    This uses independent plus/minus phases through ``trans_MC_on_wave``.
    """
    chunks = max(1, int(mc_chunks))
    counts = np.full(chunks, int(N_MC) // chunks, dtype=int)
    counts[: int(N_MC) % chunks] += 1

    cL_plus = None
    cL_minus = None
    cR_plus = None
    cR_minus = None
    for ichunk, count in enumerate(counts):
        if count <= 0:
            continue
        chunk_seed = int(seed + 700001 * ichunk)
        a = trans_MC_on_wave(
            static["T1L"], static["R2"], static["R3"], 0, N_MC=int(count), seed=chunk_seed
        )
        b = trans_MC_on_wave(
            static["T1L"], static["R2"], static["R3"], 1, N_MC=int(count), seed=chunk_seed + 20011
        )
        c = trans_MC_on_wave(
            static["T1R"], static["R3"], static["R2"], 1, N_MC=int(count), seed=chunk_seed + 40009
        )
        d = trans_MC_on_wave(
            static["T1R"], static["R3"], static["R2"], 0, N_MC=int(count), seed=chunk_seed + 60013
        )
        weight = count / float(N_MC)
        if cL_plus is None:
            cL_plus = weight * a
            cL_minus = weight * b
            cR_plus = weight * c
            cR_minus = weight * d
        else:
            cL_plus += weight * a
            cL_minus += weight * b
            cR_plus += weight * c
            cR_minus += weight * d
    return cL_plus, cR_plus, cL_minus, cR_minus


def block(task):
    out, config, ip, j, eps = task
    filename = out / "blocks" / f"p{ip}_{j:03d}.npz"
    if filename.exists():
        return filename
    panel = config["panels"][ip]
    seed = config["seed"] + 100000 * panel["seed_index"] + j
    count = config["samples"]
    if config.get("refine"):
        count = 500000 if (ip, j) in {(0, 4), (1, 19)} else 200000
    chunks = (count + config["chunk_size"] - 1) // config["chunk_size"]
    s = build_static_payload(eps, panel, config)
    lr, rl = mc_chunk_average(s, count, chunks, seed)
    comp = mc_open_band_components(s, count, chunks, seed + 900001)
    data = open_band_points_from_components(s, *comp, config)
    for name, m in (
        ("LR", lr),
        ("RL", rl),
        ("R_L", abs(s["R1L"]) ** 2),
        ("R_R", abs(s["R1R"]) ** 2),
    ):
        total, diag, matrix = summarize_channel_matrix(m, s["open_mask"])
        data[name + "_total"] = total
        data[name + "_diag"] = diag
        if name.startswith("R_"):
            data[name + "_matrix"] = matrix
    npz(
        filename,
        **data,
        epsilon=eps,
        components=np.stack(comp),
        K_plus=s["K_plus"],
        K_minus=s["K_minus"],
        seed=seed,
        samples=count,
    )
    return filename


def compute(out, cfg, workers):
    omega = cfg["omega_over_ER"] * E_R
    grid = centered_quasienergy_midpoint_mesh(omega, cfg["eps_mesh"])
    ns = np.arange(cfg["n_bottom"], cfg["n_top"] + 1)
    energy = grid[None, :] + ns[:, None] * omega
    panels = range(len(cfg["panels"]))
    tasks = [(out, cfg, i, j, float(eps)) for i in panels for j, eps in enumerate(grid)]
    rows = [[] for _ in panels]
    for task, path in zip(tasks, parallel(block, tasks, workers)):
        print(path.name, flush=True)
        rows[task[2]].append(load(path))
    data = dict(
        actual_energy_grid=energy,
        open_incident_mask=energy > 1e-12,
        omega_over_ER=[cfg["omega_over_ER"]],
    )
    for key in rows[0][0]:
        if key.startswith("open_"):
            data[key] = np.concatenate([row[key] for panel in rows for row in panel])
        elif key.startswith(("LR_", "RL_", "R_")):
            data["mc_" + key] = np.stack(
                [np.stack([row[key] for row in panel], axis=-1) for panel in rows]
            )
    data["open_panel"] = np.concatenate(
        [np.full(row["open_k"].shape, i) for i in panels for row in rows[i]]
    )
    arrays = extract(data)
    npz(out / "responses.npz", **arrays)
    record(out / "plateau.json", summary(cfg, rows, arrays))
