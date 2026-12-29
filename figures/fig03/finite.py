"""TR-paired phase averages. Keep the original panel IDs in all seeds."""
import numpy as np

from floquet_scattering.channels import E_R, centered_quasienergy_midpoint_mesh
from floquet_scattering.phase_average import (
    bloch_wavenumbers_from_K,
    pair_time_reversal_bloch_modes_from_modes,
    trans_MC_on_wave_time_reversal,
)
from floquet_scattering.static_time import (
    build_bulk_static_time_medium,
    build_ramp_boundary_with_bulk,
)
from floquet_scattering.storage import npz, parallel


def k_to_first_bz_over_2pi(K: np.ndarray) -> np.ndarray:
    k = bloch_wavenumbers_from_K(K)
    return ((k + np.pi) % (2.0 * np.pi) - np.pi) / (2.0 * np.pi)


def build_open_static_payload(
    epsilon: float,
    panel: dict,
    config: dict,
) -> dict:
    V = float(config["V_over_ER"]) * E_R
    V0 = float(panel["V0_over_ER"]) * E_R
    omega = float(config["omega_over_ER"]) * E_R
    n_bottom = int(config["n_bottom"])
    n_top = int(config["n_top"])
    cell_x_steps = int(config["cell_x_steps"])
    ramp_x_mesh = float(config["ramp_x_mesh"])

    bulk = build_bulk_static_time_medium(
        epsilon, V, V0, omega, n_bottom, n_top, x_steps=cell_x_steps
    )
    boundary = str(panel.get("boundary", "hard"))
    ramp_length = float(panel.get("ramp_length", 0.0)) if boundary == "ramp" else 0.0
    left, csp_left = build_ramp_boundary_with_bulk(
        ramp_length,
        n_bottom,
        n_top,
        epsilon,
        omega,
        V,
        V0,
        side="left",
        ramp_x_mesh=ramp_x_mesh,
        bulk_medium=bulk,
    )
    right, csp_right = build_ramp_boundary_with_bulk(
        ramp_length,
        n_bottom,
        n_top,
        epsilon,
        omega,
        V,
        V0,
        side="right",
        ramp_x_mesh=ramp_x_mesh,
        bulk_medium=bulk,
    )

    NE = int(bulk["NE"])
    NB = int(bulk["NB"])
    bloch = slice(NE, NE + NB)
    pairs, mismatch = pair_time_reversal_bloch_modes_from_modes(
        bulk["modes"], reciprocal_period=2.0 * np.pi, tol=5e-6
    )
    n_values = np.arange(n_bottom, n_top + 1, dtype=int)
    channel_energies = epsilon + n_values * omega
    return {
        "epsilon": np.array([epsilon]),
        "n_values": n_values,
        "open_mask": channel_energies > 1e-12,
        "T1L": left["TL"][bloch, :],
        "T1R": right["TR"][bloch, :],
        "R2": right["RL"][bloch, bloch],
        "R3": left["RR"][bloch, bloch],
        "pairs": pairs,
        "K_plus": bulk["modes"]["K_plus_bloch"],
        "K_minus": bulk["modes"]["K_minus_bloch"],
        "pair_mismatch": np.array([float(np.max(mismatch)) if mismatch.size else 0.0]),
        "csp_error": np.array([float(max(bulk["csp_error"], csp_left, csp_right))]),
    }


def mc_component_average(
    static: dict, N_MC: int, mc_chunks: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T1L = static["T1L"]
    T1R = static["T1R"]
    R2 = static["R2"]
    R3 = static["R3"]
    pairs_pm = static["pairs"]
    pairs_mp = np.ascontiguousarray(pairs_pm[:, ::-1])

    chunks = max(1, int(mc_chunks))
    counts = np.full(chunks, N_MC // chunks, dtype=int)
    counts[: N_MC % chunks] += 1

    cL_plus = None
    cR_plus = None
    cL_minus = None
    cR_minus = None
    for ichunk, count in enumerate(counts):
        if count <= 0:
            continue
        chunk_seed = int(seed + 1000003 * ichunk)
        a = trans_MC_on_wave_time_reversal(
            T1L, R2, R3, 0, pairs_pm, N_MC=int(count), seed=chunk_seed
        )
        b = trans_MC_on_wave_time_reversal(
            T1R, R3, R2, 1, pairs_mp, N_MC=int(count), seed=chunk_seed + 20011
        )
        c = trans_MC_on_wave_time_reversal(
            T1L, R2, R3, 1, pairs_pm, N_MC=int(count), seed=chunk_seed + 40009
        )
        d = trans_MC_on_wave_time_reversal(
            T1R, R3, R2, 0, pairs_mp, N_MC=int(count), seed=chunk_seed + 60013
        )
        weight = count / float(N_MC)
        if cL_plus is None:
            cL_plus = weight * a
            cR_plus = weight * b
            cL_minus = weight * c
            cR_minus = weight * d
        else:
            cL_plus += weight * a
            cR_plus += weight * b
            cL_minus += weight * c
            cR_minus += weight * d

    return cL_plus, cR_plus, cL_minus, cR_minus


def measure(mean, difference, s, epsilon):
    energy = epsilon / np.pi**2 + 0.5 * s["n_values"]
    visible = (energy > 0) & (energy <= 5)
    show = np.maximum(mean[0, :, visible], mean[2, :, visible]) >= 1e-3
    delta = np.maximum(difference[0, :, visible], difference[2, :, visible])
    split = float(delta[show].max()) if np.any(show) else 0.0
    modal = np.r_[
        np.sum((mean[0] + mean[1])[:, energy > 0], axis=1),
        np.sum((mean[2] + mean[3])[:, energy > 0], axis=1),
    ]
    return modal, float(abs(modal - 1).max()), split


def adaptive(s, j, cfg):
    """Original lb=2 stopping test. The pilot points have two independent halves."""

    def batch(n, seed):
        return np.stack(mc_component_average(s, n, 1, seed))

    eps = s["epsilon"][0]
    pilot = None
    if j in cfg["pilot_indices"]:
        a, b = [batch(500000, 7137 + j * 10007 + i * 1000003) for i in range(2)]
        pilot = (a + b) / 2
        _, err, split = measure(pilot, abs(a - b), s, eps)
        if err <= 0.03 and split <= 0.015:
            return pilot, 1000000
    chunks = []
    for count in range(1, 21):
        chunks.append(batch(100000, 931137 + j * 10007 + count * 1000003))
        if pilot is not None:
            if count == 10:
                return (pilot + np.mean(chunks, axis=0)) / 2, 2000000
            continue
        if count not in (2, 4, 8, 10, 20):
            continue
        mean = np.mean(chunks, axis=0)
        half = count // 2
        difference = abs(np.mean(chunks[:half], axis=0) - np.mean(chunks[half:], axis=0))
        _, err, split = measure(mean, difference, s, eps)
        if (err <= 0.03 and split <= 0.015) or count == 20:
            return mean, count * 100000


def extension_counts(cfg):
    """Numbers of phase samples per component at the five extended midpoints."""
    return {
        (int(length), int(j)): count
        for length, points in cfg["paper_extensions"].items()
        for j, count in points.items()
    }


def extension_schedule(cfg, panel, j):
    """Return (samples, chunks, seed) in the original order, including both pilots."""
    length = panel["ramp_length"]
    count = extension_counts(cfg)[length, j]
    if length == 4:
        n = cfg["chunk_size"]
        first = cfg["seed"] + 100000 * panel["seed_index"] + j
        return [(5 * n, 5, first + 1000003 * k) for k in range(0, count // n, 5)]
    if length != 2:
        raise ValueError("Unexpected extended interface")
    pilot = (
        [(500000, 1, 7137 + 10007 * j + 1000003 * k) for k in range(2)]
        if j in cfg["pilot_indices"]
        else []
    )
    batches = count // 100000 - 5 * len(pilot)
    return pilot + [(100000, 1, 931137 + 10007 * j + 1000003 * k) for k in range(1, batches + 1)]


def _phase_batch(task):
    cache, s, job = task
    if cache is not None and cache.exists():
        with np.load(cache) as saved:
            if tuple(saved["schedule"]) != job:
                raise ValueError(f"Incompatible phase batch {cache}")
            return saved["c"]
    value = np.stack(mc_component_average(s, *job))
    if cache is not None:
        npz(cache, c=value, schedule=job)
    return value


def extended_result(cfg, panel, j, s, workers, cache=None):
    """Reduce in order, splitting by sample count rather than the number of jobs."""
    count = extension_counts(cfg)[panel["ramp_length"], j]
    jobs = extension_schedule(cfg, panel, j)
    weights = np.array([n for n, _, _ in jobs])
    cuts = np.flatnonzero(2 * weights.cumsum() == count)
    if weights.sum() != count or len(cuts) != 1:
        raise ValueError("Phase schedule must match the budget and have two equal halves")
    tasks = [
        (cache / f"{i:04d}.npz" if cache is not None else None, s, job)
        for i, job in enumerate(jobs)
    ]
    parts = list(parallel(_phase_batch, tasks, workers))
    cut = int(cuts[0]) + 1
    first = np.average(parts[:cut], axis=0, weights=weights[:cut])
    second = np.average(parts[cut:], axis=0, weights=weights[cut:])
    mean = (first + second) / 2
    delta = abs(first - second)
    _, err, split = measure(mean, delta, s, s["epsilon"][0])
    return dict(
        c=mean,
        half_difference=delta,
        modal=err,
        split=split,
        samples=count,
        kp=s["K_plus"],
        km=s["K_minus"],
        eps=s["epsilon"][0] / E_R,
        T=s["T1L"],
    )


def static_for_point(cfg, panel, j):
    omega = cfg["omega_over_ER"]
    if panel["seed_index"] == 2:
        # Retain the original evaluation order. Rounding epsilon can change mode order.
        eps = (-omega / 2 + (j + 0.5) * omega / cfg["eps_mesh"]) * E_R
    else:
        eps = float(centered_quasienergy_midpoint_mesh(omega * E_R, cfg["eps_mesh"])[j])
    return build_open_static_payload(eps, panel, cfg)


def block(task, workers=1):
    out, cfg, panel, j = task
    i = panel["seed_index"]
    dest = out / "blocks" / f"p{i}_{j:03d}.npz"
    extended = cfg.get("paper_protocol", False) and (panel["ramp_length"], j) in extension_counts(
        cfg
    )
    if dest.exists():
        if extended:
            with np.load(dest) as row:
                if (
                    row["samples"] != extension_counts(cfg)[panel["ramp_length"], j]
                    or "half_difference" not in row
                ):
                    raise ValueError(f"Incompatible extended block {dest}")
        return dest
    s = static_for_point(cfg, panel, j)
    if extended:
        data = extended_result(cfg, panel, j, s, workers, out / "phase_batches" / dest.stem)
        npz(dest, **data)
        return dest
    n = cfg["samples"]
    eps = s["epsilon"][0]
    refine = cfg.get("refine", False)
    diagnostic = {}
    if i == 2 and (refine or cfg.get("paper_protocol", False)):
        c, n = adaptive(s, j, cfg)
        if refine and j == 16:
            # Independently extend the point that reached the historical limit.
            fresh = np.mean(
                [
                    np.stack(mc_component_average(s, 100000, 1, 931137 + j * 10007 + k * 1000003))
                    for k in range(11, 31)
                ],
                axis=0,
            )
            _, base_err, _ = measure(c, np.zeros_like(c), s, eps)
            diagnostic.update(original_mean=c, original_n=n, original_modal_residual=base_err)
            delta = abs(c - fresh)
            c = (c * n + fresh * 2000000) / (n + 2000000)
            n += 2000000
            diagnostic["split"] = measure(c, delta, s, eps)[2]
    elif refine and i == 3 and 16 <= j <= 27:
        c, n, diagnostic["split"] = check_ramp(s, cfg["seed"] + 100000 * i + j, eps)
    else:
        chunks = 1 if i == 2 else (n + cfg["chunk_size"] - 1) // cfg["chunk_size"]
        seed = 931137 + j * 10007 + 1000003 if i == 2 else cfg["seed"] + 100000 * i + j
        c = mc_component_average(s, n, chunks, seed)
    npz(
        dest,
        c=np.stack(c),
        kp=s["K_plus"],
        km=s["K_minus"],
        T=s["T1L"],
        eps=eps / E_R,
        samples=n,
        **diagnostic,
    )
    return dest


def check_ramp(s, seed, eps):
    """Long-ramp window where narrow resonances slow phase sampling."""
    blocks = []
    for j in range(64):
        blocks.append(np.stack(mc_component_average(s, 50000, 1, seed + 1000003 * j)))
        if j + 1 in (4, 8, 16, 32, 64):
            n = len(blocks)
            avg = np.mean(blocks, axis=0)
            delta = abs(np.mean(blocks[: n // 2], axis=0) - np.mean(blocks[n // 2 :], axis=0))
            _, err, split = measure(avg, delta, s, eps)
            if err <= 0.03 and split <= 0.015:
                break
    return avg, n * 50000, split
