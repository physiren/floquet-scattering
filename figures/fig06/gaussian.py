"""Exact scattering through a Gaussian envelope discretized into local cells."""
from functools import partial

import numpy as np
from numba import njit

from floquet_scattering.modes import build_dual_space, diagonalize_and_classify, gen_free_space
from floquet_scattering.scattering import S_matrix_merge, semi_inf
from floquet_scattering.storage import parallel


@njit(cache=True)
def _build_gaussian_local_generator_numba(
    epsilon, x_center, sigma, V, V0, omega, n_bottom, n_top, direction_flag
):
    n_values = np.arange(n_bottom, n_top + 1)
    N = len(n_values)

    env = np.exp(-(x_center * x_center) / (2.0 * sigma * sigma))
    Vx = env * V
    V0x = env * V0

    G = np.zeros((2 * N, 2 * N), dtype=np.complex128)

    for i in range(N):
        G[i, i + N] = 1.0

    for i in range(N):
        G[i + N, i] = -(epsilon + n_values[i] * omega) + V0x

    if direction_flag > 0:
        phase_upper = np.exp(-2j * np.pi * x_center)
        phase_lower = np.exp(+2j * np.pi * x_center)
    else:
        phase_upper = np.exp(+2j * np.pi * x_center)
        phase_lower = np.exp(-2j * np.pi * x_center)

    for i in range(N - 1):
        G[i + N, i + 1] = 0.5 * Vx * phase_upper
        G[i + N + 1, i] = 0.5 * Vx * phase_lower

    return G


@njit(cache=True)
def _total_transmission_per_channel_numba(Tabs2, epsilon, n_bottom, n_top, omega):
    n_values = np.arange(n_bottom, n_top + 1)
    N = len(n_values)
    E_channels = np.empty(N, dtype=np.float64)
    open_mask = np.zeros(N, dtype=np.bool_)
    Ttot = np.empty(N, dtype=np.float64)

    for i in range(N):
        Ei = epsilon + n_values[i] * omega
        E_channels[i] = Ei
        if Ei > 0.0:
            open_mask[i] = True
            acc = 0.0
            for j in range(N):
                if epsilon + n_values[j] * omega > 0.0:
                    acc += Tabs2[j, i]
            Ttot[i] = acc
        else:
            open_mask[i] = False
            Ttot[i] = np.nan

    return Ttot, open_mask, E_channels


# ==================== local segment scattering ====================


def build_gaussian_local_generator(
    epsilon, x_center, sigma, V, V0, omega, n_bottom, n_top, movedirect="right"
):
    """Evaluate the envelope and spatial phase at the cell midpoint."""
    if movedirect == "right":
        direction_flag = 1
    elif movedirect == "left":
        direction_flag = -1
    else:
        raise ValueError("movedirect must be 'right' or 'left'")

    G = _build_gaussian_local_generator_numba(
        float(epsilon),
        float(x_center),
        float(sigma),
        float(V),
        float(V0),
        float(omega),
        int(n_bottom),
        int(n_top),
        int(direction_flag),
    )
    N = n_top - n_bottom + 1
    return G, N


def build_single_cell_scattering(
    epsilon, x_center, dx, sigma, V, V0, omega, n_bottom, n_top, movedirect="right"
):
    """Return TL, TR, RL, RR for one cell between free leads."""
    G, N = build_gaussian_local_generator(
        epsilon=epsilon,
        x_center=x_center,
        sigma=sigma,
        V=V,
        V0=V0,
        omega=omega,
        n_bottom=n_bottom,
        n_top=n_top,
        movedirect=movedirect,
    )

    result_dict = diagonalize_and_classify(G, N)
    A_plus, A_minus, A_sharp_plus, A_sharp_minus, _, _ = build_dual_space(result_dict, N)

    K_plus_decay = result_dict["K_plus_decay"]
    K_plus_bloch = result_dict["K_plus_bloch"]
    K_minus_decay = result_dict["K_minus_decay"]
    K_minus_bloch = result_dict["K_minus_bloch"]
    K_plus = np.concatenate([K_plus_decay, K_plus_bloch])
    K_minus = np.concatenate([K_minus_decay, K_minus_bloch])

    Fp, Fn, Fp_sharp, Fn_sharp = gen_free_space(n_bottom, n_top, epsilon, omega)

    TL_left, RL_left = semi_inf(
        Fp, Fn, Fp_sharp, Fn_sharp, A_plus, A_minus, A_sharp_plus, A_sharp_minus, "left"
    )
    TR_left, RR_left = semi_inf(
        Fp, Fn, Fp_sharp, Fn_sharp, A_plus, A_minus, A_sharp_plus, A_sharp_minus, "right"
    )
    TL_right, RL_right = semi_inf(
        A_plus, A_minus, A_sharp_plus, A_sharp_minus, Fp, Fn, Fp_sharp, Fn_sharp, "left"
    )
    TR_right, RR_right = semi_inf(
        A_plus, A_minus, A_sharp_plus, A_sharp_minus, Fp, Fn, Fp_sharp, Fn_sharp, "right"
    )

    D_plus = np.diag(np.exp(K_plus * dx))
    D_minus = np.diag(np.exp(-K_minus * dx))

    I = np.eye(N, dtype=np.complex128)

    inv1 = np.linalg.inv(I - D_plus @ RR_left @ D_minus @ RL_right)
    TL = TL_right @ inv1 @ D_plus @ TL_left
    RL = RL_left + TR_left @ D_minus @ RL_right @ inv1 @ D_plus @ TL_left

    inv2 = np.linalg.inv(I - D_minus @ RL_right @ D_plus @ RR_left)
    TR = TR_left @ inv2 @ D_minus @ TR_right
    RR = RR_right + TL_right @ D_plus @ RR_left @ inv2 @ D_minus @ TR_right

    return TL, TR, RL, RR


# ==================== full gaussian region scattering ====================


def build_gaussian_xmesh(sigma, x_max=None, x_mesh=32):
    if x_max is None:
        x_max = 4.0 * sigma
    if x_max <= 0:
        raise ValueError("x_max must be positive")

    total_length = 2.0 * x_max
    N_mesh = max(1, int(np.round(total_length * x_mesh)))
    dx = total_length / N_mesh
    x_centers = np.linspace(-x_max + 0.5 * dx, x_max - 0.5 * dx, N_mesh)
    return x_centers, dx, float(x_max), int(N_mesh)


def build_gaussian_region_scattering(
    epsilon,
    sigma,
    V,
    V0,
    omega,
    n_bottom,
    n_top,
    x_max=None,
    x_mesh=32,
    movedirect="right",
    x_centers=None,
    dx=None,
):
    """Join midpoint cells on [-x_max, x_max] in their spatial order."""
    if x_centers is None or dx is None:
        x_centers, dx, x_max, N_mesh = build_gaussian_xmesh(sigma=sigma, x_max=x_max, x_mesh=x_mesh)
    else:
        x_centers = np.asarray(x_centers, dtype=float)
        N_mesh = int(x_centers.size)
        if x_max is None:
            x_max = float(max(abs(x_centers[0]), abs(x_centers[-1])) + 0.5 * dx)

    N = n_top - n_bottom + 1
    TL = np.eye(N, dtype=np.complex128)
    TR = np.eye(N, dtype=np.complex128)
    RL = np.zeros((N, N), dtype=np.complex128)
    RR = np.zeros((N, N), dtype=np.complex128)

    for xc in x_centers:
        TL_seg, TR_seg, RL_seg, RR_seg = build_single_cell_scattering(
            epsilon=epsilon,
            x_center=float(xc),
            dx=dx,
            sigma=sigma,
            V=V,
            V0=V0,
            omega=omega,
            n_bottom=n_bottom,
            n_top=n_top,
            movedirect=movedirect,
        )
        TL, TR, RL, RR = S_matrix_merge(TL, TR, RL, RR, TL_seg, TR_seg, RL_seg, RR_seg)

    return {
        "TL": TL,
        "TR": TR,
        "RL": RL,
        "RR": RR,
        "x_max": float(x_max),
        "N_mesh": int(N_mesh),
        "dx": float(dx),
    }


# ==================== transmission extraction ====================


def total_transmission_per_channel(Tmat, epsilon, n_bottom, n_top, omega):
    """Sum flux-normalized probabilities over open outgoing channels."""
    Tabs2 = np.abs(np.asarray(Tmat, dtype=np.complex128)) ** 2
    return _total_transmission_per_channel_numba(
        Tabs2, float(epsilon), int(n_bottom), int(n_top), float(omega)
    )


def _compute_one_epsilon_gaussian(epsilon, p):
    S = build_gaussian_region_scattering(
        epsilon=float(epsilon),
        sigma=p["sigma"],
        V=p["V"],
        V0=p["V0"],
        omega=p["omega"],
        n_bottom=p["n_bottom"],
        n_top=p["n_top"],
        x_max=p["x_max"],
        x_mesh=p["x_mesh"],
        movedirect=p["movedirect"],
        x_centers=p["x_centers"],
        dx=p["dx"],
    )

    LR_total, _, _ = total_transmission_per_channel(
        S["TL"], float(epsilon), p["n_bottom"], p["n_top"], p["omega"]
    )
    RL_total, _, _ = total_transmission_per_channel(
        S["TR"], float(epsilon), p["n_bottom"], p["n_top"], p["omega"]
    )
    return float(epsilon), LR_total, RL_total


# ==================== scan ====================


def compute_gaussian_direct_transmission(
    epsilon_array,
    sigma,
    V,
    V0,
    omega,
    n_bottom,
    n_top,
    x_max=None,
    x_mesh=32,
    movedirect="right",
    max_workers=None,
):
    """Compute both transmission directions in channel by quasienergy order."""
    epsilon_array = np.asarray(epsilon_array, dtype=float)
    n_values = np.arange(n_bottom, n_top + 1)
    Nch = len(n_values)
    Neps = len(epsilon_array)

    actual_energy_grid = epsilon_array[None, :] + n_values[:, None] * omega
    open_mask = actual_energy_grid > 0.0

    LR_total = np.full((Nch, Neps), np.nan, dtype=float)
    RL_total = np.full((Nch, Neps), np.nan, dtype=float)

    x_centers, dx, x_max_use, N_mesh = build_gaussian_xmesh(sigma=sigma, x_max=x_max, x_mesh=x_mesh)

    worker_params = {
        "sigma": float(sigma),
        "V": float(V),
        "V0": float(V0),
        "omega": float(omega),
        "n_bottom": int(n_bottom),
        "n_top": int(n_top),
        "x_max": float(x_max_use),
        "x_mesh": int(x_mesh),
        "movedirect": str(movedirect),
        "x_centers": np.asarray(x_centers, dtype=float),
        "dx": float(dx),
    }

    for ie, (_, lr, rl) in enumerate(
        parallel(
            partial(_compute_one_epsilon_gaussian, p=worker_params), epsilon_array, max_workers
        )
    ):
        LR_total[:, ie] = lr
        RL_total[:, ie] = rl

    return {
        "epsilon": epsilon_array,
        "n_values": n_values,
        "actual_energy_grid": actual_energy_grid,
        "open_incident_mask": open_mask,
        "LR_total": LR_total,
        "RL_total": RL_total,
        "sigma": float(sigma),
        "V": float(V),
        "V0": float(V0),
        "omega": float(omega),
        "n_bottom": int(n_bottom),
        "n_top": int(n_top),
        "x_max": float(x_max_use),
        "x_mesh": int(x_mesh),
        "N_mesh": int(N_mesh),
        "dx": float(dx),
        "movedirect": str(movedirect),
        "max_workers": (None if max_workers is None else int(max_workers)),
    }
