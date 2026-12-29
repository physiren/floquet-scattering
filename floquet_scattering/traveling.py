"""Traveling lattice in the moving frame and sliced interfaces."""
import numpy as np
from numba import jit

from .modes import build_free_medium, build_medium_from_generator
from .scattering import build_interface_scattering, join_layers


@jit(nopython=True, cache=True)
def build_generator_matrix_numba(epsilon, V, V0, omega, n_bottom, n_top, direction_flag):
    """Use +1 for a right-moving modulation and -1 for a left-moving one."""
    n_values = np.arange(n_bottom, n_top + 1)
    N = len(n_values)

    G = np.zeros((2 * N, 2 * N), dtype=np.complex128)

    for i in range(N):
        G[i, i] = (-1j) * direction_flag * 2 * np.pi * n_values[i]
        G[i + N, i + N] = (-1j) * direction_flag * 2 * np.pi * n_values[i]

    for i in range(N):
        G[i, i + N] = 1.0

    for i in range(N):
        G[i + N, i] = -(epsilon + n_values[i] * omega) + V0

    for i in range(N - 1):
        G[i + N, i + 1] = V / 2
        G[i + N + 1, i] = V / 2

    return G, N


def build_generator_matrix(epsilon, V, V0, omega, n_bottom, n_top, movedirect="right"):
    if movedirect == "right":
        direction_flag = 1
    elif movedirect == "left":
        direction_flag = -1
    else:
        raise ValueError("movedirect must be 'right' or 'left'")

    return build_generator_matrix_numba(epsilon, V, V0, omega, n_bottom, n_top, direction_flag)


def build_generator_matrix_with_phase(
    epsilon, V, V0, omega, n_bottom, n_top, movedirect="right", x_phase=0.0
):
    """Local generator for an interface slice at a specified spatial phase."""
    n_values = np.arange(n_bottom, n_top + 1)
    N = len(n_values)
    G = np.zeros((2 * N, 2 * N), dtype=np.complex128)

    for i in range(N):
        G[i, i + N] = 1.0
        G[i + N, i] = -(epsilon + n_values[i] * omega) + V0

    for i in range(N - 1):
        if movedirect == "right":
            G[i + N, i + 1] = V * np.exp(-2j * np.pi * x_phase) / 2.0
            G[i + N + 1, i] = V * np.exp(+2j * np.pi * x_phase) / 2.0
        elif movedirect == "left":
            G[i + N, i + 1] = V * np.exp(+2j * np.pi * x_phase) / 2.0
            G[i + N + 1, i] = V * np.exp(-2j * np.pi * x_phase) / 2.0
        else:
            raise ValueError("movedirect must be 'right' or 'left'")

    return G, N


def build_bulk_medium(epsilon, V, V0, omega, n_bottom, n_top, movedirect="right"):
    G, N = build_generator_matrix(epsilon, V, V0, omega, n_bottom, n_top, movedirect=movedirect)
    return build_medium_from_generator(G, N)


def build_local_ramp_medium(
    epsilon, omega, n_bottom, n_top, V, V0, factor, x_phase, movedirect="right"
):
    G, N = build_generator_matrix_with_phase(
        epsilon=epsilon,
        V=V * factor,
        V0=V0 * factor,
        omega=omega,
        n_bottom=n_bottom,
        n_top=n_top,
        movedirect=movedirect,
        x_phase=x_phase,
    )
    return build_medium_from_generator(G, N)


def build_ramp_interface_boundary(
    length, n_bottom, n_top, epsilon, omega, V, V0, movedirect="right", side="left", x_mesh=32
):
    """Connect a free lead to the bulk on the left, or the bulk to a free lead on the right."""
    if length <= 0:
        free = build_free_medium(n_bottom, n_top, epsilon, omega)
        bulk = build_bulk_medium(epsilon, V, V0, omega, n_bottom, n_top, movedirect=movedirect)
        return join_layers(free, bulk, [], 0.0, side)

    N_mesh = max(1, int(np.round(length * x_mesh)))
    dx = length / N_mesh

    free_medium = build_free_medium(n_bottom, n_top, epsilon, omega)
    bulk_medium = build_bulk_medium(epsilon, V, V0, omega, n_bottom, n_top, movedirect=movedirect)

    local_media = []
    for j in range(N_mesh):
        factor = (j + 0.5) / N_mesh
        if side == "left":
            x_phase = (j + 0.5) * dx - length
            local_factor = factor
        elif side == "right":
            x_phase = (j + 0.5) * dx
            local_factor = 1.0 - factor
        else:
            raise ValueError("side must be 'left' or 'right'")

        medium_j = build_local_ramp_medium(
            epsilon=epsilon,
            omega=omega,
            n_bottom=n_bottom,
            n_top=n_top,
            V=V,
            V0=V0,
            factor=local_factor,
            x_phase=x_phase,
            movedirect=movedirect,
        )
        local_media.append(medium_j)

    return join_layers(free_medium, bulk_medium, local_media, dx, side)


def assemble_transmission_static_hardcontact(
    epsilon, n_bottom, n_top, omega, V, V0, movedirect="right"
):
    bulk = build_bulk_medium(epsilon, V, V0, omega, n_bottom, n_top, movedirect=movedirect)
    free_medium = build_free_medium(n_bottom, n_top, epsilon, omega)

    left_boundary = build_interface_scattering(free_medium, bulk)  # free -> bulk
    right_boundary = build_interface_scattering(bulk, free_medium)  # bulk -> free

    NE = bulk["NE"]
    NB = bulk["NB"]
    plus_bloch = slice(NE, NE + NB)
    minus_bloch = slice(NE, NE + NB)

    return {
        "epsilon": epsilon,
        "bulk": bulk,
        "NE": NE,
        "NB": NB,
        "plus_bloch": plus_bloch,
        "minus_bloch": minus_bloch,
        "T1L_full": left_boundary["TL"],
        "T2L_full": right_boundary["TL"],
        "R2_full": right_boundary["RL"],
        "R3_full": left_boundary["RR"],
        "T1R_full": right_boundary["TR"],
        "T2R_full": left_boundary["TR"],
        "T1L_cut": left_boundary["TL"][plus_bloch, :],
        "T2L_cut": right_boundary["TL"][:, plus_bloch],
        "R2_cut": right_boundary["RL"][minus_bloch, plus_bloch],
        "R3_cut": left_boundary["RR"][plus_bloch, minus_bloch],
        "T1R_cut": right_boundary["TR"][minus_bloch, :],
        "T2R_cut": left_boundary["TR"][:, minus_bloch],
    }


def transmission_matrix_exact_from_static(static, center_length, direction="LR", use_full=True):
    bulk = static["bulk"]
    if use_full:
        D_plus = np.diag(np.exp(bulk["K_plus"] * center_length))
        D_minus = np.diag(np.exp(-bulk["K_minus"] * center_length))
        if direction == "LR":
            T1 = static["T1L_full"]
            T2 = static["T2L_full"]
            R2 = static["R2_full"]
            R3 = static["R3_full"]
            inv_mat = np.linalg.inv(
                np.eye(D_plus.shape[0], dtype=np.complex128) - D_plus @ R3 @ D_minus @ R2
            )
            return T2 @ inv_mat @ D_plus @ T1
        elif direction == "RL":
            T1 = static["T1R_full"]
            T2 = static["T2R_full"]
            R2 = static["R2_full"]
            R3 = static["R3_full"]
            inv_mat = np.linalg.inv(
                np.eye(D_minus.shape[0], dtype=np.complex128) - D_minus @ R2 @ D_plus @ R3
            )
            return T2 @ inv_mat @ D_minus @ T1
    else:
        D_plus = np.diag(np.exp(bulk["K_plus_bloch"] * center_length))
        D_minus = np.diag(np.exp(-bulk["K_minus_bloch"] * center_length))
        if direction == "LR":
            T1 = static["T1L_cut"]
            T2 = static["T2L_cut"]
            R2 = static["R2_cut"]
            R3 = static["R3_cut"]
            inv_mat = np.linalg.inv(
                np.eye(D_plus.shape[0], dtype=np.complex128) - D_plus @ R3 @ D_minus @ R2
            )
            return T2 @ inv_mat @ D_plus @ T1
        elif direction == "RL":
            T1 = static["T1R_cut"]
            T2 = static["T2R_cut"]
            R2 = static["R2_cut"]
            R3 = static["R3_cut"]
            inv_mat = np.linalg.inv(
                np.eye(D_minus.shape[0], dtype=np.complex128) - D_minus @ R2 @ D_plus @ R3
            )
            return T2 @ inv_mat @ D_minus @ T1
    raise ValueError("direction must be 'LR' or 'RL'")
