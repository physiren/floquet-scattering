"""Two-port scattering. The suffix always denotes the side of incidence."""
import numpy as np
import scipy as sp


def semi_inf(
    A_plus, A_minus, A_sharp_plus, A_sharp_minus, B_plus, B_minus, B_sharp_plus, B_sharp_minus, side
):
    """Match the two half-spaces and return (transmission, reflection)."""
    if side == "left":
        TL = sp.linalg.inv(np.dot(A_sharp_plus, B_plus))
        RL = np.dot(np.dot(A_sharp_minus, B_plus), TL)
        return TL, RL

    elif side == "right":
        TR = sp.linalg.inv(np.dot(B_sharp_minus, A_minus))
        RR = np.dot(np.dot(B_sharp_plus, A_minus), TR)
        return TR, RR

    else:
        raise ValueError("side must be 'left' or 'right'")


def S_matrix_merge(T1L, T1R, R1L, R1R, T2L, T2R, R2L, R2R):
    N = np.size(T1L, 0)

    L_inv_term = np.linalg.inv(np.eye(N, dtype=np.complex128) - np.dot(R1R, R2L))
    TL = T2L @ L_inv_term @ T1L
    RL = R1L + T1R @ R2L @ L_inv_term @ T1L

    R_inv_term = np.linalg.inv(np.eye(N, dtype=np.complex128) - np.dot(R2L, R1R))
    TR = T1R @ R_inv_term @ T2R
    RR = R2R + T2L @ R1R @ R_inv_term @ T2R

    return TL, TR, RL, RR


def build_interface_scattering(left_medium, right_medium):
    """Match a sharp interface for incidence from both sides."""
    TL, RL = semi_inf(
        left_medium["A_plus"],
        left_medium["A_minus"],
        left_medium["A_sharp_plus"],
        left_medium["A_sharp_minus"],
        right_medium["A_plus"],
        right_medium["A_minus"],
        right_medium["A_sharp_plus"],
        right_medium["A_sharp_minus"],
        "left",
    )
    TR, RR = semi_inf(
        left_medium["A_plus"],
        left_medium["A_minus"],
        left_medium["A_sharp_plus"],
        left_medium["A_sharp_minus"],
        right_medium["A_plus"],
        right_medium["A_minus"],
        right_medium["A_sharp_plus"],
        right_medium["A_sharp_minus"],
        "right",
    )
    return {"TL": TL, "TR": TR, "RL": RL, "RR": RR}


def build_propagation_scattering(medium, length):
    """Propagate all modes over a uniform segment of the specified length."""
    if medium["K_plus"] is None or medium["K_minus"] is None:
        raise ValueError("A free lead has no internal propagation block")

    D_plus = np.diag(np.exp(medium["K_plus"] * length))
    D_minus = np.diag(np.exp(-medium["K_minus"] * length))
    N = medium["N"]

    return {
        "TL": D_plus,
        "TR": D_minus,
        "RL": np.zeros((N, N), dtype=np.complex128),
        "RR": np.zeros((N, N), dtype=np.complex128),
    }


def merge_scatterers(S1, S2):
    TL, TR, RL, RR = S_matrix_merge(
        S1["TL"],
        S1["TR"],
        S1["RL"],
        S1["RR"],
        S2["TL"],
        S2["TR"],
        S2["RL"],
        S2["RR"],
    )
    return {"TL": TL, "TR": TR, "RL": RL, "RR": RR}


def join_layers(free, bulk, media, dx, side):
    """Compose a ramp from left to right, preserving multiplication order."""
    if side not in ("left", "right"):
        raise ValueError("An interface side must be left or right")
    entrance, exit_medium = (free, bulk) if side == "left" else (bulk, free)
    if not media:
        return build_interface_scattering(entrance, exit_medium)
    chain = build_interface_scattering(entrance, media[0])
    for j, current in enumerate(media):
        chain = merge_scatterers(chain, build_propagation_scattering(current, dx))
        following = media[j + 1] if j + 1 < len(media) else exit_medium
        chain = merge_scatterers(chain, build_interface_scattering(current, following))
    return chain
