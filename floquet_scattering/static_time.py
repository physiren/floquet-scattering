"""Unit-cell transfer modes and matched static-lattice interfaces.
V0 denotes the amplitude of the uniform time modulation in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import eig, expm

from .modes import build_free_medium as free_basis
from .modes import build_medium_from_generator, medium_from_modes
from .phase_average import pair_time_reversal_bloch_modes_from_modes
from .scattering import join_layers


def build_free_medium(n_bottom, n_top, epsilon, omega):
    """Preserve the metadata convention of the transfer-matrix solver."""
    basis = free_basis(n_bottom, n_top, epsilon, omega)
    return dict(basis, NE=0, NB=basis["N"], modes=None, csp_error=0.0)


ModelName = Literal["static_time", "standing_wave"]


@dataclass(frozen=True)
class TransferResult:
    """Container returned by the high-level mode helpers."""

    model: str
    epsilon: float
    V: float
    V0: float
    omega: float
    n_bottom: int
    n_top: int
    x0: float
    x1: float
    x_steps: int
    F: np.ndarray
    N: int
    n_values: np.ndarray
    modes: dict
    csp_error: float


def frequency_indices(n_bottom: int, n_top: int) -> np.ndarray:
    if n_top < n_bottom:
        raise ValueError("n_top must be >= n_bottom")
    return np.arange(n_bottom, n_top + 1, dtype=np.int64)


def current_matrix(N: int) -> np.ndarray:
    """Return J for Y=[phi, d_x phi]^T and current j=-i Y^dagger J Y."""
    zero = np.zeros((N, N), dtype=np.complex128)
    eye = np.eye(N, dtype=np.complex128)
    return np.block([[zero, eye], [-eye, zero]])


def symplectic_current(Y: np.ndarray, N: int) -> float:
    J = current_matrix(N)
    return float(np.real(-1j * (Y.conj().T @ J @ Y)))


def normalize_wfv_columns(vecs: np.ndarray, N: int, floor: float = 1e-14) -> np.ndarray:
    """Normalize columns by the wave-function block ||phi||."""
    out = np.array(vecs, dtype=np.complex128, copy=True)
    for j in range(out.shape[1]):
        norm = np.linalg.norm(out[:N, j])
        if norm < floor:
            norm = np.linalg.norm(out[:, j])
        if norm >= floor:
            out[:, j] /= norm
    return out


def potential_fourier_static_time(q: int, x: float, V: float, V0: float) -> complex:
    """Fourier coefficient V_q(x) for V cos(2*pi*x)+V0 cos(omega*t)."""
    if q == 0:
        return V * np.cos(2.0 * np.pi * x)
    if abs(q) == 1:
        return 0.5 * V0
    return 0.0


def potential_fourier_standing_wave(q: int, x: float, V: float) -> complex:
    """Fourier coefficient V_q(x) for V cos(omega*t) cos(2*pi*x)."""
    if abs(q) == 1:
        return 0.5 * V * np.cos(2.0 * np.pi * x)
    return 0.0


def build_M_static_time(
    epsilon: float,
    x: float,
    V: float,
    V0: float,
    omega: float,
    n_bottom: int,
    n_top: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build M(x; epsilon) for V cos(2*pi*x)+V0 cos(omega*t)."""
    n_values = frequency_indices(n_bottom, n_top)
    N = len(n_values)
    M = np.zeros((N, N), dtype=np.complex128)

    for row, m in enumerate(n_values):
        for col, n in enumerate(n_values):
            if row == col:
                M[row, col] += -(epsilon + n * omega)
            M[row, col] += potential_fourier_static_time(int(m - n), x, V, V0)

    return M, n_values


def build_M_standing_wave(
    epsilon: float,
    x: float,
    V: float,
    omega: float,
    n_bottom: int,
    n_top: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build M(x; epsilon) for V cos(omega*t) cos(2*pi*x)."""
    n_values = frequency_indices(n_bottom, n_top)
    N = len(n_values)
    M = np.zeros((N, N), dtype=np.complex128)

    for row, m in enumerate(n_values):
        for col, n in enumerate(n_values):
            if row == col:
                M[row, col] += -(epsilon + n * omega)
            M[row, col] += potential_fourier_standing_wave(int(m - n), x, V)

    return M, n_values


def build_generator_from_M(M: np.ndarray) -> np.ndarray:
    """Build G=[[0,I],[M,0]] from a Fourier-component matrix M."""
    N = M.shape[0]
    if M.shape != (N, N):
        raise ValueError("M must be square")
    zero = np.zeros_like(M)
    eye = np.eye(N, dtype=np.complex128)
    return np.block([[zero, eye], [M, zero]])


def build_generator_non_sliding(
    epsilon: float,
    x: float,
    V: float,
    V0: float,
    omega: float,
    n_bottom: int,
    n_top: int,
    model: ModelName,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Build G(x; epsilon) for one of the supported non-sliding models."""
    if model == "static_time":
        M, n_values = build_M_static_time(epsilon, x, V, V0, omega, n_bottom, n_top)
    elif model == "standing_wave":
        M, n_values = build_M_standing_wave(epsilon, x, V, omega, n_bottom, n_top)
    else:
        raise ValueError(f"unsupported model: {model}")
    return build_generator_from_M(M), len(n_values), n_values


def transfer_matrix_midpoint(
    epsilon: float,
    V: float,
    V0: float,
    omega: float,
    n_bottom: int,
    n_top: int,
    model: ModelName,
    x0: float = 0.0,
    x1: float = 1.0,
    x_steps: int = 64,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute F(x1,x0) by midpoint products exp[G(x_mid) dx]."""
    if x_steps <= 0:
        raise ValueError("x_steps must be positive")
    dx = (x1 - x0) / x_steps
    n_values = frequency_indices(n_bottom, n_top)
    N = len(n_values)
    F = np.eye(2 * N, dtype=np.complex128)

    for i in range(x_steps):
        x_mid = x0 + (i + 0.5) * dx
        G, N_check, n_values_check = build_generator_non_sliding(
            epsilon, x_mid, V, V0, omega, n_bottom, n_top, model
        )
        if N_check != N or not np.array_equal(n_values_check, n_values):
            raise RuntimeError("inconsistent frequency basis during transfer build")
        F = expm(G * dx) @ F

    return F, N, n_values


def csp_residual(F: np.ndarray, N: int) -> float:
    """Relative residual of F^dagger J F = J."""
    J = current_matrix(N)
    residual = F.conj().T @ J @ F - J
    denom = max(np.linalg.norm(J), 1e-15)
    return float(np.linalg.norm(residual) / denom)


def diagonalize_transfer_modes(
    F: np.ndarray,
    N: int,
    cell_length: float = 1.0,
    tol: float = 1e-8,
    current_tol: float = 1e-8,
) -> dict:
    """Diagonalize a transfer matrix and classify modes.

    Classification mirrors the legacy generator-based convention:
    ``plus`` decay has |lambda|<1 over increasing x, ``minus`` decay has
    |lambda|>1, and unit-circle modes are split by the current sign.
    """
    lambdas, vecs = eig(F)
    vecs = normalize_wfv_columns(vecs, N)
    abs_lam = np.abs(lambdas)
    K = np.log(lambdas) / cell_length

    plus_decay_mask = abs_lam < 1.0 - tol
    minus_decay_mask = abs_lam > 1.0 + tol
    bloch_mask = ~(plus_decay_mask | minus_decay_mask)

    bloch_indices = np.where(bloch_mask)[0]
    currents = np.zeros(len(lambdas), dtype=np.float64)
    for idx in bloch_indices:
        currents[idx] = symplectic_current(vecs[:, idx], N)

    vecs_flux = vecs.copy()
    for idx in bloch_indices:
        current = currents[idx]
        if abs(current) > current_tol:
            vecs_flux[:, idx] /= np.sqrt(abs(current))

    plus_bloch_mask = np.zeros(len(lambdas), dtype=bool)
    minus_bloch_mask = np.zeros(len(lambdas), dtype=bool)
    plus_bloch_mask[bloch_indices] = currents[bloch_indices] > current_tol
    minus_bloch_mask[bloch_indices] = currents[bloch_indices] < -current_tol

    def sorted_take(
        mask: np.ndarray, key: np.ndarray, reverse: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = np.where(mask)[0]
        order = np.argsort(key[indices])
        if reverse:
            order = order[::-1]
        indices = indices[order]
        return K[indices], vecs_flux[:, indices], lambdas[indices]

    K_plus_decay, A_plus_decay, lambda_plus_decay = sorted_take(
        plus_decay_mask, abs_lam, reverse=False
    )
    K_minus_decay, A_minus_decay, lambda_minus_decay = sorted_take(
        minus_decay_mask, abs_lam, reverse=True
    )
    K_plus_bloch, A_plus_bloch, lambda_plus_bloch = sorted_take(
        plus_bloch_mask, currents, reverse=False
    )
    K_minus_bloch, A_minus_bloch, lambda_minus_bloch = sorted_take(
        minus_bloch_mask, currents, reverse=True
    )

    return {
        "K_plus_decay": K_plus_decay,
        "A_plus_decay": A_plus_decay,
        "lambda_plus_decay": lambda_plus_decay,
        "K_minus_decay": K_minus_decay,
        "A_minus_decay": A_minus_decay,
        "lambda_minus_decay": lambda_minus_decay,
        "K_plus_bloch": K_plus_bloch,
        "A_plus_bloch": A_plus_bloch,
        "lambda_plus_bloch": lambda_plus_bloch,
        "K_minus_bloch": K_minus_bloch,
        "A_minus_bloch": A_minus_bloch,
        "lambda_minus_bloch": lambda_minus_bloch,
        "lambda_all": lambdas,
        "K_all": K,
        "A_all": vecs,
        "current_all": currents,
    }


def compute_non_sliding_modes(
    epsilon: float,
    V: float,
    V0: float,
    omega: float,
    n_bottom: int,
    n_top: int,
    model: ModelName,
    x0: float = 0.0,
    x1: float = 1.0,
    x_steps: int = 64,
    tol: float = 1e-8,
    current_tol: float = 1e-8,
) -> TransferResult:
    """Compute one-cell transfer modes for a non-sliding lattice model."""
    F, N, n_values = transfer_matrix_midpoint(
        epsilon=epsilon,
        V=V,
        V0=V0,
        omega=omega,
        n_bottom=n_bottom,
        n_top=n_top,
        model=model,
        x0=x0,
        x1=x1,
        x_steps=x_steps,
    )
    modes = diagonalize_transfer_modes(
        F, N, cell_length=(x1 - x0), tol=tol, current_tol=current_tol
    )
    return TransferResult(
        model=model,
        epsilon=epsilon,
        V=V,
        V0=V0,
        omega=omega,
        n_bottom=n_bottom,
        n_top=n_top,
        x0=x0,
        x1=x1,
        x_steps=x_steps,
        F=F,
        N=N,
        n_values=n_values,
        modes=modes,
        csp_error=csp_residual(F, N),
    )


def compute_static_time_modes(
    epsilon: float,
    V: float,
    V0: float,
    omega: float,
    n_bottom: int,
    n_top: int,
    x_steps: int = 64,
) -> TransferResult:
    """Convenience wrapper for V cos(2*pi*x)+V0 cos(omega*t)."""
    return compute_non_sliding_modes(
        epsilon, V, V0, omega, n_bottom, n_top, model="static_time", x_steps=x_steps
    )


def compute_standing_wave_modes(
    epsilon: float,
    V: float,
    omega: float,
    n_bottom: int,
    n_top: int,
    x_steps: int = 64,
) -> TransferResult:
    """Convenience wrapper for V cos(omega*t) cos(2*pi*x)."""
    return compute_non_sliding_modes(
        epsilon, V, 0.0, omega, n_bottom, n_top, model="standing_wave", x_steps=x_steps
    )


def generator_csp_residual(G: np.ndarray, N: int) -> float:
    zero = np.zeros((N, N), dtype=np.complex128)
    eye = np.eye(N, dtype=np.complex128)
    J = np.block([[zero, eye], [-eye, zero]])
    return float(np.linalg.norm(G.conj().T @ J + J @ G))


def build_local_static_time_generator(
    epsilon: float,
    V: float,
    V0: float,
    omega: float,
    n_bottom: int,
    n_top: int,
    x0: float,
) -> tuple[np.ndarray, int]:
    n_values = np.arange(n_bottom, n_top + 1)
    N = len(n_values)
    M = np.zeros((N, N), dtype=np.complex128)
    spatial_value = V * np.cos(2.0 * np.pi * x0)
    for row, m in enumerate(n_values):
        for col, n in enumerate(n_values):
            if row == col:
                M[row, col] += -(epsilon + n * omega) + spatial_value
            if abs(int(m - n)) == 1:
                M[row, col] += 0.5 * V0
    zero = np.zeros_like(M)
    eye = np.eye(N, dtype=np.complex128)
    G = np.block([[zero, eye], [M, zero]])
    return G, N


def build_local_static_time_medium(
    epsilon: float,
    V: float,
    V0: float,
    omega: float,
    n_bottom: int,
    n_top: int,
    x0: float,
) -> dict:
    G, N = build_local_static_time_generator(epsilon, V, V0, omega, n_bottom, n_top, x0)
    return dict(build_medium_from_generator(G, N), csp_error=generator_csp_residual(G, N))


def build_bulk_static_time_medium(
    epsilon: float,
    V: float,
    V0: float,
    omega: float,
    n_bottom: int,
    n_top: int,
    x_steps: int,
) -> dict:
    transfer = compute_static_time_modes(
        epsilon=epsilon,
        V=V,
        V0=V0,
        omega=omega,
        n_bottom=n_bottom,
        n_top=n_top,
        x_steps=x_steps,
    )
    return dict(medium_from_modes(transfer.modes, transfer.N), csp_error=transfer.csp_error)


def build_ramp_boundary_with_bulk(
    length: float,
    n_bottom: int,
    n_top: int,
    epsilon: float,
    omega: float,
    V: float,
    V0: float,
    side: str,
    ramp_x_mesh: float,
    bulk_medium: dict,
) -> tuple[dict, float]:
    free_medium = build_free_medium(n_bottom, n_top, epsilon, omega)
    if length <= 0.0:
        return join_layers(free_medium, bulk_medium, [], 0.0, side), bulk_medium["csp_error"]

    n_mesh = max(1, int(np.round(length * ramp_x_mesh)))
    dx = length / n_mesh
    local_media = []
    csp_errors = [bulk_medium["csp_error"]]
    for j in range(n_mesh):
        factor = (j + 0.5) / n_mesh
        if side == "left":
            local_factor = factor
            x_phase = (j + 0.5) * dx - length
        elif side == "right":
            local_factor = 1.0 - factor
            x_phase = (j + 0.5) * dx
        else:
            raise ValueError("side must be 'left' or 'right'")
        medium_j = build_local_static_time_medium(
            epsilon=epsilon,
            V=V * local_factor,
            V0=V0 * local_factor,
            omega=omega,
            n_bottom=n_bottom,
            n_top=n_top,
            x0=x_phase,
        )
        local_media.append(medium_j)
        csp_errors.append(medium_j["csp_error"])

    return join_layers(free_medium, bulk_medium, local_media, dx, side), float(np.max(csp_errors))


def assemble_static_time_ramp(
    epsilon: float,
    V: float,
    V0: float,
    omega: float,
    n_bottom: int,
    n_top: int,
    ramp_length: float,
    ramp_x_mesh: float,
    cell_x_steps: int,
) -> tuple[dict, np.ndarray, float, float]:
    bulk = build_bulk_static_time_medium(
        epsilon, V, V0, omega, n_bottom, n_top, x_steps=cell_x_steps
    )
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
    NE = bulk["NE"]
    NB = bulk["NB"]
    plus_bloch = slice(NE, NE + NB)
    minus_bloch = slice(NE, NE + NB)
    static = {
        "epsilon": epsilon,
        "NE": NE,
        "NB": NB,
        "T1L_cut": left["TL"][plus_bloch, :],
        "T2L_cut": right["TL"][:, plus_bloch],
        "R2_cut": right["RL"][minus_bloch, plus_bloch],
        "R3_cut": left["RR"][plus_bloch, minus_bloch],
        "T1R_cut": right["TR"][minus_bloch, :],
        "T2R_cut": left["TR"][:, minus_bloch],
    }
    pairs, mismatch = pair_time_reversal_bloch_modes_from_modes(
        bulk["modes"], reciprocal_period=2.0 * np.pi, tol=5e-6
    )
    max_mismatch = float(np.max(mismatch)) if mismatch.size else 0.0
    max_csp = float(max(bulk["csp_error"], csp_left, csp_right))
    return static, pairs, max_mismatch, max_csp
