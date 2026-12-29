"""Independent Bessel sidebands (a) and one-period FFT (b) under PBC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.special import jv

d = 1.0
b = 2.0 * np.pi / d
m = 0.5
E_R = np.pi**2

MODEL_MOVING_LATTICE = 0
MODEL_STATIC_TIME = 1
MODEL_STANDING_WAVE = 2


@dataclass(frozen=True)
class FFTParams:
    model_id: int
    V_over_ER: float
    V0_over_ER: float
    omega_over_ER: float
    g_bottom: int
    g_top: int
    freq_bottom: int
    freq_top: int
    k_mesh: int
    time_steps: int
    min_weight: float
    E_min_over_ER: float
    E_max_over_ER: float


@njit(cache=True)
def _fill_hamiltonian(
    H: np.ndarray,
    k: float,
    t: float,
    model_id: int,
    g_bottom: int,
    V: float,
    V0: float,
    omega: float,
) -> None:
    dim = H.shape[0]
    phase_re = np.cos(omega * t)
    phase_im = np.sin(omega * t)

    for i in range(dim):
        for j in range(dim):
            H[i, j] = 0.0 + 0.0j

    for i in range(dim):
        g = g_bottom + i
        p = k + g * b
        diag = p * p / (2.0 * m)
        if model_id == MODEL_STATIC_TIME:
            diag += V0 * phase_re
        else:
            diag += V0
        H[i, i] = diag + 0.0j

    for i in range(dim - 1):
        if model_id == MODEL_MOVING_LATTICE:
            # V cos(2*pi*x - omega*t)
            H[i, i + 1] = 0.5 * V * (phase_re + 1j * phase_im)
            H[i + 1, i] = 0.5 * V * (phase_re - 1j * phase_im)
        elif model_id == MODEL_STANDING_WAVE:
            # V cos(omega*t) cos(2*pi*x)
            H[i, i + 1] = 0.5 * V * phase_re + 0.0j
            H[i + 1, i] = 0.5 * V * phase_re + 0.0j
        else:
            # Static V cos(2*pi*x)
            H[i, i + 1] = 0.5 * V + 0.0j
            H[i + 1, i] = 0.5 * V + 0.0j


def _unitary_evolution_samples(
    k: float,
    model_id: int,
    g_bottom: int,
    g_top: int,
    V: float,
    V0: float,
    omega: float,
    time_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Record U(t_j) and U(T) using midpoint unitary time steps."""
    dim = g_top - g_bottom + 1
    period = 2.0 * np.pi / omega
    dt = period / time_steps

    samples = np.zeros((time_steps, dim, dim), dtype=np.complex128)
    U = np.eye(dim, dtype=np.complex128)
    H = np.zeros((dim, dim), dtype=np.complex128)

    for step in range(time_steps):
        samples[step] = U
        t_mid = (step + 0.5) * dt
        _fill_hamiltonian(H, k, t_mid, model_id, g_bottom, V, V0, omega)
        eigvals, eigvecs = np.linalg.eigh(H)
        phase = np.exp(-1j * eigvals * dt)
        U_step = (eigvecs * phase) @ eigvecs.conj().T
        U = U_step @ U

    return samples, U


def _safe_frequency_range(freq_bottom: int, freq_top: int, time_steps: int) -> tuple[int, int]:
    nyquist = time_steps // 2
    margin = 1
    lo = max(freq_bottom, -nyquist + margin)
    hi = min(freq_top, nyquist - margin)
    if hi < lo:
        raise ValueError("frequency range is outside the FFT Nyquist window")
    return lo, hi


def _max_energy_scale_over_ER(params: FFTParams) -> float:
    """Conservative scale used to prevent FFT aliasing from high spatial modes."""
    k_edges = (-np.pi, np.pi)
    g_edges = (params.g_bottom, params.g_top)
    max_kinetic = 0.0
    for kval in k_edges:
        for g in g_edges:
            p = kval + g * b
            max_kinetic = max(max_kinetic, abs(p * p / (2.0 * m)) / E_R)
    return max_kinetic + abs(params.V_over_ER) + abs(params.V0_over_ER) + 1.0


def _check_sampling_window(params: FFTParams) -> None:
    nyquist = params.time_steps // 2
    max_index_needed = int(np.ceil(_max_energy_scale_over_ER(params) / params.omega_over_ER))
    if max_index_needed >= nyquist - 1:
        required = 2 * (max_index_needed + 2)
        raise ValueError(
            "time steps too small for this spatial cutoff; "
            f"need at least {required}, or reduce g cutoff"
        )


def floquet_fft_points(
    params: FFTParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Compute k, extended energy, and FFT frequency weights.

    The algorithm is:
    1. integrate and record the one-period evolution operators U(t_j);
    2. diagonalize U(T) to get Floquet states at t=0;
    3. evolve each Floquet state through the stored U(t_j);
    4. remove the quasienergy phase and FFT the periodic Floquet mode;
    5. plot E = epsilon + n omega with the corresponding frequency weight.
    """
    if params.g_top < params.g_bottom:
        raise ValueError("g top must be >= g bottom")
    if params.E_max_over_ER <= params.E_min_over_ER:
        raise ValueError("Emax must be larger than Emin")
    if params.time_steps < 16:
        raise ValueError("time steps must be at least 16")
    if params.time_steps % 2:
        raise ValueError("time steps must be even for centered FFT frequencies")
    _check_sampling_window(params)

    dim = params.g_top - params.g_bottom + 1
    if dim > 96:
        raise ValueError(f"FFT matrix dimension {dim} exceeds the configured limit")

    freq_lo, freq_hi = _safe_frequency_range(params.freq_bottom, params.freq_top, params.time_steps)

    V = params.V_over_ER * E_R
    V0 = params.V0_over_ER * E_R
    omega = params.omega_over_ER * E_R
    period = 2.0 * np.pi / omega
    times = np.arange(params.time_steps, dtype=float) * (period / params.time_steps)
    fft_freqs = np.fft.fftshift(
        np.fft.fftfreq(params.time_steps, d=1.0 / params.time_steps)
    ).astype(int)

    k_grid = np.linspace(-np.pi, np.pi, params.k_mesh)
    k_out: list[float] = []
    e_out: list[float] = []
    w_out: list[float] = []

    for kval in k_grid:
        samples, U_T = _unitary_evolution_samples(
            float(kval),
            params.model_id,
            params.g_bottom,
            params.g_top,
            V,
            V0,
            omega,
            params.time_steps,
        )

        eigvals, eigvecs = np.linalg.eig(U_T)
        for state_index, lam in enumerate(eigvals):
            phi0 = eigvecs[:, state_index]
            norm = np.linalg.norm(phi0)
            if norm == 0:
                continue
            phi0 = phi0 / norm

            epsilon = -np.angle(lam) / period
            psi_t = np.einsum("tij,j->ti", samples, phi0)
            periodic_t = psi_t * np.exp(1j * epsilon * times)[:, None]
            coeff = np.fft.fftshift(np.fft.fft(periodic_t, axis=0) / params.time_steps, axes=0)
            weights = np.sum(np.abs(coeff) ** 2, axis=1)
            total = float(np.sum(weights))
            if total > 0:
                weights = weights / total

            for freq, weight in zip(fft_freqs, weights):
                if freq < freq_lo or freq > freq_hi:
                    continue
                if weight < params.min_weight:
                    continue
                # NumPy's FFT labels exp(-i*m*omega*t) by frequency q=-m.
                # A Floquet state with physical energy E satisfies
                # u(t)=exp(i*epsilon*t) psi(t)=exp[-i(E-epsilon)t],
                # hence E = epsilon - q*omega.
                extended_energy = (epsilon - freq * omega) / E_R
                if extended_energy < params.E_min_over_ER or extended_energy > params.E_max_over_ER:
                    continue
                k_out.append(kval / (2.0 * np.pi))
                e_out.append(extended_energy)
                w_out.append(float(weight))

    if not w_out:
        return np.asarray([]), np.asarray([]), np.asarray([]), (freq_lo, freq_hi)

    order = np.argsort(np.asarray(w_out))
    k_arr = np.asarray(k_out)[order]
    e_arr = np.asarray(e_out)[order]
    w_arr = np.asarray(w_out)[order]
    return k_arr, e_arr, w_arr, (freq_lo, freq_hi)


def compute_closed_reference(config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    closed_cfg = dict(config.get("closed", {}))
    panel = config["panels"][0]
    params = FFTParams(
        model_id=MODEL_STATIC_TIME,
        V_over_ER=float(config["V_over_ER"]),
        V0_over_ER=float(panel["V0_over_ER"]),
        omega_over_ER=float(config["omega_over_ER"]),
        g_bottom=int(closed_cfg.get("g_bottom", -4)),
        g_top=int(closed_cfg.get("g_top", 4)),
        freq_bottom=int(closed_cfg.get("freq_bottom", config["n_bottom"])),
        freq_top=int(closed_cfg.get("freq_top", config["n_top"])),
        k_mesh=int(closed_cfg.get("k_mesh", 181)),
        time_steps=int(closed_cfg.get("time_steps", 512)),
        min_weight=float(closed_cfg.get("min_weight", 1e-3)),
        E_min_over_ER=float(config["E_min_over_ER"]),
        E_max_over_ER=float(config["E_max_over_ER"]),
    )
    return floquet_fft_points(params)[:3]


def static_bands(k, gcut):
    """Static-equivalent bands and physical HF velocities, never sign(k)."""
    g = np.arange(-gcut, gcut + 1)
    H = (
        np.diag(4 * (g + k) ** 2)
        + 0.5 * np.diag(np.ones(2 * gcut), 1)
        + 0.5 * np.diag(np.ones(2 * gcut), -1)
    )
    energies, vecs = eigh(H)
    velocities = 4 * np.pi * np.sum((g + k)[:, None] * np.abs(vecs) ** 2, axis=0)
    return energies, velocities


def pbc_directions(data, gcut, weight_key):
    kval, energy = data["closed_k"], data["closed_E"]
    signs = np.zeros(len(kval))
    max_residual = 0.0
    for k in np.unique(kval):
        selected = np.flatnonzero(kval == k)
        band_e, band_v = static_bands(float(k), gcut)
        delta = energy[selected, None] - band_e[None, :]
        residual = np.abs(delta - 0.5 * np.rint(delta / 0.5))
        band = np.argmin(residual, axis=1)
        max_residual = max(max_residual, float(residual[np.arange(len(selected)), band].max()))
        v = band_v[band]
        signs[selected] = np.where(np.abs(v) < 1e-7, 0, np.sign(v))
    assert max_residual < 1e-6, (gcut, max_residual)
    return dict(k=kval, E=energy, w=data[weight_key], sign=signs), max_residual


def periodic(cfg):
    # The time modulation is uniform, so each replica has a Bessel weight.
    w = cfg["omega_over_ER"]
    replicas = np.arange(-40, 41)
    weights = jv(replicas, cfg["panels"][0]["V0_over_ER"] / w) ** 2
    points = []
    g = np.arange(-20, 21)
    for k in np.linspace(-0.5, 0.5, cfg["k_mesh_a"]):
        bands = eigh_tridiagonal(
            4 * (g + k) ** 2, np.full(40, cfg["V_over_ER"] / 2), eigvals_only=True
        )
        for energy in bands:
            fold = int(np.floor((energy + w / 2) / w))
            harmonic = fold + replicas
            E = energy - w * fold + w * harmonic
            keep = (weights > 1e-6) & (abs(harmonic) <= 40) & (E >= -0.25) & (E <= 1.25)
            points.extend((k, e, y) for e, y in zip(E[keep], weights[keep]))
    k, e, y = np.array(points).T
    a = dict(k=k, E=e, w=y, sign=np.ones_like(y))
    k, e, y = compute_closed_reference(cfg)
    b, res = pbc_directions(dict(closed_k=k, closed_E=e, w=y), 5, "w")
    return a, b, res
