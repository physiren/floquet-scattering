"""Use common propagation phases for TR partners, independent phases for a traveling lattice."""

import numpy as np
from numba import njit


def _wrap_to_center(value: np.ndarray | float, period: float) -> np.ndarray | float:
    return (value + 0.5 * period) % period - 0.5 * period


def bloch_wavenumbers_from_K(K: np.ndarray) -> np.ndarray:
    """Return k=Im(K) for propagating transfer/generator exponents."""
    return np.real(-1j * np.asarray(K, dtype=np.complex128))


def pair_time_reversal_bloch_modes(
    K_plus_bloch: np.ndarray,
    K_minus_bloch: np.ndarray,
    reciprocal_period: float = 2.0 * np.pi,
    tol: float = 1e-6,
    require_complete: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair plus/minus Bloch modes related by k -> -k.

    Returns
    -------
    pairs:
        Integer array with rows ``[plus_index, minus_index]``.
    mismatch:
        Absolute wrapped mismatch ``|k_plus + k_minus|`` for each pair.
    """
    k_plus = bloch_wavenumbers_from_K(K_plus_bloch)
    k_minus = bloch_wavenumbers_from_K(K_minus_bloch)

    if require_complete and len(k_plus) != len(k_minus):
        raise ValueError(f"plus/minus Bloch counts differ: {len(k_plus)} vs {len(k_minus)}")

    unused_minus = set(range(len(k_minus)))
    pairs: list[tuple[int, int]] = []
    mismatch: list[float] = []

    for ip, kp in enumerate(k_plus):
        if not unused_minus:
            if require_complete:
                raise ValueError("not enough minus Bloch modes to complete pairing")
            break
        candidates = np.asarray(sorted(unused_minus), dtype=int)
        errors = np.abs(_wrap_to_center(kp + k_minus[candidates], reciprocal_period))
        best_local = int(np.argmin(errors))
        im = int(candidates[best_local])
        err = float(errors[best_local])
        if err > tol and require_complete:
            raise ValueError(
                f"time-reversal pairing failed for plus index {ip}: mismatch={err:.3e}"
            )
        if err <= tol or not require_complete:
            pairs.append((ip, im))
            mismatch.append(err)
            unused_minus.remove(im)

    if require_complete and unused_minus:
        raise ValueError(f"unpaired minus Bloch modes remain: {sorted(unused_minus)}")

    return np.asarray(pairs, dtype=np.int64), np.asarray(mismatch, dtype=float)


def pair_time_reversal_bloch_modes_from_modes(
    modes: dict,
    reciprocal_period: float = 2.0 * np.pi,
    tol: float = 1e-6,
    require_complete: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper for a legacy-style mode dictionary."""
    return pair_time_reversal_bloch_modes(
        modes["K_plus_bloch"],
        modes["K_minus_bloch"],
        reciprocal_period=reciprocal_period,
        tol=tol,
        require_complete=require_complete,
    )


def validate_phase_pairs(
    n_plus: int,
    n_minus: int,
    pairs: np.ndarray,
    require_complete: bool = True,
) -> np.ndarray:
    """Validate and normalize an array of ``[plus_index, minus_index]`` pairs."""
    arr = np.asarray(pairs, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("pairs must have shape (n_pairs, 2)")
    if np.any(arr[:, 0] < 0) or np.any(arr[:, 0] >= n_plus):
        raise ValueError("plus index out of range in pairs")
    if np.any(arr[:, 1] < 0) or np.any(arr[:, 1] >= n_minus):
        raise ValueError("minus index out of range in pairs")
    if len(np.unique(arr[:, 0])) != arr.shape[0]:
        raise ValueError("duplicate plus index in pairs")
    if len(np.unique(arr[:, 1])) != arr.shape[0]:
        raise ValueError("duplicate minus index in pairs")
    if require_complete and (arr.shape[0] != n_plus or arr.shape[0] != n_minus):
        raise ValueError(
            f"incomplete pairing: {arr.shape[0]} pairs for n_plus={n_plus}, n_minus={n_minus}"
        )
    return np.ascontiguousarray(arr)


@njit(nogil=True, cache=True, fastmath=True, inline="always")
def _xorshift64star_next(state):
    x = state
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    state_next = x
    # 53-bit mantissa uniform in [0, 1)
    u = ((x * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return state_next, u


@njit(nogil=True, cache=True, fastmath=True)
def trans_MC_on_wave(T1, R2, R3, type, N_MC=10000, seed=-1):
    """Average internal Bloch-mode intensities over independent phases."""
    T1 = np.ascontiguousarray(T1)
    R2 = np.ascontiguousarray(R2)
    R3 = np.ascontiguousarray(R3)

    n_in = T1.shape[0]
    n_ext = T1.shape[1]
    n_out = R2.shape[0]

    I = np.eye(n_in)

    if type == 0:
        T_wave_sqr = np.zeros((n_in, n_ext), dtype=np.float64)
    else:
        T_wave_sqr = np.zeros((n_out, n_ext), dtype=np.float64)

    if seed >= 0:
        state = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    else:
        state = np.uint64(0xD1B54A32D192ED03) + np.uint64(n_in * 131 + n_out * 17 + n_ext * 7)

    for _ in range(N_MC):
        phases_in = np.empty(n_in, dtype=np.float64)
        phases_out = np.empty(n_out, dtype=np.float64)
        for i in range(n_in):
            state, u = _xorshift64star_next(state)
            phases_in[i] = u * (2.0 * np.pi)
        for i in range(n_out):
            state, u = _xorshift64star_next(state)
            phases_out[i] = u * (2.0 * np.pi)

        T1_randphase = np.zeros_like(T1, dtype=np.complex128)
        R2_randphase = np.zeros_like(R2, dtype=np.complex128)
        R3_randphase = np.zeros_like(R3, dtype=np.complex128)

        for i in range(n_in):
            phase_factor = np.exp(1j * phases_in[i])

            for j in range(n_ext):
                T1_randphase[i, j] = phase_factor * T1[i, j]

            for j in range(n_out):
                R3_randphase[i, j] = phase_factor * R3[i, j]

        for i in range(n_out):
            phase_factor = np.exp(1j * phases_out[i])

            for j in range(n_in):
                R2_randphase[i, j] = phase_factor * R2[i, j]

        inv_mat = np.linalg.inv(I - R3_randphase @ R2_randphase)

        if type == 0:
            T = inv_mat @ T1_randphase
        else:
            T = R2_randphase @ inv_mat @ T1_randphase

        T_wave_sqr += np.abs(T) ** 2 / N_MC

    return T_wave_sqr


@njit(nogil=True, cache=True, fastmath=True)
def _fill_time_reversal_phases(n_plus, n_minus, pairs, state):
    phase_plus = np.ones(n_plus, dtype=np.complex128)
    phase_minus = np.ones(n_minus, dtype=np.complex128)
    for ipair in range(pairs.shape[0]):
        state, u = _xorshift64star_next(state)
        theta = u * (2.0 * np.pi)
        c = np.cos(theta)
        s = np.sin(theta)
        ip = pairs[ipair, 0]
        im = pairs[ipair, 1]
        phase_plus[ip] = c + 1j * s
        # A TR partner has K_minus=-K_plus, but the left-moving propagation
        # across the sample is over -L.  Thus exp(-K_minus L)=exp(K_plus L),
        # so the paired propagation phases are the same, not conjugates.
        phase_minus[im] = c + 1j * s
    return phase_plus, phase_minus, state


@njit(nogil=True, cache=True, fastmath=True)
def _trans_MC_total_time_reversal_numba(T2, T1, R2, R3, direction_flag, pairs, N_MC, seed):
    T2 = np.ascontiguousarray(T2)
    T1 = np.ascontiguousarray(T1)
    R2 = np.ascontiguousarray(R2)
    R3 = np.ascontiguousarray(R3)

    n_ext_out = T2.shape[0]
    n_plus = R3.shape[0]
    n_in = T1.shape[1]
    n_minus = R2.shape[0]

    T_sq_avg = np.zeros((n_ext_out, n_in), dtype=np.float64)

    if seed >= 0:
        state = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    else:
        state = np.uint64(0xD1B54A32D192ED03) + np.uint64(n_ext_out * 131 + n_plus * 17 + n_in * 7)

    I_plus = np.eye(n_plus, dtype=np.complex128)
    I_minus = np.eye(n_minus, dtype=np.complex128)

    for _ in range(N_MC):
        phase_plus, phase_minus, state = _fill_time_reversal_phases(n_plus, n_minus, pairs, state)

        DpT1 = np.zeros_like(T1)
        DpR3 = np.zeros_like(R3)
        DmR2 = np.zeros_like(R2)

        for i in range(n_plus):
            for j in range(n_in):
                if i < T1.shape[0]:
                    DpT1[i, j] = phase_plus[i] * T1[i, j]
            for j in range(n_minus):
                DpR3[i, j] = phase_plus[i] * R3[i, j]

        for i in range(n_minus):
            for j in range(n_plus):
                DmR2[i, j] = phase_minus[i] * R2[i, j]

        if direction_flag == 0:
            inv_mat = np.linalg.inv(I_plus - DpR3 @ DmR2)
            T = T2 @ inv_mat @ DpT1
        else:
            DmT1 = np.zeros_like(T1)
            for i in range(n_minus):
                for j in range(n_in):
                    DmT1[i, j] = phase_minus[i] * T1[i, j]
            inv_mat = np.linalg.inv(I_minus - DmR2 @ DpR3)
            T = T2 @ inv_mat @ DmT1

        T_sq_avg += np.abs(T) ** 2 / N_MC

    return T_sq_avg


def trans_MC_total_time_reversal(
    T2,
    T1,
    R2,
    R3,
    direction_flag,
    pairs,
    N_MC: int = 10000,
    seed: int = -1,
    require_complete: bool = True,
):
    """Thermodynamic phase average with TR-paired Bloch phases.

    For each pair ``(plus_i, minus_j)``, one random angle is sampled and applied
    as ``phase_plus[i]=phase_minus[j]=exp(+i theta)``.  The plus/minus Bloch
    wavenumbers are opposite, but the two propagation distances in a round trip
    are also opposite.
    """
    n_plus = np.asarray(R3).shape[0]
    n_minus = np.asarray(R2).shape[0]
    pairs_checked = validate_phase_pairs(n_plus, n_minus, pairs, require_complete)
    return _trans_MC_total_time_reversal_numba(
        np.ascontiguousarray(T2),
        np.ascontiguousarray(T1),
        np.ascontiguousarray(R2),
        np.ascontiguousarray(R3),
        int(direction_flag),
        pairs_checked,
        int(N_MC),
        int(seed),
    )


def transmission_matrix_mc_from_static_time_reversal(
    static: dict,
    pairs,
    direction: str = "LR",
    N_MC: int = 10000,
    seed: int = -1,
):
    """Wrapper matching ``transmission_matrix_mc_from_static`` for paired phases."""
    if direction == "LR":
        return trans_MC_total_time_reversal(
            static["T2L_cut"],
            static["T1L_cut"],
            static["R2_cut"],
            static["R3_cut"],
            0,
            pairs,
            N_MC=N_MC,
            seed=seed,
        )
    if direction == "RL":
        return trans_MC_total_time_reversal(
            static["T2R_cut"],
            static["T1R_cut"],
            static["R2_cut"],
            static["R3_cut"],
            1,
            pairs,
            N_MC=N_MC,
            seed=seed,
        )
    raise ValueError("direction must be 'LR' or 'RL'")


@njit(nogil=True, cache=True, fastmath=True)
def _trans_MC_on_wave_time_reversal_numba(T1, R2, R3, type_id, pairs, N_MC, seed):
    T1 = np.ascontiguousarray(T1)
    R2 = np.ascontiguousarray(R2)
    R3 = np.ascontiguousarray(R3)

    n_in = T1.shape[0]
    n_ext = T1.shape[1]
    n_out = R2.shape[0]
    I = np.eye(n_in, dtype=np.complex128)

    if type_id == 0:
        T_wave_sqr = np.zeros((n_in, n_ext), dtype=np.float64)
    else:
        T_wave_sqr = np.zeros((n_out, n_ext), dtype=np.float64)

    if seed >= 0:
        state = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    else:
        state = np.uint64(0xD1B54A32D192ED03) + np.uint64(n_in * 131 + n_out * 17 + n_ext * 7)

    for _ in range(N_MC):
        phase_in, phase_out, state = _fill_time_reversal_phases(n_in, n_out, pairs, state)

        T1_phase = np.zeros_like(T1, dtype=np.complex128)
        R2_phase = np.zeros_like(R2, dtype=np.complex128)
        R3_phase = np.zeros_like(R3, dtype=np.complex128)

        for i in range(n_in):
            for j in range(n_ext):
                T1_phase[i, j] = phase_in[i] * T1[i, j]
            for j in range(n_out):
                R3_phase[i, j] = phase_in[i] * R3[i, j]

        for i in range(n_out):
            for j in range(n_in):
                R2_phase[i, j] = phase_out[i] * R2[i, j]

        inv_mat = np.linalg.inv(I - R3_phase @ R2_phase)
        if type_id == 0:
            T = inv_mat @ T1_phase
        else:
            T = R2_phase @ inv_mat @ T1_phase

        T_wave_sqr += np.abs(T) ** 2 / N_MC

    return T_wave_sqr


def trans_MC_on_wave_time_reversal(
    T1,
    R2,
    R3,
    type: int,
    pairs,
    N_MC: int = 10000,
    seed: int = -1,
    require_complete: bool = True,
):
    """Open-sector wave average with TR-paired Bloch phases.

    The paired plus/minus modes receive the same propagation phase, matching
    the convention used by ``trans_MC_total_time_reversal``.
    """
    n_in = np.asarray(T1).shape[0]
    n_out = np.asarray(R2).shape[0]
    pairs_checked = validate_phase_pairs(n_in, n_out, pairs, require_complete)
    return _trans_MC_on_wave_time_reversal_numba(
        np.ascontiguousarray(T1),
        np.ascontiguousarray(R2),
        np.ascontiguousarray(R3),
        int(type),
        pairs_checked,
        int(N_MC),
        int(seed),
    )


@njit(nogil=True, cache=True, fastmath=True)
def trans_MC_total(T2, T1, R2, R3, direction_flag, N_MC=10000, seed=-1):
    """Average the full transmission probability matrix for a long lattice.

    Direction 0 propagates left to right, direction 1 right to left.
    """
    T2 = np.ascontiguousarray(T2)
    T1 = np.ascontiguousarray(T1)
    R2 = np.ascontiguousarray(R2)
    R3 = np.ascontiguousarray(R3)

    n_ext_out = T2.shape[0]
    n_plus = T2.shape[1]
    n_in = T1.shape[1]
    n_minus = R2.shape[0]

    T_sq_avg = np.zeros((n_ext_out, n_in), dtype=np.float64)

    if seed >= 0:
        state = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    else:
        state = np.uint64(0xD1B54A32D192ED03) + np.uint64(n_ext_out * 131 + n_plus * 17 + n_in * 7)

    I_plus = np.eye(n_plus, dtype=np.complex128)
    I_minus = np.eye(n_minus, dtype=np.complex128)

    for _ in range(N_MC):
        phase_plus = np.empty(n_plus, dtype=np.complex128)
        phase_minus = np.empty(n_minus, dtype=np.complex128)

        for i in range(n_plus):
            state, u = _xorshift64star_next(state)
            theta = u * (2.0 * np.pi)
            phase_plus[i] = np.cos(theta) + 1j * np.sin(theta)

        for i in range(n_minus):
            state, u = _xorshift64star_next(state)
            theta = u * (2.0 * np.pi)
            phase_minus[i] = np.cos(theta) + 1j * np.sin(theta)

        DpT1 = np.zeros_like(T1)
        DpR3 = np.zeros_like(R3)
        DmR2 = np.zeros_like(R2)

        for i in range(n_plus):
            for j in range(n_in):
                DpT1[i, j] = phase_plus[i] * T1[i, j]
            for j in range(n_minus):
                DpR3[i, j] = phase_plus[i] * R3[i, j]

        for i in range(n_minus):
            for j in range(n_plus):
                DmR2[i, j] = phase_minus[i] * R2[i, j]

        if direction_flag == 0:
            inv_mat = np.linalg.inv(I_plus - DpR3 @ DmR2)
            T = T2 @ inv_mat @ DpT1
        else:
            DmT1 = np.zeros_like(T1)
            for i in range(n_minus):
                for j in range(n_in):
                    DmT1[i, j] = phase_minus[i] * T1[i, j]
            inv_mat = np.linalg.inv(I_minus - DmR2 @ DpR3)
            T = T2 @ inv_mat @ DmT1

        T_sq_avg += np.abs(T) ** 2 / N_MC

    return T_sq_avg
