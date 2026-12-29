"""Use d = hbar = 2m = 1. A sideband n has energy epsilon + n * omega."""
import numpy as np

E_R = np.pi**2


def centered_quasienergy_midpoint_mesh(omega: float, mesh: int) -> np.ndarray:
    """Midpoint mesh on [-omega/2, omega/2), symmetrically avoiding zero."""
    mesh = int(mesh)
    if mesh <= 0:
        raise ValueError("eps_mesh must be positive")
    if mesh % 4 != 0:
        raise ValueError("eps_mesh must be a multiple of 4 to avoid epsilon=0 symmetrically")
    d_eps = omega / mesh
    return np.linspace(-0.5 * omega + 0.5 * d_eps, 0.5 * omega - 0.5 * d_eps, mesh)


def actual_energy_grid_from_quasienergy(
    E_min: float,
    E_max: float,
    omega: float,
    eps_mesh: int,
) -> np.ndarray:
    """Build an actual-energy mesh by tiling a centered midpoint quasienergy grid."""
    eps_grid = centered_quasienergy_midpoint_mesh(omega, eps_mesh)
    n_min = int(np.floor((E_min - np.max(eps_grid)) / omega)) - 1
    n_max = int(np.ceil((E_max - np.min(eps_grid)) / omega)) + 1
    energies = []
    for n in range(n_min, n_max + 1):
        shifted = eps_grid + n * omega
        mask = (shifted > E_min) & (shifted < E_max) & (shifted > 0.0)
        energies.append(shifted[mask])
    if not energies:
        return np.empty(0, dtype=float)
    return np.unique(np.round(np.sort(np.concatenate(energies)), decimals=14))


def fold_energy_to_quasienergy(E: float, omega: float) -> tuple[float, int]:
    n_inc = int(np.floor(E / omega + 0.5))
    epsilon = E - n_inc * omega
    while epsilon <= -0.5 * omega:
        epsilon += omega
        n_inc -= 1
    while epsilon > 0.5 * omega:
        epsilon -= omega
        n_inc += 1
    return float(epsilon), int(n_inc)


def summarize_transmission_all_incident_from_matrix(
    T_sq, epsilon, omega, n_bottom, n_top, tol=1e-14
):
    n_values = np.arange(n_bottom, n_top + 1)
    n_chan = len(n_values)
    actual_energy_full = epsilon + n_values * omega
    open_mask = actual_energy_full > tol

    total_full = np.full(n_chan, np.nan, dtype=float)
    open_idx = np.where(open_mask)[0]
    if open_idx.size == 0:
        return {
            "actual_energy_full": actual_energy_full,
            "open_incident_mask_full": open_mask,
            "total_full": total_full,
        }

    for a in open_idx:
        total_full[a] = float(np.sum(T_sq[open_idx, a]))

    return {
        "actual_energy_full": actual_energy_full,
        "open_incident_mask_full": open_mask,
        "total_full": total_full,
    }
