"""SAW current in experimental units, including both evanescent sectors."""
import numpy as np
from numba import njit

from floquet_scattering.channels import (
    centered_quasienergy_midpoint_mesh as make_midpoint_quasienergy_mesh,
)
from floquet_scattering.channels import summarize_transmission_all_incident_from_matrix
from floquet_scattering.storage import parallel
from floquet_scattering.traveling import (
    assemble_transmission_static_hardcontact,
    transmission_matrix_exact_from_static,
)

E_CHARGE = 1.602176634e-19  # C
H_PLANCK = 6.62607015e-34  # J s
HBAR = 1.054571817e-34  # J s
M_E = 9.1093837015e-31  # kg
KB_MEV_PER_K = 8.617333262145e-2  # meV/K


def energy_unit_meV(m_eff_factor, d_nm):
    """Energy unit hbar^2/(2 m_eff d^2) in meV."""
    m_eff = float(m_eff_factor) * M_E
    d_m = float(d_nm) * 1e-9
    E_unit_J = HBAR * HBAR / (2.0 * m_eff * d_m * d_m)
    return E_unit_J / (E_CHARGE * 1e-3)


def photon_energy_meV_from_GHz(freq_GHz):
    """Convert a drive frequency in GHz to hf in meV."""
    return H_PLANCK * float(freq_GHz) * 1e9 / (E_CHARGE * 1e-3)


def build_physical_scales(m_eff_factor, d_nm, freq_GHz):
    E_unit = energy_unit_meV(m_eff_factor, d_nm)
    hf_meV = photon_energy_meV_from_GHz(freq_GHz)
    omega = hf_meV / E_unit  # dimensionless spacing = hf / E_*
    return {
        "m_eff_factor": float(m_eff_factor),
        "d_nm": float(d_nm),
        "freq_GHz": float(freq_GHz),
        "hf_meV": float(hf_meV),
        "E_unit_meV": float(E_unit),
        "omega": float(omega),
    }


def _merge_duplicate_x(x, y):
    if x.size <= 1:
        return x, y
    xs = [x[0]]
    ys = [y[0]]
    counts = [1]
    for i in range(1, len(x)):
        if abs(x[i] - xs[-1]) < 1e-12:
            ys[-1] += y[i]
            counts[-1] += 1
        else:
            xs.append(x[i])
            ys.append(y[i])
            counts.append(1)
    return np.asarray(xs), np.asarray(ys) / np.asarray(counts)


def flatten_transmission_curve(energy_grid_dimless, total_grid, mask_grid, E_unit_meV):
    valid = np.isfinite(total_grid) & mask_grid
    x = np.asarray(energy_grid_dimless[valid], dtype=float)
    y = np.asarray(total_grid[valid], dtype=float)
    if x.size == 0:
        return np.array([]), np.array([])
    order = np.argsort(x, kind="mergesort")
    x = x[order]
    y = y[order]
    x, y = _merge_duplicate_x(x, y)
    return x * E_unit_meV, y


@njit(cache=True)
def _fermi_scalar(E, mu, kBT):
    if kBT <= 0:
        return 1.0 if E <= mu else 0.0
    z = (E - mu) / kBT
    if z > 60.0:
        return 0.0
    if z < -60.0:
        return 1.0
    return 1.0 / (1.0 + np.exp(z))


@njit(cache=True)
def _integrate_current_ratio(mu_values, E_grid, Tdiff_grid, kBT_meV, hf_meV):
    n_mu = mu_values.size
    out = np.zeros(n_mu, dtype=np.float64)
    if E_grid.size < 2 or hf_meV <= 0:
        return out
    for im in range(n_mu):
        mu = mu_values[im]
        acc = 0.0
        for i in range(E_grid.size - 1):
            E0 = E_grid[i]
            E1 = E_grid[i + 1]
            f0 = _fermi_scalar(E0, mu, kBT_meV)
            f1 = _fermi_scalar(E1, mu, kBT_meV)
            y0 = Tdiff_grid[i] * f0
            y1 = Tdiff_grid[i + 1] * f1
            acc += 0.5 * (y0 + y1) * (E1 - E0)
        out[im] = acc / hf_meV
    return out


def _compute_one_V_row(task):
    (
        iv,
        V_meV,
        mu_values_meV,
        scales,
        V0_meV,
        L_periods,
        temperature_K,
        n_bottom,
        n_top,
        eps_mesh,
        movedirect,
        exact_use_full,
    ) = task

    E_unit_meV = scales["E_unit_meV"]
    omega = scales["omega"]
    hf_meV = scales["hf_meV"]
    V_dimless = float(V_meV) / E_unit_meV
    V0_dimless = float(V0_meV) / E_unit_meV

    epsilon_array = make_midpoint_quasienergy_mesh(omega, eps_mesh)
    n_values = np.arange(n_bottom, n_top + 1)
    energy_grid_dimless = epsilon_array[None, :] + n_values[:, None] * omega
    open_mask = energy_grid_dimless > 0.0

    total_L = np.full_like(energy_grid_dimless, np.nan, dtype=float)
    total_R = np.full_like(energy_grid_dimless, np.nan, dtype=float)

    for ie, eps in enumerate(epsilon_array):
        static = assemble_transmission_static_hardcontact(
            epsilon=float(eps),
            n_bottom=n_bottom,
            n_top=n_top,
            omega=omega,
            V=V_dimless,
            V0=V0_dimless,
            movedirect=movedirect,
        )
        T_L = transmission_matrix_exact_from_static(
            static, float(L_periods), direction="LR", use_full=exact_use_full
        )
        T_R = transmission_matrix_exact_from_static(
            static, float(L_periods), direction="RL", use_full=exact_use_full
        )
        obs_L = summarize_transmission_all_incident_from_matrix(
            np.abs(T_L) ** 2, float(eps), omega, n_bottom, n_top
        )
        obs_R = summarize_transmission_all_incident_from_matrix(
            np.abs(T_R) ** 2, float(eps), omega, n_bottom, n_top
        )
        total_L[:, ie] = obs_L["total_full"]
        total_R[:, ie] = obs_R["total_full"]

    x_meV, yL = flatten_transmission_curve(energy_grid_dimless, total_L, open_mask, E_unit_meV)
    xR_meV, yR = flatten_transmission_curve(energy_grid_dimless, total_R, open_mask, E_unit_meV)

    if x_meV.size < 2 or xR_meV.size < 2:
        return {
            "iv": iv,
            "current_ratio_row": np.zeros_like(mu_values_meV, dtype=float),
            "E_max_covered_meV": 0.0,
        }

    E_min = max(0.0, float(max(np.min(x_meV), np.min(xR_meV))))
    E_max = float(min(np.max(x_meV), np.max(xR_meV)))
    x = np.unique(np.concatenate([x_meV, xR_meV]))
    x = x[(x >= E_min) & (x <= E_max)]
    if x.size < 2:
        return {
            "iv": iv,
            "current_ratio_row": np.zeros_like(mu_values_meV, dtype=float),
            "E_max_covered_meV": E_max,
        }

    yLi = np.interp(x, x_meV, yL)
    yRi = np.interp(x, xR_meV, yR)
    tdiff = yLi - yRi
    kBT_meV = KB_MEV_PER_K * float(temperature_K)
    current_ratio = _integrate_current_ratio(
        np.asarray(mu_values_meV, dtype=np.float64),
        x.astype(np.float64),
        tdiff.astype(np.float64),
        kBT_meV,
        float(hf_meV),
    )
    return {
        "iv": iv,
        "current_ratio_row": current_ratio,
        "E_max_covered_meV": E_max,
    }


def compute_transport_heatmap(
    mu_values_meV,
    V_values_meV,
    m_eff_factor,
    d_nm,
    freq_GHz,
    V0_meV,
    L_periods,
    temperature_K,
    n_bottom,
    n_top,
    eps_mesh,
    movedirect="right",
    exact_use_full=True,
    current_unit="2ef",
    max_workers=None,
):
    """Return I/(2ef) and the log deficit over the amplitude and chemical potential grid."""

    mu_values_meV = np.asarray(mu_values_meV, dtype=float)
    V_values_meV = np.asarray(V_values_meV, dtype=float)
    if current_unit.lower() not in ("2ef",):
        raise ValueError("current_unit only supports '2ef'")

    scales = build_physical_scales(m_eff_factor, d_nm, freq_GHz)
    tasks = [
        (
            iv,
            float(Vm),
            mu_values_meV,
            scales,
            V0_meV,
            L_periods,
            temperature_K,
            n_bottom,
            n_top,
            eps_mesh,
            movedirect,
            exact_use_full,
        )
        for iv, Vm in enumerate(V_values_meV)
    ]

    current_ratio_map = np.zeros((len(V_values_meV), len(mu_values_meV)), dtype=float)
    E_max_rows = np.zeros(len(V_values_meV), dtype=float)
    for row in parallel(_compute_one_V_row, tasks, max_workers):
        current_ratio_map[row["iv"], :] = row["current_ratio_row"]
        E_max_rows[row["iv"]] = row["E_max_covered_meV"]
    data = {
        "mu_values_meV": mu_values_meV,
        "V_values_meV": V_values_meV,
        "current_ratio_map": current_ratio_map,
        "logdev_map": np.log10(np.maximum(1 - current_ratio_map, 1e-12)),
        "m_eff_factor": float(m_eff_factor),
        "d_nm": float(d_nm),
        "freq_GHz": float(freq_GHz),
        "hf_meV": float(scales["hf_meV"]),
        "E_unit_meV": float(scales["E_unit_meV"]),
        "omega": float(scales["omega"]),
        "V0_meV": float(V0_meV),
        "L_periods": float(L_periods),
        "temperature_K": float(temperature_K),
        "n_bottom": int(n_bottom),
        "n_top": int(n_top),
        "eps_mesh": int(eps_mesh),
        "movedirect": str(movedirect),
        "exact_use_full": bool(exact_use_full),
        "current_unit": "2ef",
        "E_max_covered_meV": float(np.min(E_max_rows[E_max_rows > 0]))
        if np.any(E_max_rows > 0)
        else 0.0,
    }
    return data
