"""Long-lattice mode weights, transmission, current and interface reflection."""
from typing import Any

import numpy as np

from floquet_scattering.channels import E_R


def k_from_K(K: np.ndarray) -> np.ndarray:
    kval = np.imag(np.asarray(K, dtype=np.complex128))
    return ((kval + np.pi) % (2.0 * np.pi) - np.pi) / (2.0 * np.pi)


def open_band_points_from_components(
    static: dict[str, np.ndarray],
    cL_plus: np.ndarray,
    cR_plus: np.ndarray,
    cL_minus: np.ndarray,
    cR_minus: np.ndarray,
    config: dict[str, Any],
    min_store_weight: float = 1e-6,
) -> dict[str, np.ndarray]:
    epsilon = float(static["epsilon"][0])
    omega = float(config["omega_over_ER"]) * E_R
    n_values = np.asarray(static["n_values"], dtype=int)
    energies = (epsilon + n_values * omega) / E_R
    open_mask = np.asarray(static["open_mask"], dtype=bool)
    e_min = float(config["E_min_over_ER"])
    e_max = float(config["E_max_over_ER"])

    out_k: list[float] = []
    out_e: list[float] = []
    out_p: list[float] = []
    out_chi: list[float] = []

    for k_modes, left, right in (
        (k_from_K(static["K_plus"]), cL_plus, cR_plus),
        (k_from_K(static["K_minus"]), cL_minus, cR_minus),
    ):
        total = left + right
        for imode, kval in enumerate(k_modes):
            for ichan, energy in enumerate(energies):
                if (not open_mask[ichan]) or energy < e_min or energy > e_max:
                    continue
                p_val = float(total[imode, ichan])
                if not np.isfinite(p_val) or p_val < min_store_weight:
                    continue
                chi = float((left[imode, ichan] - right[imode, ichan]) / max(p_val, 1e-15))
                out_k.append(float(kval))
                out_e.append(float(energy))
                out_p.append(p_val)
                out_chi.append(float(np.clip(chi, -1.0, 1.0)))

    return {
        "open_k": np.asarray(out_k, dtype=float),
        "open_E": np.asarray(out_e, dtype=float),
        "open_p": np.asarray(out_p, dtype=float),
        "open_chi": np.asarray(out_chi, dtype=float),
    }


def summarize_channel_matrix(
    matrix: np.ndarray,
    open_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_chan = matrix.shape[0]
    total = np.full(n_chan, np.nan, dtype=float)
    diag = np.full(n_chan, np.nan, dtype=float)
    visible = np.full(matrix.shape, np.nan, dtype=float)
    open_idx = np.where(open_mask)[0]
    for alpha in open_idx:
        total[alpha] = float(np.sum(matrix[open_idx, alpha]))
        diag[alpha] = float(matrix[alpha, alpha])
        visible[open_idx, alpha] = matrix[open_idx, alpha]
    return total, diag, visible


def collect_curve(
    energy_grid: np.ndarray,
    y_grid: np.ndarray,
    mask_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(y_grid) & mask_grid
    x = np.asarray(energy_grid[valid], dtype=float) / E_R
    y = np.asarray(y_grid[valid], dtype=float)
    if x.size == 0:
        return x, y
    order = np.argsort(x, kind="mergesort")
    x = x[order]
    y = y[order]
    xs = [x[0]]
    ys = [y[0]]
    counts = [1]
    for i in range(1, x.size):
        if abs(x[i] - xs[-1]) < 1e-12:
            ys[-1] += y[i]
            counts[-1] += 1
        else:
            xs.append(x[i])
            ys.append(y[i])
            counts.append(1)
    return np.asarray(xs), np.asarray(ys) / np.asarray(counts)


def integrated_asymmetry(
    data: dict[str, np.ndarray], panel_index: int
) -> tuple[np.ndarray, np.ndarray]:
    energy_grid = data["actual_energy_grid"]
    mask_grid = data["open_incident_mask"]
    x_lr, y_lr = collect_curve(energy_grid, data["mc_LR_total"][panel_index], mask_grid)
    x_rl, y_rl = collect_curve(energy_grid, data["mc_RL_total"][panel_index], mask_grid)
    if x_lr.size < 2 or x_rl.size < 2:
        return np.empty(0), np.empty(0)
    xmin = max(0.0, float(np.nanmin(x_lr)), float(np.nanmin(x_rl)))
    xmax = min(float(np.nanmax(x_lr)), float(np.nanmax(x_rl)))
    x = np.unique(np.concatenate([x_lr, x_rl]))
    x = x[(x >= xmin) & (x <= xmax)]
    if x.size < 2:
        return np.empty(0), np.empty(0)
    diff = np.interp(x, x_lr, y_lr) - np.interp(x, x_rl, y_rl)
    cum = np.zeros_like(x)
    cum[1:] = np.cumsum(0.5 * (diff[1:] + diff[:-1]) * np.diff(x))
    omega_over_ER = float(data["omega_over_ER"][0])
    if omega_over_ER > 0:
        cum = cum / omega_over_ER
    return x, cum


def extract(d):
    out = {}
    for ip in [0, 1]:
        mask = d["open_panel"] == ip
        p = d["open_p"][mask]
        chi = d["open_chi"][mask]
        out[f"open_k_{ip}"] = d["open_k"][mask]
        out[f"open_E_{ip}"] = d["open_E"][mask]
        out[f"B_{ip}_0"] = p * (1 + chi) / 2
        out[f"B_{ip}_1"] = p * (1 - chi) / 2
        for side, key in [("L", "mc_LR_total"), ("R", "mc_RL_total")]:
            x, y = collect_curve(d["actual_energy_grid"], d[key][ip], d["open_incident_mask"])
            out[f"T_E_{ip}"] = x
            out[f"T_{side}_{ip}"] = y
        out[f"I_E_{ip}"], out[f"I_{ip}"] = integrated_asymmetry(d, ip)
        for side, key in enumerate(["mc_R_L_matrix", "mc_R_R_matrix"]):
            m = d[key][ip]
            e = d["actual_energy_grid"] / E_R
            mask = d["open_incident_mask"] & (e >= 0) & (e <= 2)
            a, j = np.where(mask)
            order = np.argsort(e[a, j])
            a = a[order]
            j = j[order]
            out[f"R_E_{ip}_{side}"] = e[a, j]
            rows = []
            for dn in range(-3, 4):
                b = a + dn
                valid = (b >= 0) & (b < m.shape[0])
                y = np.zeros(len(a))
                y[valid] = np.nan_to_num(m[b[valid], a[valid], j[valid]])
                rows.append(y)
            out[f"R_{ip}_{side}"] = np.array(rows)
            total_key = ["mc_R_L_total", "mc_R_R_total"][side]
            out[f"R_total_{ip}_{side}"] = d[total_key][ip][a, j]

    return out


def summary(cfg, rows, arrays):
    """Eq. (35) before display filtering, and two quadratures at E0."""
    from scipy.linalg import eigh_tridiagonal

    h = cfg["omega_over_ER"]
    e0 = cfg["check_E0"]
    harmonics = np.arange(-16, 17)
    ns = np.arange(cfg["n_bottom"], cfg["n_top"] + 1)
    result = []
    for ip, panel in enumerate(rows):
        lowest, other, imbalance = [], [], []
        for row in panel:
            eps = row["epsilon"] / E_R
            energy = eps + h * ns
            keep = (energy > 0) & (energy <= e0)
            difference = 0
            for key, sign, pair in [("K_plus", 1, 0), ("K_minus", -1, 2)]:
                weights = row["components"][pair : pair + 2].sum(axis=0)[:, keep].sum(axis=1)
                for q, w in zip(k_from_K(row[key]), weights):
                    diag = 4 * (q + harmonics) ** 2 + cfg["V0_over_ER"] - h * harmonics
                    gap = np.full(len(diag) - 1, cfg["V_over_ER"] / 2)
                    band = eigh_tridiagonal(
                        diag, gap, select="i", select_range=(0, 0), eigvals_only=True
                    )[0]
                    if abs((band - eps + h / 2) % h - h / 2) < 1e-8:
                        lowest.append(w)
                        difference += sign
                    else:
                        other.append(w)
            imbalance.append(difference)
        e = arrays[f"T_E_{ip}"]
        diff = arrays[f"T_L_{ip}"] - arrays[f"T_R_{ip}"]
        result.append(
            dict(
                interface=cfg["panels"][ip]["kind"],
                E0=e0,
                modes=len(lowest),
                imbalance=sorted(set(imbalance)),
                lowest_weight_range=[min(lowest), max(lowest)],
                other_max=max(other),
                trapezoid=np.interp(e0, arrays[f"I_E_{ip}"], arrays[f"I_{ip}"]),
                midpoint=diff[e <= e0].sum() / cfg["eps_mesh"],
            )
        )
    return result
