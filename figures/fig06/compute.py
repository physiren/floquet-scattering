"""Finite Gaussian lattice and hard-contact SAW devices."""
import numpy as np

from floquet_scattering.channels import E_R
from floquet_scattering.channels import (
    centered_quasienergy_midpoint_mesh as make_midpoint_quasienergy_mesh,
)
from floquet_scattering.storage import npz

from .gaussian import compute_gaussian_direct_transmission
from .saw import compute_transport_heatmap


def compute_gaussian_data(params: dict) -> dict:
    sigmas = np.asarray(params["sigmas"], dtype=float)
    omega = float(params["omega"])
    eps = make_midpoint_quasienergy_mesh(omega, int(params["mesh"]))
    x_max = float(max(12.0, 4.0 * np.max(sigmas)))

    energy_grids = []
    masks = []
    lr_totals = []
    rl_totals = []
    for sigma in sigmas:
        print(f"Computing Gaussian transmission: sigma_l={sigma:g}")
        data = compute_gaussian_direct_transmission(
            epsilon_array=eps,
            sigma=float(sigma),
            V=float(params["V"]),
            V0=float(params["V0"]),
            omega=omega,
            n_bottom=int(params["n_bottom"]),
            n_top=int(params["n_top"]),
            x_max=x_max,
            x_mesh=int(params["x_mesh"]),
            movedirect="right",
            max_workers=int(params["max_workers"]),
        )
        energy_grids.append(data["actual_energy_grid"])
        masks.append(data["open_incident_mask"])
        lr_totals.append(data["LR_total"])
        rl_totals.append(data["RL_total"])

    return {
        "sigmas": sigmas,
        "actual_energy_grids": np.asarray(energy_grids),
        "open_incident_masks": np.asarray(masks),
        "LR_totals": np.asarray(lr_totals),
        "RL_totals": np.asarray(rl_totals),
        "params": params,
    }


def compute_saw_data(params: dict) -> dict:
    lengths = np.asarray(params["lengths"], dtype=float)
    mu_values = np.asarray(params["mu_values_meV"], dtype=float)
    V_values = np.asarray(params["V_values_meV"], dtype=float)
    current_maps = []
    logdev_maps = []
    hf_meV = None
    e_unit_meV = None
    omega = None

    for length in lengths:
        print(f"Computing SAW current heatmap: l={length:g}")
        data = compute_transport_heatmap(
            mu_values_meV=mu_values,
            V_values_meV=V_values,
            m_eff_factor=float(params["m_eff_factor"]),
            d_nm=float(params["d_nm"]),
            freq_GHz=float(params["freq_GHz"]),
            V0_meV=float(params["V0_meV"]),
            L_periods=float(length),
            temperature_K=float(params["temperature_K"]),
            n_bottom=int(params["n_bottom"]),
            n_top=int(params["n_top"]),
            eps_mesh=int(params["eps_mesh"]),
            movedirect=str(params["movedirect"]),
            exact_use_full=bool(params["exact_use_full"]),
            current_unit="2ef",
            max_workers=int(params["max_workers"]),
        )
        current_maps.append(data["current_ratio_map"])
        logdev_maps.append(data["logdev_map"])
        hf_meV = data["hf_meV"]
        e_unit_meV = data["E_unit_meV"]
        omega = data["omega"]

    return {
        "lengths": lengths,
        "mu_values_meV": mu_values,
        "V_values_meV": V_values,
        "current_ratio_maps": np.asarray(current_maps),
        "logdev_maps": np.asarray(logdev_maps),
        "hf_meV": float(hf_meV),
        "E_unit_meV": float(e_unit_meV),
        "omega": float(omega),
        "params": params,
    }


def compute(out, cfg, workers):
    gauss = dict(cfg["gaussian"], max_workers=workers)
    for key in ("V", "V0", "omega"):
        gauss[key] = gauss.pop(key + "_over_ER") * E_R
    saw = dict(cfg["saw"], max_workers=workers)
    for key in ("mu_values_meV", "V_values_meV"):
        saw[key] = np.linspace(*saw[key])
    for name, fn, params in [
        ("gaussian", compute_gaussian_data, gauss),
        ("saw", compute_saw_data, saw),
    ]:
        path = out / (name + ".npz")
        if path.exists():
            continue
        data = fn(params)
        data.pop("params")
        npz(path, **data)
