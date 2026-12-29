"""Static periodic lattice with spatially uniform time modulation."""
import numpy as np

from floquet_scattering.channels import (
    E_R,
    actual_energy_grid_from_quasienergy,
    fold_energy_to_quasienergy,
)
from floquet_scattering.phase_average import transmission_matrix_mc_from_static_time_reversal
from floquet_scattering.static_time import assemble_static_time_ramp
from floquet_scattering.storage import npz, parallel


def transmission(task):
    cfg, kind, i, j, energy = task
    panel = cfg[kind]
    omega = cfg["omega_over_ER"] * E_R
    epsilon, n = fold_energy_to_quasienergy(float(energy), omega)
    v = panel["modulation_over_ER"]
    ramp = kind == "ramp"
    lo, hi = cfg["n_bottom"], cfg["n_top"]
    alpha = n - lo
    static, pairs, mismatch, csp = assemble_static_time_ramp(
        epsilon,
        cfg["V_over_ER"] * E_R,
        (v if ramp else v[i]) * E_R,
        omega,
        lo,
        hi,
        panel["ramp_lengths"][i] if ramp else 0.0,
        panel.get("ramp_x_mesh", 0.0),
        cfg["cell_x_steps"],
    )
    seed = panel["seed"] + 100000 * i + j
    matrix = transmission_matrix_mc_from_static_time_reversal(
        static, pairs, direction="LR", N_MC=panel["N_MC"], seed=seed
    )
    mask = epsilon + np.arange(lo, hi + 1) * omega > 1e-12
    return i, j, alpha, np.where(mask, matrix[:, alpha], np.nan), mismatch, csp


def compute(out, cfg, workers):
    for kind in ("hard", "ramp"):
        target = out / (kind + ".npz")
        if target.exists():
            continue
        panel = cfg[kind]
        v = panel["modulation_over_ER"]
        params = panel.get("ramp_lengths", v)
        energy = actual_energy_grid_from_quasienergy(
            *(E_R * x for x in cfg["energy_over_ER"]), cfg["omega_over_ER"] * E_R, panel["eps_mesh"]
        )
        ns = np.arange(cfg["n_bottom"], cfg["n_top"] + 1)
        shape = (len(params), len(energy))
        T = np.empty(shape + (len(ns),))
        mismatch, csp = np.empty(shape), np.empty(shape)
        incident = np.empty(len(energy), int)
        tasks = ((cfg, kind, i, j, E) for i in range(len(params)) for j, E in enumerate(energy))
        for count, (i, j, alpha, row, err, residual) in enumerate(
            parallel(transmission, tasks, workers), 1
        ):
            incident[j] = alpha
            T[i, j] = row
            mismatch[i, j] = err
            csp[i, j] = residual
            if count % 40 == 0:
                print(kind, count, T.shape[0] * T.shape[1], flush=True)
        extra = (
            dict(
                ramp_lengths=params,
                ramp_x_mesh=[panel["ramp_x_mesh"]],
                cell_x_steps=[cfg["cell_x_steps"]],
                csp_error=csp,
            )
            if kind == "ramp"
            else dict(x_steps=[cfg["cell_x_steps"]])
        )
        npz(
            target,
            E_in_over_ER=energy / E_R,
            n_values=ns,
            incident_indices=incident,
            T_out=T,
            V0_over_ER=np.atleast_1d(v),
            pair_mismatch=mismatch,
            V_over_ER=[cfg["V_over_ER"]],
            omega_over_ER=[cfg["omega_over_ER"]],
            eps_mesh=[panel["eps_mesh"]],
            N_MC=[panel["N_MC"]],
            n_bottom=[ns[0]],
            n_top=[ns[-1]],
            E_min_over_ER=[cfg["energy_over_ER"][0]],
            E_max_over_ER=[cfg["energy_over_ER"][1]],
            **extra,
        )
    from .bands import solve

    solve(out, cfg["transmitted_energy"])
