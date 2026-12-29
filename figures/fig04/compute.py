"""Three-segment phase average, with separate sweeps and channel histograms."""
import numpy as np

from floquet_scattering.storage import npz, parallel, record

from .spectrum import prepare


def three_seg_smoothed(E, V=0.7, W=0.4, V0=0.25, N=10, n_phase=2500, seed=0):
    """Return channel-resolved (TL, RL, TR, RR) in the long-lattice phase-averaged limit."""
    n = np.arange(-N, N + 1)
    d = len(n)
    A = (
        np.diag(4.0 * n * n + V0 - n * W - E)
        + np.diag(np.full(d - 1, V / 2.0), 1)
        + np.diag(np.full(d - 1, V / 2.0), -1)
    )
    Q = np.block([[np.zeros((d, d)), np.eye(d)], [-A / 4.0, -np.diag(2.0 * n)]])
    vals, vec = np.linalg.eig(Q)
    c = vec[:d]
    c /= np.linalg.norm(c, axis=0)
    flux = np.sum((vals.real[None, :] + n[:, None]) * np.abs(c) ** 2, axis=0)
    plus = (vals.imag > 1e-7) | ((np.abs(vals.imag) <= 1e-7) & (flux > 0))
    minus = ~plus
    if plus.sum() != d or minus.sum() != d:
        return None
    qp, up = vals[plus], c[:, plus]
    qm, um = vals[minus], c[:, minus]
    Dp = (qp[None, :] + n[:, None]) * up
    Dm = (qm[None, :] + n[:, None]) * um
    k = np.sqrt((E + n * W + 0j) / 4.0)

    YLp = np.vstack([np.eye(d), np.diag(k)])
    YLm = np.vstack([np.eye(d), np.diag(-k)])
    YCp = np.vstack([up, Dp])
    YCm = np.vstack([um, Dm])

    sol = np.linalg.solve(np.hstack([YCp, -YLm]), YLp)
    T1, R1 = sol[:d, :], sol[d:, :]
    sol = np.linalg.solve(np.hstack([YLm, -YCp]), YCm)
    T_LC, R3 = sol[:d, :], sol[d:, :]
    sol = np.linalg.solve(np.hstack([YLp, -YCm]), YCp)
    T2, R2 = sol[:d, :], sol[d:, :]
    sol = np.linalg.solve(np.hstack([YCm, -YLp]), YLm)
    T_CR, R_RR = sol[:d, :], sol[d:, :]

    idx_p = np.where(np.abs(qp.imag) < 1e-7)[0]
    idx_m = np.where(np.abs(qm.imag) < 1e-7)[0]
    T1p = T1[idx_p, N]
    T2p = T2[:, idx_p]
    R2pm = R2[np.ix_(idx_m, idx_p)]
    R3mp = R3[np.ix_(idx_p, idx_m)]
    T_LCm = T_LC[:, idx_m]
    T_CRm = T_CR[idx_m, N]
    np_m, nm_m = len(idx_p), len(idx_m)

    rng = np.random.default_rng(seed)
    # Process in chunks to keep memory compact
    chunk = 5000
    TL_sum = np.zeros(d)
    RL_sum = np.zeros(d)
    TR_sum = np.zeros(d)
    RR_sum = np.zeros(d)
    done = 0
    while done < n_phase:
        m = min(chunk, n_phase - done)
        ph_p = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, (m, np_m)))
        ph_m = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, (m, nm_m)))

        R2_eff = ph_m[:, :, None] * R2pm[None, :, :] * ph_p[:, None, :]
        M_L = np.eye(np_m)[None, :, :] - np.einsum("ij,bjk->bik", R3mp, R2_eff)
        x_p = np.linalg.solve(M_L, np.broadcast_to(T1p, (m, np_m)))
        px_p = ph_p * x_p
        t_L = px_p @ T2p.T
        r_L = R1[:, N][None, :] + (ph_m * (px_p @ R2pm.T)) @ T_LCm.T

        R3_eff = ph_p[:, :, None] * R3mp[None, :, :] * ph_m[:, None, :]
        M_R = np.eye(nm_m)[None, :, :] - np.einsum("ij,bjk->bik", R2pm, R3_eff)
        x_m = np.linalg.solve(M_R, np.broadcast_to(T_CRm, (m, nm_m)))
        px_m = ph_m * x_m
        t_R = px_m @ T_LCm.T
        r_R = R_RR[:, N][None, :] + (ph_p * (px_m @ R3mp.T)) @ T2p.T

        TL_sum += np.sum(np.abs(t_L) ** 2, axis=0)
        RL_sum += np.sum(np.abs(r_L) ** 2, axis=0)
        TR_sum += np.sum(np.abs(t_R) ** 2, axis=0)
        RR_sum += np.sum(np.abs(r_R) ** 2, axis=0)
        done += m

    fac = np.where(E + n * W > 0, k.real / k[N].real, 0.0)
    return (
        n,
        fac * (TL_sum / n_phase),
        fac * (RL_sum / n_phase),
        fac * (TR_sum / n_phase),
        fac * (RR_sum / n_phase),
    )


def one(task):
    cfg, e, i, mode = task
    result = three_seg_smoothed(
        float(e),
        V=cfg["V"],
        W=cfg["W"],
        V0=cfg["V0"],
        N=cfg[mode + "_cutoff"],
        n_phase=cfg[mode + "_samples"],
        seed=cfg[mode + "_seed"] + i,
    )
    if result is None:
        raise ValueError(f"Unclassified modes at E={e}")
    return result


def compute(out, cfg, workers):
    if cfg["V0"] != 0.25:
        raise ValueError("The lab spectrum assumes a static offset of 0.25 ER")
    spectrum = prepare(cfg["xi"], cfg["V"], cfg["W"], cfg["xlim"], cfg["ylim"])
    npz(out / "complete_spectrum.npz", **spectrum)
    grid = np.unique(np.concatenate([np.linspace(*segment) for segment in cfg["sweep"]]))
    tasks = [(cfg, e, i, "sweep") for i, e in enumerate(grid)]
    tasks.extend((cfg, e, i, "channel") for i, e in enumerate(cfg["energies"]))
    data = dict(E=grid)
    totals = []
    errors = []
    for i, (dn, tl, rl, tr, rr) in enumerate(parallel(one, tasks, workers)):
        errors.extend((abs(tl.sum() + rl.sum() - 1.0), abs(tr.sum() + rr.sum() - 1.0)))
        if i < len(grid):
            totals.append([tl.sum(), tr.sum()])
        else:
            j = i - len(grid)
            label, tag = [("tr", "05"), ("rf", "125"), ("rf2_R", "388"), ("rf2_L", "468")][j]
            data["dn_hist"] = dn
            data[f"E_{label}_sample"] = cfg["energies"][j]
            for key, value in zip(("TL", "RL", "TR", "RR"), (tl, rl, tr, rr)):
                data[key + "_" + tag] = value
    if max(errors) > 1e-8:
        raise ValueError("Flux conservation failed")
    data["T_tot"] = np.asarray(totals).T
    npz(out / "three_seg_data.npz", **data)
    record(out / "flux.json", dict(max_residual=max(errors), energies=len(grid)))
