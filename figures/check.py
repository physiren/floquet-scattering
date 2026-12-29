"""Regression checks. Distinguish matched seeds from different sample counts."""
import json
from collections import Counter

import numpy as np

from floquet_scattering.storage import load, record


def compare(x, y, tol, name):
    """Absolute tolerance, identical shapes and closed-channel masks."""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape:
        raise ValueError(f"{name}: shape {x.shape} != {y.shape}")
    if x.dtype.kind in "biuUS":
        np.testing.assert_array_equal(x, y, err_msg=name)
        return 0.0
    if np.isinf(x).any() or np.isinf(y).any():
        raise ValueError(f"Infinity in {name}")
    np.testing.assert_allclose(x, y, atol=tol, rtol=0.0, equal_nan=True, err_msg=name)
    return float(np.max(np.abs(x - y), where=np.isfinite(x), initial=0.0))


def pair(src, ref, filename):
    return load(src / filename), load(ref / filename)


def maxima(x, y, keys, tol):
    return max(compare(x[k], y[k], tol, k) for k in keys)


def legacy(src, ref, cfg):
    if cfg.get("refine") or cfg["samples"] != 100000:
        return {"comparison": "different phase counts, no matched legacy test"}
    errors = {}
    with np.load(ref.parent / "validation/legacy_100k.npz") as data:
        groups = sorted(set(k[:6] for k in data.files))
        for group in groups:
            new = load(src / "blocks" / (group + ".npz"))
            keys = [k[7:] for k in data.files if k.startswith(group + "_")]
            errors[group] = max(
                compare(new[k], data[group + "_" + k], 1e-9, group + " " + k) for k in keys
            )
    return {
        "matched_blocks": len(groups),
        "max_difference": max(errors.values()),
        "exact_blocks": sum(e == 0 for e in errors.values()),
    }


def multimode(src, ref, cfg):
    result = {}
    for kind in ("hard", "ramp"):
        x, y = pair(src, ref, kind + ".npz")
        result[kind] = maxima(
            x,
            y,
            ["T_out", "incident_indices", "n_values", "E_in_over_ER", "N_MC", "pair_mismatch"],
            1e-10,
        )
        t = x["T_out"]
        mask = np.arange(t.shape[2])[None, :] - x["incident_indices"][:, None]
        total = np.nansum(t, axis=2)
        if total.max() > 1 + 1e-9 or np.nanmin(t) < 0:
            raise ValueError("Invalid channel probabilities")
        if kind == "ramp":
            result["mean_inelastic"] = np.nansum(t * (mask != 0), axis=2).mean(axis=1).tolist()
        else:
            result["max_omitted_by_five_channels"] = float(
                np.nansum(t * (abs(mask) > 2), axis=2).max()
            )
    for filename in ("branches.npz", "reflection_data.npz"):
        x, y = pair(src, ref, filename)
        result[filename] = maxima(x, y, y.keys(), 2e-10)
    result["turning_energy"] = float(x["energy_ER"])
    return result


def cloud_delta(x, y, k, e, w, sign=None):
    """Compare matched modes and report points crossing the storage threshold separately."""

    def group(data):
        direction = data[sign] if sign else np.ones_like(data[k])
        rows = {
            (round(q, 7), round(energy, 8), int(s)): weight
            for q, energy, weight, s in zip(data[k], data[e], data[w], direction)
        }
        if len(rows) != len(data[k]) or not np.isfinite(data[w]).all():
            raise ValueError(f"Invalid or ambiguous mode labels in {w}")
        return rows

    a, b = group(x), group(y)
    common = a.keys() & b.keys()
    if not common:
        raise ValueError(f"No matched modes for {w}")
    delta = [abs(a[p] - b[p]) for p in common]
    unmatched = [a[p] if p in a else b[p] for p in a.keys() ^ b.keys()]
    return dict(
        matched=len(common),
        max_difference=max(delta),
        rms=float(np.sqrt(np.mean(np.square(delta)))),
        unmatched=len(unmatched),
        max_unmatched_weight=max(unmatched, default=0.0),
    )


def check_extended(row, length, j, expected_count, cfg, ref):
    """Compare an entire extended block to the final cloud and verify its diagnostics."""
    from figures.fig03.finite import measure
    from figures.fig03.compute import finite
    from floquet_scattering.channels import E_R

    if int(row["samples"]) != expected_count:
        raise ValueError(f"Wrong sample count at length {length}, midpoint {j}")
    static = {"n_values": np.arange(cfg["n_bottom"], cfg["n_top"] + 1)}
    _, modal, split = measure(row["c"], row["half_difference"], static, float(row["eps"]) * E_R)
    compare([modal, split], [row["modal"], row["split"]], 1e-11, "recorded split and sum rule")
    if not (modal <= 0.03 and split <= 0.015):
        raise ValueError(f"Unconverged block at length {length}, midpoint {j}")
    prefix = f"finite{length}__"
    w = cfg["omega_over_ER"]
    actual = np.vstack(list(finite(row, cfg, length)))
    sel = abs((ref[prefix + "E"] + 0.5 * w) % w - (j + 0.5) * w / cfg["eps_mesh"]) < 1e-10
    expected = np.column_stack([ref[prefix + key][sel] for key in ("k", "E", "w", "sign")])
    order = lambda a: np.lexsort((a[:, 1].round(10), a[:, 0].round(9), a[:, 3]))
    a, b = actual[order(actual)], expected[order(expected)]
    compare(a[:, [0, 1, 3]], b[:, [0, 1, 3]], 1e-9, "extended mode labels")
    diff = compare(a[:, 2], b[:, 2], 1e-8, "extended weights")
    return dict(samples=expected_count, modal=modal, split=split, max_weight_difference=diff)


def open_bands(src, ref, cfg):
    a, b = pair(src, ref, "figure3_plot_data.npz")
    result = {"legacy": legacy(src, ref, cfg)}
    for prefix in ("pbc_a", "pbc_b", "semi0", "semi1"):
        result[prefix] = maxima(a, b, [prefix + "__" + v for v in ("k", "E", "w", "sign")], 1e-9)
    targets = {}
    if cfg.get("paper_protocol"):
        from figures.fig03.finite import extension_counts

        targets = extension_counts(cfg)
        result["extended"] = {}
    for panel in cfg["panels"]:
        i = panel["seed_index"]
        name = "finite" + str(panel["ramp_length"])
        stats = cloud_delta(a, b, *(name + "__" + key for key in ("k", "E", "w", "sign")))
        counts = Counter()
        errors = []
        for j in range(cfg["eps_mesh"]):
            d = load(src / "blocks" / f"p{i}_{j:03d}.npz")
            counts[int(d["samples"])] += 1
            key = panel["ramp_length"], j
            if key in targets:
                result["extended"][f"{name}_{j}"] = check_extended(d, *key, targets[key], cfg, b)
            elif targets and i != 2 and d["samples"] != cfg["paper_samples"]:
                raise ValueError(f"Unexpected paper samples at {name}, midpoint {j}")
            energy = d["eps"] + cfg["omega_over_ER"] * np.arange(cfg["n_bottom"], cfg["n_top"] + 1)
            c = d["c"]
            sums = np.hstack(
                [pair[:, energy > 0].sum(axis=1) for pair in (c[0] + c[1], c[2] + c[3])]
            )
            errors.append(float(abs(sums - 1).max()))
        result[name] = dict(
            **stats,
            sample_counts=dict(counts),
            max_modal_residual=max(errors),
            worst_index=int(np.argmax(errors)),
        )
    annotation, original = [
        json.loads((path / "intersections.json").read_text()) for path in (src, ref)
    ]

    def labels(report):
        return [
            (v["E"], pt["k"], pt["sign"])
            for name in ("semi", "finite")
            for v in report[name]
            for pt in v["points"]
        ]

    result["guide_order_matches"] = bool(
        np.allclose(labels(annotation), labels(original), rtol=0, atol=1e-9)
    )
    if targets:
        if not result["guide_order_matches"] or len(result["extended"]) != len(targets):
            raise ValueError("Unexpected guide labels or incomplete extensions")
        for key in ("finite0", "finite2", "finite4"):
            if result[key]["max_difference"] > 1e-8 or result[key]["unmatched"]:
                raise ValueError(f"Paper cloud mismatch in {key}")
    return result


def traveling(src, ref, cfg):
    a, b = pair(src, ref, "complete_spectrum.npz")
    result = {
        "spectral_max": maxima(
            a, b, ["q", "ev", "endpoints", "boundary_names", "boundary_values"], 1e-10
        ),
        "weights": compare(a["wt"], b["wt"], 1e-8, "harmonic weights"),
    }
    # Underflow of very weak components can vary with the LAPACK version.
    x, y = [m["points"][m["points"][:, 2] > 1e-30] for m in (a, b)]
    result["resolved_points"] = len(x)
    result["energy_weight_max"] = compare(x[:, 1:], y[:, 1:], 1e-9, "spectrum")
    shift = x[:, 0] - y[:, 0]
    result["equivalent_zone_endpoints"] = int(np.count_nonzero(np.rint(shift)))
    compare(shift, np.rint(shift), 1e-10, "folded k")
    x, y = pair(src, ref, "three_seg_data.npz")
    result["transmission_max"] = compare(x["T_tot"], y["T_tot"], 1e-5, "sweep")
    result["channel_max"] = maxima(x, y, y.keys() - {"T_tot"}, 1e-6)
    result.update(json.loads((src / "flux.json").read_text()))
    result["dominant_sidebands"] = {}
    for key, expected in (
        ("TL_05", 0),
        ("TR_05", 0),
        ("RL_125", -1),
        ("RR_125", 1),
        ("RR_388", 2),
        ("RL_468", -2),
    ):
        peak = int(x["dn_hist"][np.argmax(x[key])])
        if peak != expected:
            raise ValueError(f"{key} sideband changed")
        result["dominant_sidebands"][key] = peak
    return result


def response(src, ref, cfg):
    a, b = pair(src, ref, "responses.npz")
    result = {"legacy": legacy(src, ref, cfg)}
    reflection = load(ref.parent / "validation/reflection.npz")
    result["reflection_max"] = maxima(a, b, [k for k in b if k.startswith("R_")], 1e-9)
    blocks = []
    for i in range(len(cfg["panels"])):
        counts = Counter()
        for j in range(cfg["eps_mesh"]):
            data = load(src / "blocks" / f"p{i}_{j:03d}.npz")
            counts[int(data.get("samples", cfg["samples"]))] += 1
            for key, v in reflection.items():
                blocks.append(compare(data[key], v[i, ..., j], 1e-9, key))
        stats = dict(sample_counts=dict(counts))
        for name in ("I_E", "T_E"):
            compare(a[f"{name}_{i}"], b[f"{name}_{i}"], 1e-10, name)
        for name in ("I", "T_L", "T_R"):
            diff = a[f"{name}_{i}"] - b[f"{name}_{i}"]
            stats[name + "_max"] = float(np.abs(diff).max())
        for side in (0, 1):
            stats[f"weight_{side}"] = cloud_delta(
                a, b, f"open_k_{i}", f"open_E_{i}", f"B_{i}_{side}"
            )
        result[cfg["panels"][i]["kind"]] = stats
    result["full_reflection_max"] = max(blocks)
    result["plateau"] = json.loads((src / "plateau.json").read_text())
    for row in result["plateau"]:
        if row["imbalance"] != [1]:
            raise ValueError("Unexpected lowest-band crossing count")
    return result


def experiments(src, ref, cfg):
    a, b = pair(src, ref, "gaussian.npz")
    result = {"gaussian": maxima(a, b, [k for k in b if not k.startswith("param_")], 1e-9)}
    a, b = pair(src, ref, "saw.npz")
    result["saw"] = maxima(a, b, [k for k in b if not k.startswith("param_")], 1e-9)
    result["ratios"] = a["current_ratio_maps"][
        :, np.flatnonzero(a["V_values_meV"] == 1)[0], np.flatnonzero(a["mu_values_meV"] == 1)[0]
    ].tolist()
    result["recoil_meV"] = float(np.pi**2 * a["E_unit_meV"])
    result["hf_over_ER"] = float(a["omega"] / np.pi**2)
    result["current_nA"] = 2 * 1.602176634e-19 * cfg["saw"]["freq_GHz"] * 1e18
    return result


def csv(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def convergence(src, ref, cfg):
    result = {}
    for panel in cfg["panels"]:
        filename = panel["csv"]
        a, b = csv(src / filename), csv(ref / filename)
        target = cfg["batches"] or panel["paper_batches"]
        if len(a) != target:
            raise ValueError("Incomplete batch history")
        n = min(len(a), len(b))
        state = load((src / filename).with_suffix(".npz"))
        compare(a, state["history"], 0, "checkpoint")
        compare(a[:, 0], np.arange(1, target + 1), 0, "batch index")
        w = state["sums"][2] / target
        compare(a[-1, 1:], [w.max(), w.min()], 1e-12, "cumulative weights")
        result[filename] = dict(
            checked_batches=n,
            max_difference=compare(a[:n], b[:n], 1e-8, filename),
            samples=target * cfg["chunk_points"],
        )
    return result


def resonance(src, ref, cfg):
    result = {}
    for name, tol in (
        ("fig9c.csv", 1e-6),
        ("spectral_edges.csv", 1e-10),
        ("midpoint_edges.csv", 1e-10),
    ):
        result[name] = compare(csv(src / name), csv(ref / name), tol, name)
    a = csv(src / "spectral_edges.csv")
    result["edges"] = a[(a[:, 0] == 8) & (a[:, 1] == 10)][0, 2:].tolist()
    result["midpoint_extrapolation_error"] = float(
        np.max(abs(csv(src / "midpoint_edges.csv")[-1, 3:] - result["edges"]))
    )
    return result


def report(n, src, ref):
    methods = {
        2: multimode,
        3: open_bands,
        4: traveling,
        5: response,
        6: experiments,
        8: convergence,
        9: resonance,
    }
    cfg = json.loads((src / "run.json").read_text())["parameters"]
    stats = methods[n](src, ref, cfg)
    record(src / "check.json", stats)
    print(f"Fig. {n} comparisons in {src/'check.json'}")
    print(json.dumps(stats, indent=2))
