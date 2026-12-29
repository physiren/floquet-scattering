import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 10.0,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.7,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.55,
            "ytick.minor.width": 0.55,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.018,
        }
    )


def load_csv(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    if data.ndim == 0:
        data = np.array([data], dtype=data.dtype)
    required = {"scan_index", "max_weight", "min_weight"}
    missing = required.difference(data.dtype.names or ())
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"{path.name} is missing columns: {missing_text}")
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def log_bin(
    x: np.ndarray,
    y: np.ndarray,
    *,
    nbins: int,
    min_count: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    x = np.asarray(x[mask], dtype=float)
    y = np.asarray(y[mask], dtype=float)
    if x.size < min_count:
        empty = np.array([], dtype=float)
        return empty, empty, empty, empty

    edges = np.logspace(np.log10(x.min()), np.log10(x.max()), nbins + 1)
    xb: list[float] = []
    ymed: list[float] = []
    ylo: list[float] = []
    yhi: list[float] = []
    for left, right in zip(edges[:-1], edges[1:]):
        inside = (x >= left) & (x < right)
        if np.count_nonzero(inside) < min_count:
            continue
        yy = y[inside]
        xb.append(float(np.sqrt(left * right)))
        ymed.append(float(np.median(yy)))
        ylo.append(float(np.percentile(yy, 16.0)))
        yhi.append(float(np.percentile(yy, 84.0)))
    return np.asarray(xb), np.asarray(ymed), np.asarray(ylo), np.asarray(yhi)


def fixed_slope_intercept(
    x: np.ndarray,
    y: np.ndarray,
    *,
    slope: float = -0.5,
    tail_fraction: float = 0.35,
) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if not np.any(mask):
        return None
    logx = np.log10(x[mask])
    logy = np.log10(y[mask])
    order = np.argsort(logx)
    logx = logx[order]
    logy = logy[order]
    n_tail = max(3, int(np.ceil(tail_fraction * logx.size)))
    return float(np.median(logy[-n_tail:] - slope * logx[-n_tail:]))


def plot_panel(
    ax: plt.Axes,
    csv_path: Path,
    panel: dict,
    *,
    nbins: int,
    draw_legend_labels: bool,
) -> None:
    columns = load_csv(csv_path)
    chunk_points = float(panel["chunk_points"])
    nmc = columns["scan_index"] * chunk_points
    dmax = np.abs(columns["max_weight"] - 1.0)
    dmin = np.abs(1.0 - columns["min_weight"])

    xb_max, ym_max, yl_max, yh_max = log_bin(nmc, dmax, nbins=nbins)
    xb_min, ym_min, yl_min, yh_min = log_bin(nmc, dmin, nbins=nbins)

    red = "#C00000"
    blue = "#052666"
    # Opaque vector points from every original CSV row; no percentile envelopes or bin lines.
    for values, color, label in [(dmax, red, r"$\Delta_{\max}$"), (dmin, blue, r"$\Delta_{\min}$")]:
        mask = np.isfinite(nmc) & np.isfinite(values) & (nmc > 0) & (values > 0)
        ax.scatter(
            nmc[mask],
            values[mask],
            s=1.5,
            marker="o",
            color=color,
            edgecolors="none",
            label=label if draw_legend_labels else None,
            zorder=2,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")

    ref_x_data = np.concatenate([xb_max, xb_min])
    ref_y_data = np.concatenate([ym_max, ym_min])
    intercept = fixed_slope_intercept(ref_x_data, ref_y_data)
    if intercept is not None:
        valid_x = ref_x_data[np.isfinite(ref_x_data) & (ref_x_data > 0.0)]
        xref = np.logspace(np.log10(valid_x.min()), np.log10(valid_x.max()), 120)
        yref = 10.0 ** (-0.5 * np.log10(xref) + intercept)
        ax.loglog(
            xref,
            yref,
            color="0.2",
            linestyle=":",
            linewidth=1.0,
            label=r"$N_{\rm MC}^{-1/2}$" if draw_legend_labels else None,
            zorder=4,
        )

    ax.set_title(rf"$V_0={panel['V0']:g}$", pad=1.0)
    ax.tick_params(which="both", pad=1.2)


def plot(src, out):
    set_style()
    cfg = json.loads((Path(__file__).parent / "parameters.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.58), sharey=True)
    for idx, (ax, panel) in enumerate(zip(axes, cfg["panels"])):
        plot_panel(
            ax,
            src / panel["csv"],
            dict(panel, chunk_points=cfg["chunk_points"]),
            nbins=28,
            draw_legend_labels=idx == 0,
        )
        if idx:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel(r"$\Delta$", labelpad=1.5)
    fig.text(0.565, 0.055, r"$N_{\rm MC}$", ha="center", va="center", fontsize=10.0)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(
            handles,
            labels,
            loc="upper right",
            frameon=False,
            borderaxespad=0.2,
            handlelength=1.5,
            handletextpad=0.35,
            labelspacing=0.2,
        )

    fig.subplots_adjust(left=0.115, right=0.995, bottom=0.215, top=0.82, wspace=0.23)

    fig.savefig(out)
    plt.close(fig)
