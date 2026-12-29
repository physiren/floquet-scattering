from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from pypdf import PdfReader, PdfWriter, Transformation

from figures.style import ticks
from floquet_scattering.channels import E_R
from floquet_scattering.storage import load

LABEL_SIZE, TICK_SIZE, LEGEND_SIZE, PANEL_SIZE = 10.0, 8.5, 8.0, 10.0


def collect_joined_curve(energy_grid, y_grid, mask_grid, sort=True):
    valid = np.isfinite(y_grid) & mask_grid
    x = np.asarray(energy_grid[valid], dtype=float)
    y = np.asarray(y_grid[valid], dtype=float)
    if x.size == 0:
        return x, y
    if sort:
        order = np.argsort(x)
        x = x[order]
        y = y[order]
    return x, y


def merge_duplicate_x(x, y):
    if x.size <= 1:
        return x, y
    xs = [x[0]]
    ys = [y[0]]
    cnt = [1]
    for i in range(1, len(x)):
        if abs(x[i] - xs[-1]) < 1e-12:
            ys[-1] += y[i]
            cnt[-1] += 1
        else:
            xs.append(x[i])
            ys.append(y[i])
            cnt.append(1)
    return np.asarray(xs), np.asarray(ys) / np.asarray(cnt)


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": LABEL_SIZE,
            "axes.labelsize": LABEL_SIZE,
            "axes.titlesize": LABEL_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.75,
            "lines.linewidth": 1.25,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": None,
        }
    )


def joined_curve_from_arrays(
    energy_grid: np.ndarray, values: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x, y = collect_joined_curve(energy_grid, values, mask, sort=True)
    return merge_duplicate_x(x, y)


def add_external_panel_label(
    fig: plt.Figure, ax: plt.Axes, label: str, dx: float = -0.036, dy: float = 0.026
) -> None:
    pos = ax.get_position()
    fig.text(
        max(0.004, pos.x0 + dx),
        min(0.988, pos.y1 + dy),
        label,
        ha="left",
        va="bottom",
        fontsize=PANEL_SIZE,
        fontweight="bold",
    )


def plot_gaussian_panel(ax: plt.Axes, data: dict) -> None:
    sigmas = np.asarray(data["sigmas"], dtype=float)
    direction_colors = {"L": "#052666", "R": "#C00000"}
    sigma_styles = ["-", (0, (4.2, 1.7)), (0, (1.0, 1.55))]

    for i, sigma in enumerate(sigmas):
        x_lr, y_lr = joined_curve_from_arrays(
            data["actual_energy_grids"][i],
            data["LR_totals"][i],
            data["open_incident_masks"][i],
        )
        x_rl, y_rl = joined_curve_from_arrays(
            data["actual_energy_grids"][i],
            data["RL_totals"][i],
            data["open_incident_masks"][i],
        )
        style = sigma_styles[i % len(sigma_styles)]
        ax.plot(x_lr / E_R, y_lr, color=direction_colors["L"], ls=style, dash_capstyle="butt")
        ax.plot(x_rl / E_R, y_rl, color=direction_colors["R"], ls=style, dash_capstyle="butt")

    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel(r"$E/E_R$")
    ax.set_ylabel(r"$\mathcal{T}_{\rm tot}$")
    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.grid(False)
    ax.text(
        0.02,
        1.075,
        r"$V=0.8E_R,\ V_0=0.2E_R,\ \hbar\omega=0.2E_R$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.4,
        clip_on=False,
    )
    handles = [
        Line2D([0], [0], color=direction_colors["L"], ls="-", lw=1.25, label="L"),
        Line2D([0], [0], color=direction_colors["R"], ls="-", lw=1.25, label="R"),
    ]
    for i, sigma in enumerate(sigmas):
        style = sigma_styles[i % len(sigma_styles)]
        handles.append(
            Line2D(
                [0],
                [0],
                color="0.15",
                ls=style,
                lw=1.25,
                dash_capstyle="butt",
                label=rf"$\sigma_l={sigma:g}$",
            )
        )
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.04, 0.52),
        ncol=1,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="0.75",
        framealpha=0.9,
        borderpad=0.16,
        handlelength=1.15,
        labelspacing=0.10,
        prop={"size": 7.1},
    )


def plot_saw_heatmaps(fig: plt.Figure, spec, data: dict) -> list[plt.Axes]:
    mu = np.asarray(data["mu_values_meV"], dtype=float)
    V_values = np.asarray(data["V_values_meV"], dtype=float)
    lengths = np.asarray(data["lengths"], dtype=float)
    maps = np.asarray(data["logdev_maps"], dtype=float)
    inner = spec.subgridspec(
        1,
        5,
        width_ratios=[0.80, 0.80, 0.80, 0.80, 0.13],
        wspace=0.10,
    )
    axes = []
    im = None
    for i, length in enumerate(lengths):
        ax = fig.add_subplot(inner[0, i])
        axes.append(ax)
        im = ax.imshow(
            maps[i],
            origin="lower",
            aspect="auto",
            extent=[mu[0], mu[-1], V_values[0], V_values[-1]],
            cmap="magma",
            vmin=-2.4,
            vmax=0.0,
            interpolation="bilinear",
        )
        ax.set_title(rf"$l={length:g}$", pad=1.0, fontsize=8.5)
        ax.set_xticks([0.0, 1.0, 2.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel(r"$\mu$ (meV)", labelpad=1.0)
        if i == 0:
            ax.set_ylabel(r"$V$ (meV)", labelpad=1.0)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=7.3, pad=1.0)
    axes[2].text(
        0.03,
        0.06,
        r"$d=160\,{\rm nm}$" + "\n" + r"$f=25\,{\rm GHz},\,T=0.3\,{\rm K}$",
        transform=axes[2].transAxes,
        ha="left",
        va="bottom",
        fontsize=6.2,
        linespacing=0.85,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2),
    )
    cax = fig.add_subplot(inner[0, 4])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"$\log_{10}[1-I_{\rm coh}/(2ef)]$", fontsize=7.2, labelpad=2.2)
    cbar.set_ticks([-2.0, -1.0, 0.0])
    cbar.ax.tick_params(labelsize=7.3, pad=1.0)
    return axes


def make_bottom_figure(gaussian_data: dict, saw_data: dict) -> plt.Figure:
    setup_style()
    fig = plt.figure(figsize=(7.05, 1.30))
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[0.88, 2.22],
        left=0.075,
        right=0.962,
        bottom=0.26,
        top=0.84,
        wspace=0.40,
    )
    ax_c = fig.add_subplot(gs[0, 0])
    plot_gaussian_panel(ax_c, gaussian_data)
    d_axes = plot_saw_heatmaps(fig, gs[0, 1], saw_data)
    add_external_panel_label(fig, ax_c, "(c)", dx=-0.040, dy=0.030)
    add_external_panel_label(fig, d_axes[0], "(d)", dx=-0.040, dy=0.030)
    return fig


def plot(src, out):
    fig = make_bottom_figure(load(src / "gaussian.npz"), load(src / "saw.npz"))
    ticks(fig.axes[0])
    panel = BytesIO()
    fig.savefig(panel, format="pdf")
    plt.close(fig)
    device = PdfReader(Path(__file__).parent / "assets/device.pdf").pages[0]
    writer = PdfWriter()
    page = writer.add_blank_page(width=507.6, height=221.52)
    page.merge_transformed_page(device, Transformation().scale(0.97244).translate(0, 97.476))
    page.merge_transformed_page(PdfReader(panel).pages[0], Transformation().translate(0, 2.88))
    writer.write(out)
