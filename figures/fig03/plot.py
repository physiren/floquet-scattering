import json

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from figures.style import ticks

RED = "#c32f38"
BLUE = "#2569b0"
THRESHOLD = 1e-6
PALETTE = ["#ffffff", "#ddf2f7", "#a6d9e8", "#64aeca", "#3977ad", "#4c3d83", "#25143c"]
CMAP = LinearSegmentedColormap.from_list("white_cyan_blue_purple", PALETTE, 1024)
CMAP.set_under("white")
NORM = LogNorm(THRESHOLD, 1, clip=False)


def gray(weight, log=False):
    w = np.clip(np.asarray(weight), 0, 1)
    if log:
        rgba = CMAP(NORM(np.maximum(w, 1e-300)))
        rgba[w <= THRESHOLD] = [1, 1, 1, 1]
        rgba[:, 3] = 1
        return rgba
    strength = w
    return np.c_[np.repeat((1 - strength)[:, None], 3, axis=1), np.ones(len(strength))]


def scatter(ax, d, size, log=False):
    use = (d["w"] > 0) & (d["sign"] != 0)
    ix = np.flatnonzero(use)[np.argsort(d["w"][use])]
    ax.scatter(d["k"][ix], d["E"][ix], s=size, c=gray(d["w"][ix], log), edgecolors="none", zorder=2)


def axis(ax, limits, xlabel=False, ylabel=False):
    ax.set(xlim=(-0.5, 0.5), ylim=limits, xticks=[-0.5, 0, 0.5])
    ax.set_xticklabels([r"$-1/2$", "0", r"$1/2$"])
    if not xlabel:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel(r"$k/(2\pi)$", labelpad=1)
    if ylabel:
        ax.set_ylabel(r"$E/E_R$", labelpad=1)

    ticks(ax)
    ax.xaxis.set_zorder(3)
    ax.yaxis.set_zorder(3)
    for spine in ax.spines.values():
        spine.set_zorder(6)


def scale(ax, label, log=False):
    # Explicit opaque vector patches: never use imshow or rasterized QuadMesh.
    edges = np.linspace(0, 1, 257)
    weights = 10 ** (-6 + 6 * (edges[:-1] + edges[1:]) / 2) if log else (edges[:-1] + edges[1:]) / 2
    for y0, y1, c in zip(edges[:-1], edges[1:], gray(weights, log)):
        ax.add_patch(plt.Rectangle((0, y0), 1, y1 - y0, facecolor=c, edgecolor=c, linewidth=0.25))
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[0, 0.25, 0.5, 0.75, 1])
    if log:
        ax.set_yticks(np.linspace(0, 1, 7))
        ax.set_yticklabels([rf"$10^{{{p}}}$" for p in range(-6, 1)])
        # A white extension explicitly identifies all under-range weights.
        ax.spines["bottom"].set_visible(False)
        ax.add_patch(
            Polygon(
                [[0, 0], [0.5, -0.055], [1, 0]],
                closed=False,
                facecolor="white",
                edgecolor="black",
                linewidth=0.45,
                clip_on=False,
            )
        )
        ax.text(
            0.5,
            -0.12,
            r"$\leq10^{-6}$",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=6.5,
            clip_on=False,
        )
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_ylabel(label, rotation=270, labelpad=7 if log else 12, fontsize=7)
    ax.tick_params(length=2, pad=1, labelsize=6.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.45)


def intersections(ax, helper, finite=False):
    e = helper["E"]
    ax.axhline(e, color=".34", ls=(0, (3, 2)), lw=0.56, zorder=4)
    for sign in [1, -1]:
        pts = [p for p in helper["points"] if p["sign"] == sign]
        for rank, p in enumerate(pts, 1):
            color = RED if sign > 0 else BLUE
            ax.scatter(
                [p["k"]], [e], s=20, facecolors="none", edgecolors=color, linewidths=0.7, zorder=5
            )
            # Keep ranks beside their exact circles; no leader or direction line.
            dx = 0
            dy = 5 if sign > 0 else -5
            ax.annotate(
                str(rank),
                xy=(p["k"], e),
                xytext=(dx, dy),
                textcoords="offset points",
                color=color,
                fontsize=5.5,
                ha="center",
                va="center",
                path_effects=[pe.Stroke(linewidth=1.5, foreground="white"), pe.Normal()],
                zorder=9,
            )


def plot(src, out):
    with np.load(src / "figure3_plot_data.npz") as f:
        data = {k: f[k] for k in f.files}
    helper = json.loads((src / "intersections.json").read_text())
    unpack = lambda name: {k: data[name + "__" + k] for k in ["k", "E", "w", "sign"]}
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(7.25, 3.75))
    outer = fig.add_gridspec(1, 2, left=0.064, right=0.95, bottom=0.20, top=0.88, wspace=0.28)
    ga = outer[0, 0].subgridspec(2, 3, width_ratios=[1, 1, 0.13], wspace=0.34, hspace=0.43)
    gb = outer[0, 1].subgridspec(2, 3, width_ratios=[1, 1, 0.13], wspace=0.13, hspace=0.43)
    aa = np.array([[fig.add_subplot(ga[i, j]) for j in range(2)] for i in range(2)])
    bb = np.array([[fig.add_subplot(gb[i, j]) for j in range(2)] for i in range(2)])
    for c, (lo, hi) in enumerate(data["semi_windows"]):
        scatter(aa[0, c], unpack("pbc_a"), 2.2, log=True)
        scatter(aa[1, c], unpack("semi" + str(c)), 3.6, log=True)
        for row in range(2):
            axis(aa[row, c], (lo, hi), xlabel=row == 1, ylabel=c == 0)
            aa[row, c].set_yticks([-0.2, 0, 0.2] if c == 0 else [0.8, 1, 1.2])
            aa[row, c].text(
                0.03,
                0.93,
                rf"${lo:g}<E/E_R<{hi:g}$",
                transform=aa[row, c].transAxes,
                ha="left",
                va="top",
                fontsize=6.1,
                path_effects=[pe.Stroke(linewidth=1.5, foreground="white"), pe.Normal()],
                zorder=10,
            )
        h = helper["semi"][c]
        intersections(aa[1, c], h)
        if lo < 0:
            aa[1, c].axhspan(lo, 0, color="#e2e2e2", lw=0, zorder=1)
        aa[1, c].text(
            0.05,
            0.10,
            rf'$E_*\simeq{h["E"]:.3f}E_R$' + "\n" + rf'$n_*={h["n"]}$',
            transform=aa[1, c].transAxes,
            ha="left",
            va="bottom",
            fontsize=6.3,
            path_effects=[pe.Stroke(linewidth=1.5, foreground="white"), pe.Normal()],
            zorder=10,
        )
    aa[0, 0].set_title(r"$\mathcal{A}_{\mathrm{spec}}(k,E)$", x=1.16, pad=3)
    aa[1, 0].set_title(
        "Hard interfaces: " + r"$\mathcal{A}_{\mathrm{semi}}^{L}(k,E)$", x=1.16, pad=3
    )
    scale(fig.add_subplot(ga[0, 2]), "Fourier-component weight", log=True)
    scale(fig.add_subplot(ga[1, 2]), r"$\mathcal{T}_{\mu n}$", log=True)
    names = ["pbc_b", "finite0", "finite2", "finite4"]
    labels = [
        r"$\mathcal{A}_{\mathrm{spec}}(k,E)$",
        r"$l_b=0$: $\mathcal{A}_{\mathrm{3seg}}^{L}$",
        r"$l_b=2$: $\mathcal{A}_{\mathrm{3seg}}^{L}$",
        r"$l_b=4$: $\mathcal{A}_{\mathrm{3seg}}^{L}$",
    ]
    for i, ax in enumerate(bb.flat):
        scatter(ax, unpack(names[i]), 2.1)
        axis(ax, (-0.4, 5), xlabel=i >= 2, ylabel=i % 2 == 0)
        ax.set_yticks([0, 2, 4])
        ax.set_title(labels[i], pad=3)
        if i % 2:
            ax.tick_params(labelleft=False)
        if i > 0:
            ax.axhspan(-0.4, 0, color="#e2e2e2", lw=0, zorder=1)
            intersections(ax, helper["finite"][i - 1], True)
    bb[1, 0].set_xticklabels([r"$-1/2$", "0", ""])
    bb[1, 1].set_xticklabels(["", "0", r"$1/2$"])
    scale(fig.add_subplot(gb[0, 2]), "Fourier-component weight")
    scale(fig.add_subplot(gb[1, 2]), r"$\overline{\mathcal{B}}^{L}_{\mu n}$")
    aa[0, 0].text(-0.28, 1.25, "(a)", transform=aa[0, 0].transAxes, fontweight="bold", fontsize=10)
    bb[0, 0].text(-0.25, 1.25, "(b)", transform=bb[0, 0].transAxes, fontweight="bold", fontsize=10)
    fig.text(
        0.24,
        0.07,
        r"$\epsilon_*\simeq0.098E_R$, $E_*=\epsilon_*+n_*\omega$",
        ha="center",
        fontsize=7,
    )
    handles = [
        Line2D([0], [0], color=BLUE, marker="o", mfc="none", ls="none", ms=4, label=r"$v_g<0$"),
        Line2D([0], [0], color=RED, marker="o", mfc="none", ls="none", ms=4, label=r"$v_g>0$"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.74, 0.045),
        fontsize=7,
        handlelength=1.2,
        columnspacing=1.5,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=450, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
