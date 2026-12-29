import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Rectangle

from floquet_scattering.storage import load

BLUE = "#2F6F9F"
RED = "#BD3345"
YELLOW = "#F2C430"


def fold(energy):
    return (np.asarray(energy) + 0.25) % 0.5 - 0.25


def draw_c(fig, data, label_x):
    energy = data["energy"]
    profile = fig.add_axes([0.065, 0.407, 0.915, 0.130])
    profile.set(xlim=(0, 1), ylim=(-0.30, 1.52))
    profile.axis("off")
    fig.text(label_x, 0.407 + 0.130 * (1.63 + 0.30) / 1.82, "(c)", fontsize=10, va="top")
    profile.text(
        0.5,
        1.63,
        "Transmission and reflection through adiabatic interfaces",
        ha="center",
        va="top",
        fontsize=10,
    )
    x = np.linspace(0, 1, 6500)
    xi = np.clip(np.minimum((x - 0.14) / 0.30, (0.86 - x) / 0.30), 0, 1)
    gaps = ((x > 0.455) & (x < 0.485)) | ((x > 0.515) & (x < 0.545))
    pot = 0.27 * xi * np.cos(2 * np.pi * 100 * x)
    env = 0.72 + 0.42 * xi
    pot[gaps] = np.nan
    env[gaps] = np.nan
    profile.plot(x, pot, color=BLUE, lw=0.85)
    profile.plot(x, env, color=RED, lw=1.25)
    for center in [0.47, 0.53]:
        profile.text(center, 0, r"$\cdots$", ha="center", va="center", fontsize=10, color=BLUE)
        profile.text(center, 1.14, r"$\cdots$", ha="center", va="center", fontsize=10, color=RED)
    profile.text(0.005, 0.38, r"$V(x,t)$", color=BLUE, fontsize=9)
    profile.text(0.005, 1.15, r"$\xi(x)$", color=RED, fontsize=9)
    profile.text(0.065, 0.76, "0", color=RED, fontsize=8)
    profile.text(0.50, 1.22, "1", color=RED, ha="center", fontsize=8)
    profile.text(0.935, 0.76, "0", color=RED, fontsize=8)
    for a, b, label in [
        (0.14, 0.44, r"$l_b\gg1$"),
        (0.44, 0.56, r"$l$"),
        (0.56, 0.86, r"$l_b\gg1$"),
    ]:
        profile.annotate(
            "", (b, 0.45), (a, 0.45), arrowprops=dict(arrowstyle="<->", lw=0.65, color="0.35")
        )
        profile.text((a + b) / 2, 0.48, label, ha="center", va="bottom", fontsize=8)
    profile.annotate("", (0.995, -0.22), (0.90, -0.22), arrowprops=dict(arrowstyle="->", lw=0.65))
    profile.text(0.995, -0.21, r"$x$", ha="right", va="bottom", fontsize=9)
    positions = [
        0.07,
        0.14 + 0.30 * 0.33,
        0.14 + 0.30 * 0.67,
        0.50,
        0.86 - 0.30 * 0.67,
        0.86 - 0.30 * 0.33,
        0.93,
    ]
    values = data["xi"]
    centers = 0.065 + 0.915 * np.linspace(0.065, 0.935, len(values))
    profile.text(0.50, 0.31, "oscillation", color=RED, fontsize=7.0, ha="center")
    qgrid = np.linspace(-0.5, 0.5, 2001)
    marks = []

    for i, (pos, val) in enumerate(zip(positions, values)):
        profile.add_patch(
            Rectangle((pos - 0.014, -0.29), 0.028, 0.58, fill=False, ec="0.25", lw=0.8)
        )
        if val > 0:
            amp = 0.135 * val
            profile.annotate(
                "",
                (pos, amp),
                (pos, -amp),
                arrowprops=dict(
                    arrowstyle="<->,head_length=0.30,head_width=0.18",
                    mutation_scale=7 * val,
                    color=RED,
                    lw=0.95,
                    shrinkA=0,
                    shrinkB=0,
                ),
                zorder=9,
            )
        center = centers[i]
        ax = fig.add_axes([center - 0.056, 0.261, 0.112, 0.100])
        ax.set_zorder(20)
        ax.patch.set_alpha(0)

        ax.plot(qgrid, data["folded"][i], color=BLUE, lw=1.1)
        branch_q, branch_eps = data["q"][i], data["eps"][i]
        ax.plot(branch_q, branch_eps, color=YELLOW, lw=2.5, zorder=3)
        endpoints = [(branch_q[j], branch_eps[j], data["cut"][i, j]) for j in (0, -1)]
        for qe, ee, is_cut in endpoints:
            ax.plot(
                qe,
                ee,
                "s" if is_cut else "D",
                ms=3.1,
                color="0.25",
                mec="none",
                mew=0,
                clip_on=False,
                zorder=6,
            )
        if i == 3:
            ax.annotate(
                "band edge",
                xy=endpoints[1][:2],
                xytext=(-2, 4),
                textcoords="offset points",
                ha="right",
                fontsize=6.5,
                color="0.25",
                zorder=12,
            )
            ax.annotate(
                "zone cut",
                xy=endpoints[0][:2],
                xytext=(-2, 5),
                textcoords="offset points",
                ha="right",
                fontsize=6.5,
                color="0.25",
                zorder=12,
            )
        if i == 5:
            ax.annotate(
                "branch",
                xy=(branch_q[len(branch_q) // 2], branch_eps[len(branch_eps) // 2]),
                xytext=(-2, 5),
                textcoords="offset points",
                ha="right",
                color="#A17A00",
                fontsize=6.5,
                zorder=30,
            )

        ax.axhline(float(fold(energy) / 0.5), color=RED, lw=0.65, ls=(0, (3, 2)), alpha=0.7)
        q = data["markers"][i]
        point = (q, float(fold(energy) / 0.5))
        ax.plot(*point, "o", ms=4, color=RED, mec="none", mew=0, zorder=8)
        ax.set(xlim=(-0.5, 0.5), ylim=(-0.5, 0.5), xticks=[-0.5, 0, 0.5], yticks=[-0.5, 0, 0.5])
        ax.set_xticklabels([r"$-\frac{1}{2}$", "0", r"$\frac{1}{2}$"])
        ax.set_yticklabels([r"$-\frac{1}{2}$", "0", r"$\frac{1}{2}$"] if i == 0 else [])
        ax.tick_params(labelsize=7, pad=2)
        ax.set_xlabel(r"$k/(2\pi)$", fontsize=8, labelpad=0)
        if i == 0:
            ax.set_ylabel(r"$\epsilon/\omega$", fontsize=9, labelpad=0)
        ax.set_title(r"$\xi=2/3$" if i in (2, 4) else rf"$\xi={val:g}$", fontsize=9, pad=4)
        for spine in ax.spines.values():
            spine.set_color("0.55")
            spine.set_linestyle((0, (3, 2)))
        fig.add_artist(
            ConnectionPatch(
                (pos, -0.29),
                (0.5, 1.30),
                coordsA=profile.transData,
                coordsB=ax.transAxes,
                arrowstyle="->",
                mutation_scale=6,
                lw=0.7,
                color="0.35",
            )
        )
        if i in (0, len(values) - 1):
            channel = "in" if i == 0 else "tr"
            ax.annotate(
                rf"$E_{{\rm {channel}}}={energy:g}E_R$",
                xy=point,
                xytext=(-2, 7),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=7,
                color=RED,
                zorder=12,
            )
        marks.append((ax, point))
    for (a, p), (b, r) in zip(marks[:-1], marks[1:]):
        fig.add_artist(
            ConnectionPatch(
                p,
                r,
                coordsA=a.transData,
                coordsB=b.transData,
                connectionstyle="arc3,rad=-0.43",
                arrowstyle="-|>",
                mutation_scale=8,
                color=RED,
                lw=1.05,
                shrinkA=4,
                shrinkB=4,
                zorder=7,
            )
        )
    purple = "#8733A5"
    eref = data["edge"]
    epoint = float(fold(eref) / 0.5)
    incoming = []
    outgoing = []
    for i in range(3):
        ax = marks[i][0]
        q = data["reflected"][i]
        ax.axhline(epoint, color=purple, lw=0.65, ls=(0, (2, 2)), alpha=0.65)
        ax.plot(q, epoint, "o", ms=3.7, color=purple, mec="none", mew=0, zorder=11)
        incoming.append((ax, (q, epoint)))
        if i < 2:
            ax.plot(-q, epoint, "o", ms=3.7, color=purple, mec="none", mew=0, zorder=11)
            outgoing.append((ax, (-q, epoint)))
    for (a, p), (b, r) in zip(incoming[:-1], incoming[1:]):
        fig.add_artist(
            ConnectionPatch(
                p,
                r,
                coordsA=a.transData,
                coordsB=b.transData,
                connectionstyle="arc3,rad=-.23",
                arrowstyle="-|>",
                mutation_scale=7,
                color=purple,
                lw=1,
                shrinkA=4,
                shrinkB=4,
                zorder=10,
            )
        )
    marks[2][0].plot(-0.5, epoint, "o", ms=3.7, color=purple, mec="none", mew=0, zorder=11)
    return_path = [(marks[2][0], (-0.5, epoint)), outgoing[1], outgoing[0]]
    for (a, p), (b, r) in zip(return_path[:-1], return_path[1:]):
        fig.add_artist(
            ConnectionPatch(
                p,
                r,
                coordsA=a.transData,
                coordsB=b.transData,
                connectionstyle="arc3,rad=-.24",
                arrowstyle="-|>",
                mutation_scale=7,
                color=purple,
                lw=1,
                shrinkA=4,
                shrinkB=4,
                zorder=10,
            )
        )
    marks[0][0].annotate(
        rf"$E_{{\rm in}}={eref:.3f}E_R$",
        xy=incoming[0][1],
        xytext=(-2, 7),
        textcoords="offset points",
        ha="right",
        color=purple,
        fontsize=6.5,
        zorder=30,
    )
    marks[0][0].annotate(
        rf"$E_{{\rm out}}={eref:.3f}E_R$",
        xy=outgoing[0][1],
        xytext=(-3, -13),
        textcoords="offset points",
        ha="left",
        color=purple,
        fontsize=6.5,
        zorder=30,
    )
    marks[2][0].annotate(
        "Turning point",
        xy=(0.5, epoint),
        xytext=(-2, 7),
        textcoords="offset points",
        ha="right",
        fontsize=6.5,
        color=purple,
        zorder=30,
    )


def draw_oscillation_arrow(ax: plt.Axes, x: float, y0: float, y1: float, color: str) -> None:
    arr = FancyArrowPatch(
        (x, y0),
        (x, y1),
        arrowstyle="<->",
        mutation_scale=8.0,
        color=color,
        lw=1.0,
        zorder=5,
    )
    ax.add_patch(arr)


def draw_modulated_cosine(
    ax: plt.Axes,
    y0: float,
    x_start: float,
    x_left_bulk: float,
    x_right_bulk: float,
    x_end: float,
    ramp: bool,
    color: str,
) -> None:
    x = np.linspace(x_start, x_end, 600)
    if ramp:
        envelope = np.piecewise(
            x,
            [
                x < x_left_bulk,
                (x >= x_left_bulk) & (x <= x_right_bulk),
                x > x_right_bulk,
            ],
            [
                lambda xx: np.clip((xx - x_start) / (x_left_bulk - x_start), 0.0, 1.0),
                1.0,
                lambda xx: np.clip((x_end - xx) / (x_end - x_right_bulk), 0.0, 1.0),
            ],
        )
    else:
        envelope = ((x >= x_left_bulk) & (x <= x_right_bulk)).astype(float)

    periods_on_platform = 5
    phase = 2.0 * np.pi * periods_on_platform * (x - x_left_bulk) / (x_right_bulk - x_left_bulk)
    amp = 0.058
    y = y0 + amp * envelope * np.cos(phase)
    y[(x > 0.465) & (x < 0.535)] = np.nan
    ax.plot(x, y, color=color, lw=1.25, zorder=4)
    ax.plot([0.055, x_start], [y0, y0], color=color, lw=1.0, zorder=2)
    ax.plot([x_end, 0.945], [y0, y0], color=color, lw=1.0, zorder=2)
    ax.axhline(y0, xmin=0.055, xmax=0.945, color="0.78", lw=0.55, zorder=1)
    ax.text(0.905, y0 + 0.068, r"$V(x,t)$", ha="right", va="bottom", fontsize=8.0, color=color)


def draw_length_arrow(ax: plt.Axes, x0: float, x1: float, y: float, label: str) -> None:
    ax.annotate(
        "",
        xy=(x1, y),
        xytext=(x0, y),
        arrowprops=dict(arrowstyle="<->", lw=0.75, color="0.20"),
    )
    ax.text(0.5 * (x0 + x1), y - 0.024, label, ha="center", va="top", fontsize=8.0)


def plot_interface_schematic(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    color = "#2F6F9F"
    rows = [
        (0.655, "hard", 0.18, 0.18, 0.82, 0.82, False),
        (0.315, "adiabatic (ramp)", 0.10, 0.30, 0.70, 0.90, True),
    ]
    for y0, label, x_start, x_left_bulk, x_right_bulk, x_end, ramp in rows:
        label_dy = 0.072 if not ramp else 0.080
        ax.text(0.18, y0 + label_dy, label, ha="left", va="bottom", fontsize=8.0)
        draw_modulated_cosine(
            ax,
            y0=y0,
            x_start=x_start,
            x_left_bulk=x_left_bulk,
            x_right_bulk=x_right_bulk,
            x_end=x_end,
            ramp=ramp,
            color=color,
        )
        ax.text(0.50, y0, r"$\cdots$", ha="center", va="center", fontsize=12.0, color="0.15")
        draw_oscillation_arrow(ax, 0.58, y0 - 0.044, y0 + 0.044, "#C00000")
        ax.text(
            0.605,
            y0 + 0.044,
            "oscillation",
            ha="left",
            va="center",
            fontsize=7.2,
            color="#C00000",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.25),
            zorder=8,
        )
        draw_length_arrow(ax, x_left_bulk, x_right_bulk, y0 - 0.105, r"$l$")
        if ramp:
            draw_length_arrow(ax, x_start, x_left_bulk, y0 - 0.135, r"$l_b$")
            draw_length_arrow(ax, x_right_bulk, x_end, y0 - 0.135, r"$l_b$")

    ax.text(0.00, 0.98, "(b)", ha="left", va="top", fontsize=10.0)
    ax.text(0.50, 0.91, "interface envelope", ha="center", va="top", fontsize=10.0)


# One perceptually ordered palette is shared by every spectrum.
DELTA_N = np.arange(-2, 3)
COLORS = ["#3B4CC0", "#009E73", "#171717", "#E69F00", "#CC3311"]
# Elastic green is kept visually separate from the dashed black total.
COLORS[2] = "#7A9B18"


def load_and_check(path):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    e, ns, alpha, t = (d[k] for k in ["E_in_over_ER", "n_values", "incident_indices", "T_out"])
    omega = float(d["omega_over_ER"][0])
    assert np.all(np.diff(e) > 0) and np.all((alpha >= 0) & (alpha < len(ns)))
    assert float(d["V_over_ER"][0]) == 1 and omega == 0.5
    eps = e - ns[alpha] * omega
    assert np.max(np.abs(eps)) < 0.5 * omega
    # Cache columns are absolute outgoing Floquet indices. Reindex relative to
    # each physical incident channel before selecting the five displayed curves.
    rel = ns[None, :] - ns[alpha, None]
    open_mask = (eps[:, None] + omega * ns[None, :]) > 0
    assert np.all(np.isfinite(t[:, open_mask]))
    assert np.all(~np.isfinite(t[:, ~open_mask]))
    assert np.nanmin(t) >= 0
    total = np.sum(np.where(open_mask[None, :, :], t, 0), axis=-1)
    assert total.max() <= 1 + 1e-10
    modes = np.zeros((t.shape[0], e.size, len(DELTA_N)))
    for j, dn in enumerate(DELTA_N):
        mask = (rel == dn) & open_mask
        modes[:, :, j] = np.sum(np.where(mask[None, :, :], t, 0), axis=-1)
    # The black total includes every retained open channel, including |dn|>2.
    # No clipping, renormalization, or additional smoothing is applied.
    assert np.all(total + 1e-12 >= modes.sum(-1))
    return d, modes, total


def spectra(fig, spec, d, modes, total, titles, label):
    gs = spec.subgridspec(2, 2, wspace=0.18, hspace=0.22)
    axes = []
    for j in range(4):
        ax = fig.add_subplot(gs[j // 2, j % 2])
        e = d["E_in_over_ER"]
        for n, color in enumerate(COLORS):
            ax.plot(e, modes[j, :, n], color=color, lw=1.05 if n == 2 else 0.92, zorder=3)
        ax.plot(e, total[j], color="black", lw=1.2, ls=(0, (4.2, 2.5)), zorder=5)
        ax.set(xlim=(0, 5), ylim=(-0.035, 1.04), xticks=[0, 2, 4], yticks=[0, 0.5, 1])
        ax.set_title(titles[j], fontsize=8.5, pad=2)
        ax.tick_params(labelsize=7, pad=1.5)
        if j // 2 == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r"$E_{\rm in}/E_R$", fontsize=9, labelpad=0.5)
        if j % 2 == 0:
            ax.set_ylabel("Transmittance", fontsize=8, labelpad=1)
        else:
            ax.tick_params(labelleft=False)
        axes.append(ax)
    fig.text(
        axes[0].get_position().x0 - 0.032, axes[0].get_position().y1 + 0.025, label, fontsize=10
    )
    return axes


def plot(src, out):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
        }
    )
    hard, hm, ht = load_and_check(src / "hard.npz")
    ramp, rm, rt = load_and_check(src / "ramp.npz")
    assert np.array_equal(hard["V0_over_ER"], [0, 0.2, 0.5, 1])
    assert np.array_equal(ramp["ramp_lengths"], [0, 4, 8, 16]) and ramp["V0_over_ER"][0] == 0.5
    fig = plt.figure(figsize=(7.25, 6.15))
    outer = fig.add_gridspec(
        1,
        3,
        width_ratios=[1, 0.67, 1],
        wspace=0.20,
        left=0.065,
        right=0.989,
        top=0.92,
        bottom=0.593,
    )
    spectra(fig, outer[0], hard, hm, ht, [rf"$V_0={v:g}E_R$" for v in hard["V0_over_ER"]], "(a)")
    sax = fig.add_subplot(outer[1])
    plot_interface_schematic(sax)
    spectra(fig, outer[2], ramp, rm, rt, [rf"$l_b={lb:g}$" for lb in ramp["ramp_lengths"]], "(d)")
    # One legend row keeps the quantity labels and channel values together.
    handles = [Line2D([], [], ls="none", label=r"$\overline{\mathcal{T}}_{\Delta n}:\ \Delta n=$")]
    handles.extend(
        Line2D([0], [0], color=c, lw=1.6, label=rf"${n:+d}$" if n else "$0$")
        for n, c in zip(DELTA_N, COLORS)
    )
    handles.append(Line2D([], [], ls="none", label=""))
    handles.append(
        Line2D(
            [0],
            [0],
            color="black",
            lw=1.2,
            ls=(0, (4.2, 2.5)),
            label=r"$\overline{\mathcal{T}}_{\rm tot}$",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.012),
        ncol=8,
        frameon=False,
        fontsize=8,
        handlelength=1.5,
        columnspacing=0.85,
        handletextpad=0.35,
    )
    draw_c(fig, load(src / "branches.npz"), 0.033)
    from matplotlib.text import Text

    for text in fig.findobj(match=Text):
        text.set_path_effects([pe.Stroke(linewidth=1.7, foreground="white"), pe.Normal()])
        text.set_zorder(100)
    fig.savefig(out, dpi=350)
    plt.close(fig)
