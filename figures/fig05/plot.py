import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from figures.style import ticks
from floquet_scattering.storage import load


def plot(src, out_pdf):
    d = load(src / "responses.npz")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig = plt.figure(figsize=(7.25, 3.25))
    # Evenly spaced quasienergy Brillouin-zone dividers: hbar*omega = 0.2 E_R over (0, 2) E_R
    bz_edges = np.arange(0.2, 2.0, 0.2)

    left = fig.add_gridspec(2, 1, left=0.065, right=0.305, bottom=0.20, top=0.91, hspace=0.46)
    for ip, name in enumerate(["hard interfaces", r"ramp, $l_b=4$"]):
        sub = left[ip].subgridspec(2, 2, height_ratios=[1.7, 0.7], hspace=0.44, wspace=0.20)
        for side in range(2):
            ax = fig.add_subplot(sub[0, side])
            k = d[f"open_k_{ip}"]
            e = d[f"open_E_{ip}"]
            b = d[f"B_{ip}_{side}"]
            order = np.argsort(b)
            ko, eo, bo = k[order], e[order], b[order]
            vis = bo >= 1e-4

            # Keep both sets of samples under the BZ dividers.
            if np.any(~vis):
                ax.scatter(
                    ko[~vis],
                    eo[~vis],
                    c=np.sqrt(np.clip(bo[~vis], 0, 1)),
                    cmap="Greys",
                    vmin=0,
                    vmax=1,
                    s=1.7,
                    lw=0,
                    rasterized=False,
                    zorder=0.5,
                )
            for y_bz in bz_edges:
                ax.axhline(y_bz, color="#ADB3BA", lw=0.43, ls=(0, (3, 2)), zorder=3.3)
            ax.scatter(
                ko[vis],
                eo[vis],
                c=np.sqrt(np.clip(bo[vis], 0, 1)),
                cmap="Greys",
                vmin=0,
                vmax=1,
                s=1.7,
                lw=0,
                rasterized=False,
                zorder=2.5,
            )

            ax.set(xlim=(-0.5, 0.5), ylim=(0, 2), xticks=[-0.5, 0, 0.5], yticks=[0, 1, 2])
            ax.set_xticklabels([r"$-\frac{1}{2}$", "0", r"$\frac{1}{2}$"])
            ax.tick_params(pad=1, length=2)
            for spine in ax.spines.values():
                spine.set_zorder(6)
            ax.xaxis.set_zorder(20)
            ax.yaxis.set_zorder(20)
            ax.set_title(
                r"$\mathcal{A}_{\mathrm{3seg}}^{" + ("L" if side == 0 else "R") + r"}$", pad=1
            )
            if side == 0:
                ax.set_ylabel(r"$E/E_R$", labelpad=0)
            else:
                ax.tick_params(labelleft=False)
            ax.annotate(
                name,
                xy=(0, 1.93),
                xytext=(0, -2),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=5.6,
                zorder=10,
                path_effects=[pe.Stroke(linewidth=1.6, foreground="white"), pe.Normal()],
            )

        ax = fig.add_subplot(sub[1, :])
        x = d[f"T_E_{ip}"]
        ax.plot(x, d[f"T_L_{ip}"], color="#2474A8", lw=0.85, label="L", zorder=3)
        ax.plot(x, d[f"T_R_{ip}"], color="#B52D40", ls="--", lw=0.85, label="R", zorder=4)
        ax.set(xlim=(0, 2), ylim=(-0.05, 1.05), xticks=[0, 1, 2], yticks=[0, 1])
        ax.set_xlabel(r"$E/E_R$", labelpad=-1)
        ax.set_ylabel(r"$\overline{\mathcal{T}}_{\rm tot}$", labelpad=1)
        ax.tick_params(pad=1, length=2)
        ax.xaxis.set_zorder(20)
        ax.yaxis.set_zorder(20)
        if ip == 0:
            leg = ax.legend(
                loc="center",
                bbox_to_anchor=(0.57, 0.65),
                frameon=False,
                fontsize=6,
                ncol=2,
                handlelength=1,
                columnspacing=0.5,
                borderpad=0,
            )
            for t in leg.get_texts():
                t.set_path_effects([pe.Stroke(linewidth=1.4, foreground="white"), pe.Normal()])

    ax = fig.add_axes([0.39, 0.20, 0.16, 0.71])
    for ip, (color, ls) in enumerate([("#052666", "-"), ("#008C8C", "--")]):
        ax.plot(
            d[f"I_E_{ip}"], d[f"I_{ip}"], color=color, ls=ls, lw=1.1, label=["hard", r"$l_b=4$"][ip]
        )
    ax.axhline(1, color=".56", ls=":", lw=0.65, zorder=1)
    ax.set(xlim=(0, 2), ylim=(-0.06, 1.1), xticks=[0, 1, 2], yticks=[0, 0.5, 1])
    ax.set_xlabel(r"$E_0/E_R$", labelpad=1)
    ax.set_ylabel(r"$\mathcal{I}(E_0)/(\hbar\omega)$", labelpad=1)
    ax.legend(loc="lower right", frameon=False, fontsize=7, handlelength=1.5)

    colors = ["#244B9B", "#408CC0", "#75B8CC", "#B7A3A9", "#DB9271", "#C6563F", "#92253B"]
    right = fig.add_gridspec(
        2, 2, left=0.64, right=0.99, bottom=0.20, top=0.91, wspace=0.18, hspace=0.35
    )
    for ip in range(2):
        for side in range(2):
            ax = fig.add_subplot(right[ip, side])
            selected = -1 if side == 0 else 1
            x = d[f"R_E_{ip}_{side}"]
            for j, dn in enumerate(range(-3, 4)):
                ax.plot(
                    x,
                    d[f"R_{ip}_{side}"][j],
                    color=colors[j],
                    lw=1.32 if dn == selected else 0.62,
                    zorder=3 if dn == selected else 2,
                )
            ax.plot(
                x, d[f"R_total_{ip}_{side}"], color="black", lw=0.85, ls=(0, (3, 1.5)), zorder=5
            )
            ax.set(xlim=(0, 2), ylim=(-0.03, 1.06), xticks=[0, 1, 2], yticks=[0, 0.5, 1])
            ax.tick_params(pad=1, length=2)
            if side == 0:
                ax.set_ylabel("Reflectance", fontsize=7, labelpad=1)
            else:
                ax.tick_params(labelleft=False)
            if ip == 0:
                ax.set_title(["left incidence", "right incidence"][side], pad=3)
            else:
                ax.set_xlabel(r"$E_{\rm in}/E_R$", labelpad=1)
            ax.annotate(
                ["hard interfaces", r"ramp, $l_b=4$"][ip],
                xy=(1.32 if side == 0 else 1.12, 0.69 if ip == 0 else 0.73),
                xytext=(0, 0),
                textcoords="offset points",
                fontsize=5.8,
                ha="center",
                va="center",
                zorder=10,
                path_effects=[pe.Stroke(linewidth=1.6, foreground="white"), pe.Normal()],
            )

    legend_ax = fig.add_axes([0.61, 0.025, 0.39, 0.105])
    legend_ax.axis("off")
    legend_ax.text(
        0.31,
        0.78,
        r"$\mathcal{R}_{\Delta n}:\ \Delta n=$",
        transform=legend_ax.transAxes,
        fontsize=6,
        ha="right",
        va="center",
    )
    for row, indices in enumerate([range(0, 4), range(4, 7)]):
        y = 0.78 - 0.48 * row
        for col, j in enumerate(indices):
            x = 0.34 + 0.165 * col
            legend_ax.plot(
                [x, x + 0.07],
                [y, y],
                color=colors[j],
                lw=1,
                transform=legend_ax.transAxes,
                clip_on=False,
            )
            legend_ax.text(
                x + 0.085,
                y,
                f"$+{j-3}$" if j > 3 else f"${j-3}$",
                transform=legend_ax.transAxes,
                fontsize=6,
                va="center",
            )
    legend_ax.plot(
        [0.835, 0.905], [0.30, 0.30], color="black", ls="--", lw=0.85, transform=legend_ax.transAxes
    )
    legend_ax.text(
        0.92,
        0.30,
        r"$\mathcal{R}_{\rm tot}$",
        transform=legend_ax.transAxes,
        fontsize=6,
        va="center",
    )

    cax = fig.add_axes([0.065, 0.050, 0.240, 0.023])
    values = np.linspace(0, 1, 257)
    for lo, hi in zip(values[:-1], values[1:]):
        cax.add_patch(
            plt.Rectangle(
                (lo, 0),
                hi - lo,
                1,
                facecolor=plt.get_cmap("Greys")(np.sqrt((lo + hi) / 2)),
                edgecolor=plt.get_cmap("Greys")(np.sqrt((lo + hi) / 2)),
                linewidth=0.19,
            )
        )
    cax.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[])
    cax.tick_params(labelsize=6, pad=1, length=2)
    cax.text(
        -0.045,
        0.46,
        r"$\overline{\mathcal{B}}^{L/R}_{\mu n}$",
        ha="right",
        va="center",
        transform=cax.transAxes,
        fontsize=8,
    )

    for x, label in [(0.012, "(a)"), (0.335, "(b)"), (0.584, "(c)")]:
        fig.text(x, 0.965, label, fontsize=10, va="top")

    for ax in fig.axes:
        if ax.axison and ax is not cax:
            ticks(ax, ax.get_position().height > 0.21)

    ax = fig.axes[0]
    x = -0.095
    low, high = bz_edges[4:6]
    ax.plot([x, x], [low, high], lw=0.52, color=".23", zorder=11)
    for y, sign in [(low, 1), (high, -1)]:
        ax.plot(
            [x - 0.018, x, x + 0.018],
            [y + sign * 0.059, y, y + sign * 0.059],
            lw=0.52,
            color=".23",
            solid_capstyle="round",
            zorder=11,
        )
    ax.text(
        x + 0.047,
        (low + high) / 2,
        r"$\hbar\omega$",
        fontsize=7.1,
        va="center",
        ha="left",
        color="black",
        zorder=12,
        path_effects=[pe.withStroke(linewidth=1.1, foreground="white")],
    )

    fig.savefig(out_pdf, dpi=350)
    plt.close(fig)
