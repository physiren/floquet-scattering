import matplotlib.colors as colors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.markers import MarkerStyle

from figures.style import ticks
from floquet_scattering.storage import load

COL = ["#0072B2", "#D55E00", "#009E73", "#AA4499"]


def draw(ax, points, base, markers=(), size=1.4, marker_size=11, point_colors=None):
    """Stable low-to-high weight order; reuse one vector marker for uniform data."""
    p = np.asarray(points)
    rgb = (
        np.tile(colors.to_rgb(base), (len(p), 1))
        if point_colors is None
        else np.asarray(point_colors)
    )
    sz = np.full(len(p), size)
    shapes = np.full(len(p), "o", dtype=object)
    for x, y, w, c, shape in markers:
        p = np.vstack([p, [x, y, w]])
        rgb = np.vstack([rgb, colors.to_rgb(c)])
        sz = np.r_[sz, marker_size]
        shapes = np.append(shapes, shape)
    idx = np.argsort(p[:, 2], kind="stable")
    p = p[idx]
    rgb = rgb[idx]
    sz = sz[idx]
    shapes = shapes[idx]
    w = np.clip(p[:, 2], 0, 1)[:, None]
    opaque_rgb = 1 - w + w * rgb
    # One marker path AND one scalar area are both required for PDF/SVG reuse.
    # Repeating an identical path or identical size N times makes Matplotlib's
    # uses_per_path equal 1 and causes every Bezier circle to be written inline.
    uniform = len(p) == 0 or (np.all(shapes == shapes[0]) and np.all(sz == sz[0]))
    if uniform:
        shape = str(shapes[0]) if len(p) else "o"
        area = float(sz[0]) if len(p) else float(size)
        col = ax.scatter(
            p[:, 0],
            p[:, 1],
            s=area,
            marker=shape,
            c=opaque_rgb,
            alpha=1,
            linewidths=0,
            edgecolors="none",
            rasterized=False,
        )
    else:
        # The few mixed circle/square highlights retain the exact global weight
        # order; regrouping them by shape would change the painter order.
        col = ax.scatter(
            p[:, 0],
            p[:, 1],
            s=sz,
            c=opaque_rgb,
            alpha=1,
            linewidths=0,
            edgecolors="none",
            rasterized=False,
        )
        paths = {
            key: MarkerStyle(key).get_path().transformed(MarkerStyle(key).get_transform())
            for key in set(shapes)
        }
        col.set_paths([paths[key] for key in shapes])
    return col


def plot(src, out_pdf):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 7.8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    spectrum = load(src / "complete_spectrum.npz")
    tseg = load(src / "three_seg_data.npz")

    fig = plt.figure(figsize=(7.0, 3.98))
    gs_outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.09, 1.18],
        hspace=0.38,
        left=0.068,
        right=0.955,
        bottom=0.095,
        top=0.925,
    )
    # Top row: (a) Free resonances | (b) Driven spectrum | (c) Total transmittance
    gs_top = gs_outer[0].subgridspec(1, 3, width_ratios=[1.0, 1.0, 2.35], wspace=0.22)
    # Bottom block: 2 rows (Left top, Right bottom) x 4 histogram columns (with gap after Transmission (d))
    gs_bot = gs_outer[1].subgridspec(
        2,
        5,
        width_ratios=[1.0, 0.24, 1.0, 1.0, 1.0],
        wspace=0.11,
        hspace=0.16,
    )

    a = fig.add_subplot(gs_top[0, 0])
    b = fig.add_subplot(gs_top[0, 1])
    c = fig.add_subplot(gs_top[0, 2])

    d_L = fig.add_subplot(gs_bot[0, 0])
    d_R = fig.add_subplot(gs_bot[1, 0])
    e_L = fig.add_subplot(gs_bot[0, 2])
    e_R = fig.add_subplot(gs_bot[1, 2])
    f_L = fig.add_subplot(gs_bot[0, 3])
    f_R = fig.add_subplot(gs_bot[1, 3])
    g_L = fig.add_subplot(gs_bot[0, 4])
    g_R = fig.add_subplot(gs_bot[1, 4])

    halo = [pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()]

    guide = dict(color="#DCE0E5", lw=0.40, ls=(0, (2.2, 2.5)))
    for ax in (a, b):
        for E in range(1, 6):
            ax.axhline(E, zorder=2.5 if ax is b else 0.5, **guide)

    # ---- (a) Free resonances with explicit (Delta K, Delta E) spans ----
    for ax in (a, b):
        ax.set(xlim=(-1.19, 1.19), ylim=(0, 5.5), xticks=[-1, 0, 1], yticks=[0, 2, 4])
        ax.set_xlabel(r"$K/G$", labelpad=1.5)
    a.set_ylabel(r"$E/E_R$", labelpad=2)
    b.tick_params(labelleft=False)

    x = np.linspace(-1.2, 1.2, 501)
    a.plot(x, 4.0 * x * x + 0.25, color=".42", lw=0.9, zorder=2)

    guide_col = "#5B748C"
    # n = 1 resonance: (-0.45, 1.06) -> (+0.55, 1.46); lower-right corner (+0.55, 1.06)
    xl1, xr1 = 0.4 / 8.0 - 0.5, 0.4 / 8.0 + 0.5
    yl1, yr1 = 4.0 * xl1 * xl1 + 0.25, 4.0 * xr1 * xr1 + 0.25
    a.plot([xl1, xr1], [yl1, yr1], color=".25", lw=0.9, marker="D", ms=3.8, zorder=5)
    a.plot([xl1, xr1, xr1], [yl1, yl1, yr1], color=guide_col, lw=0.7, ls="--", zorder=3)
    a.text(
        0.02,
        1.56,
        r"$n=1$",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color=".2",
        path_effects=halo,
        zorder=6,
    )
    a.text(
        0.05,
        yl1 - 0.14,
        r"$G$",
        ha="center",
        va="top",
        fontsize=6.6,
        color=guide_col,
        path_effects=halo,
        zorder=6,
    )
    a.text(
        xr1 + 0.08,
        0.5 * (yl1 + yr1),
        r"$\hbar\omega$",
        ha="left",
        va="center",
        fontsize=6.6,
        color=guide_col,
        path_effects=halo,
        zorder=6,
    )

    # n = 2 resonance: (-0.95, 3.86) -> (+1.05, 4.66); upper-left corner (-0.95, 4.66)
    xl2, xr2 = 0.4 / 8.0 - 1.0, 0.4 / 8.0 + 1.0
    yl2, yr2 = 4.0 * xl2 * xl2 + 0.25, 4.0 * xr2 * xr2 + 0.25
    a.plot([xl2, xr2], [yl2, yr2], color=".25", lw=0.9, marker="*", ms=4.5, zorder=5)
    a.plot([xl2, xl2, xr2], [yl2, yr2, yr2], color=guide_col, lw=0.7, ls="--", zorder=3)
    a.text(
        0.16,
        3.88,
        r"$n=2$",
        ha="center",
        va="top",
        fontsize=6.8,
        color=".2",
        path_effects=halo,
        zorder=6,
    )
    a.text(
        0.05,
        yr2 + 0.14,
        r"$2G$",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color=guide_col,
        path_effects=halo,
        zorder=6,
    )
    a.text(
        xl2 + 0.08,
        0.5 * (yl2 + yr2) + 0.05,
        r"$2\hbar\omega$",
        ha="left",
        va="center",
        fontsize=6.5,
        color=guide_col,
        path_effects=halo,
        zorder=6,
    )

    # ---- (b) Driven spectrum ----
    ends = spectrum["endpoints"]
    assert np.array_equal(spectrum["points"][-len(ends) :], ends[:, 2:5])
    ordinary = spectrum["points"][: -len(ends)]
    background = np.vstack([ordinary, ends[ends[:, 0] != 2, 2:5]])
    draw(b, background, "#334E68", size=1.4).set_zorder(2)

    markers = []
    for group, (order, band) in enumerate([(1, 0), (1, 1)]):
        rows = ends[(ends[:, 0] == order) & (ends[:, 1] == band)]
        first = rows[rows[:, 2] == np.unique(rows[:, 2])[0]]
        top = first[np.argsort(first[:, 4])[-2:]]
        frequencies = top[:, 5]
        chosen = rows[np.isin(rows[:, 5], frequencies)]
        for _, _, K, E_val, w, l_idx, q_val in chosen:
            markers.append((K, E_val, w, COL[group], "o"))
    selected = draw(b, np.empty((0, 3)), "#334E68", markers, marker_size=2.3)
    selected.set_zorder(10)

    # Slightly pull (c) rightward so its y-label has generous spacing from (b)
    pos_c = c.get_position()
    shift_c = 0.032
    c.set_position([pos_c.x0 + shift_c, pos_c.y0, pos_c.width - shift_c, pos_c.height])

    # ---- (c) Long-lattice smoothed total transmittance ----
    c.axvspan(0.697451, 1.097451, color="#DCECF7", lw=0, zorder=0)
    c.axvspan(1.392529, 1.792529, color="#FBE5D2", lw=0, zorder=0)

    E_sw = tseg["E"]
    T_tot = tseg["T_tot"]
    c.plot(E_sw, T_tot[0], color=COL[0], lw=1.05, label="left", zorder=4)
    c.plot(E_sw, T_tot[1], color=COL[1], lw=1.05, ls="--", label="right", zorder=5)

    for e_mark, tag, y_tag in [
        (0.50, "(d)", 0.14),
        (1.25, "(e)", 0.84),
        (3.88, "(f)", 0.42),
        (4.68, "(g)", 0.42),
    ]:
        c.axvline(e_mark, color="#7A7A7A", lw=0.7, ls=":", zorder=2)
        c.text(
            e_mark,
            y_tag,
            tag,
            ha="center",
            va="center",
            fontsize=6.9,
            color="#333333",
            path_effects=halo,
            zorder=8,
        )

    c.set(
        xlim=(0, 5.5),
        ylim=(-0.03, 1.06),
        yticks=[0, 0.5, 1],
        xlabel=r"$E_{\rm in}/E_R$",
        ylabel=r"$\overline{\mathcal{T}}_{\rm tot}$",
    )
    c.xaxis.labelpad = 1.5
    c.yaxis.labelpad = 2
    legend = c.legend(
        frameon=False,
        ncol=2,
        fontsize=7.2,
        loc="lower center",
        bbox_to_anchor=(0.518, 0.04),
        handlelength=1.38,
        columnspacing=1.0,
    )
    for text in legend.get_texts():
        text.set_path_effects([pe.Stroke(linewidth=1.5, foreground="white"), pe.Normal()])

    # ---- (d)-(g) Stacked Left (top) / Right (bottom) outgoing channel histograms ----
    dn_all = tseg["dn_hist"]
    dn_show = np.array([-2, -1, 0, 1, 2])
    idx_show = np.array([int(np.where(dn_all == k)[0][0]) for k in dn_show])

    TL_05, TR_05 = tseg["TL_05"][idx_show], tseg["TR_05"][idx_show]
    RL_125, RR_125 = tseg["RL_125"][idx_show], tseg["RR_125"][idx_show]
    RL_388, RR_388 = tseg["RL_388"][idx_show], tseg["RR_388"][idx_show]
    RL_468, RR_468 = tseg["RL_468"][idx_show], tseg["RR_468"][idx_show]

    bar_w = 0.52
    x_ticks = [-2, -1, 0, 1, 2]
    x_tick_labels = [r"$-2$", r"$-1$", r"$0$", r"$+1$", r"$+2$"]

    top_bars = [d_L, e_L, f_L, g_L]
    bot_bars = [d_R, e_R, f_R, g_R]

    for ax in top_bars + bot_bars:
        ax.axvline(0.0, color="#888888", lw=0.65, ls="--", zorder=1)
        ax.set(xlim=(-2.6, 2.6), ylim=(0, 1.065), xticks=x_ticks, yticks=[0, 0.5, 1.0])
        ax.tick_params(labelsize=6.6, length=2.5)
    for ax in top_bars:
        ax.tick_params(labelbottom=False)
    for ax in bot_bars:
        ax.set_xticklabels(x_tick_labels)
        ax.set_xlabel(r"$\Delta n$", labelpad=1.5)
    for ax in (f_L, f_R, g_L, g_R):
        ax.tick_params(labelleft=False)

    # (d) Transmission at E_in = 0.50 E_R
    for ax, vals, col in [(d_L, TL_05, COL[0]), (d_R, TR_05, COL[1])]:
        ax.axvspan(-2.6, -1.5, color="#EFEFEF", lw=0, zorder=0)
        ax.text(
            -2.05,
            0.52,
            "closed",
            rotation=90,
            ha="center",
            va="center",
            fontsize=5.8,
            color="#666666",
            path_effects=[pe.withStroke(linewidth=1.35, foreground="#EFEFEF")],
            zorder=2,
        )
        ax.bar(dn_show, vals, width=bar_w, color=col, edgecolor="none", zorder=3)
    d_L.set_ylabel(r"$\overline{\mathcal{T}}^{L}_{\Delta n}$", labelpad=2)
    d_R.set_ylabel(r"$\overline{\mathcal{T}}^{R}_{\Delta n}$", labelpad=2)
    d_L.text(
        0.0,
        0.76,
        "elastic",
        ha="center",
        va="bottom",
        fontsize=6.3,
        color="#222222",
        path_effects=halo,
        zorder=6,
    )
    d_R.text(
        0.0,
        0.70,
        "elastic",
        ha="center",
        va="bottom",
        fontsize=6.3,
        color="#222222",
        path_effects=halo,
        zorder=6,
    )

    # (e) n=1 reflection at E_in = 1.25 E_R
    e_L.bar(dn_show, RL_125, width=bar_w, color=COL[0], edgecolor="none", zorder=3)
    e_R.bar(dn_show, RR_125, width=bar_w, color=COL[1], edgecolor="none", zorder=3)
    e_L.set_ylabel(r"$\overline{\mathcal{R}}^{L}_{\Delta n}$", labelpad=2)
    e_R.set_ylabel(r"$\overline{\mathcal{R}}^{R}_{\Delta n}$", labelpad=2)
    e_L.annotate(
        "",
        xy=(-0.72, 0.71),
        xytext=(-0.025, 0.71),
        arrowprops=dict(
            arrowstyle="-|>", color=COL[0], lw=0.85, mutation_scale=6.2, shrinkA=0, shrinkB=0
        ),
        zorder=6,
    )
    e_L.text(
        -0.27,
        0.765,
        r"$-\hbar\omega$",
        ha="center",
        va="bottom",
        fontsize=6.3,
        color=COL[0],
        path_effects=halo,
        zorder=7,
    )
    e_R.annotate(
        "",
        xy=(0.72, 0.71),
        xytext=(0.025, 0.71),
        arrowprops=dict(
            arrowstyle="-|>", color=COL[1], lw=0.85, mutation_scale=6.2, shrinkA=0, shrinkB=0
        ),
        zorder=6,
    )
    e_R.text(
        0.27,
        0.765,
        r"$+\hbar\omega$",
        ha="center",
        va="bottom",
        fontsize=6.3,
        color=COL[1],
        path_effects=halo,
        zorder=7,
    )

    # (f) n=2 reflection at E_in = 3.88 E_R (left transmits, right reflects by +2 hbar*omega)
    f_L.bar(dn_show, RL_388, width=bar_w, color=COL[0], edgecolor="none", zorder=3)
    f_R.bar(dn_show, RR_388, width=bar_w, color=COL[1], edgecolor="none", zorder=3)
    f_L.text(
        0.0,
        0.605,
        r"transmits ($\overline{\mathcal{T}}^L_{\rm tot}\!\simeq\!0.99$)",
        ha="center",
        va="center",
        fontsize=5.8,
        color="#666666",
        path_effects=halo,
        zorder=6,
    )
    f_R.annotate(
        "",
        xy=(1.72, 0.71),
        xytext=(0.025, 0.71),
        arrowprops=dict(
            arrowstyle="-|>", color=COL[1], lw=0.85, mutation_scale=6.2, shrinkA=0, shrinkB=0
        ),
        zorder=6,
    )
    f_R.text(
        0.86,
        0.765,
        r"$+2\hbar\omega$",
        ha="center",
        va="bottom",
        fontsize=6.3,
        color=COL[1],
        path_effects=halo,
        zorder=7,
    )

    # (g) n=2 reflection at E_in = 4.68 E_R (left reflects by -2 hbar*omega, right transmits)
    g_L.bar(dn_show, RL_468, width=bar_w, color=COL[0], edgecolor="none", zorder=3)
    g_R.bar(dn_show, RR_468, width=bar_w, color=COL[1], edgecolor="none", zorder=3)
    g_L.annotate(
        "",
        xy=(-1.72, 0.71),
        xytext=(-0.025, 0.71),
        arrowprops=dict(
            arrowstyle="-|>", color=COL[0], lw=0.85, mutation_scale=6.2, shrinkA=0, shrinkB=0
        ),
        zorder=6,
    )
    g_L.text(
        -0.86,
        0.765,
        r"$-2\hbar\omega$",
        ha="center",
        va="bottom",
        fontsize=6.3,
        color=COL[0],
        path_effects=halo,
        zorder=7,
    )
    g_R.text(
        0.0,
        0.605,
        r"transmits ($\overline{\mathcal{T}}^R_{\rm tot}\!\simeq\!1.00$)",
        ha="center",
        va="center",
        fontsize=5.8,
        color="#666666",
        path_effects=halo,
        zorder=6,
    )

    # Right-side row labels identifying Left vs Right incidence cleanly
    g_L.text(
        1.07,
        0.50,
        "Left\ninc.",
        transform=g_L.transAxes,
        ha="left",
        va="center",
        fontsize=6.9,
        color=COL[0],
        fontweight="bold",
    )
    g_R.text(
        1.07,
        0.50,
        "Right\ninc.",
        transform=g_R.transAxes,
        ha="left",
        va="center",
        fontsize=6.9,
        color=COL[1],
        fontweight="bold",
    )

    # Keep ticks above all data layers
    for ax in [a, b, c] + top_bars + bot_bars:
        ticks(ax, ax in [a, b, c])
        ax.xaxis.set_zorder(20)
        ax.yaxis.set_zorder(20)

    # Titles and panel labels
    a.set_title("Free resonances", fontsize=7.6, pad=6)
    b.set_title("Driven spectrum", fontsize=7.6, pad=6)
    c.set_title("Long-lattice smoothed transmittance", fontsize=7.6, pad=6)
    d_L.set_title(r"$E_{\rm in}=0.50E_R$", fontsize=7.2, pad=5)
    e_L.set_title(r"$E_{\rm in}=1.25E_R$", fontsize=7.2, pad=5)
    f_L.set_title(r"$E_{\rm in}=3.88E_R$", fontsize=7.2, pad=5)
    g_L.set_title(r"$E_{\rm in}=4.68E_R$", fontsize=7.2, pad=5)

    for ax, label, xoff in [
        (a, "(a)", -0.04),
        (b, "(b)", -0.04),
        (c, "(c)", -0.03),
        (d_L, "(d)", -0.04),
        (e_L, "(e)", -0.04),
        (f_L, "(f)", -0.04),
        (g_L, "(g)", -0.04),
    ]:
        ax.text(xoff, 1.05, label, transform=ax.transAxes, fontsize=8.5, va="bottom")

    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
