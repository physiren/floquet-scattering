"""Inward publication ticks shared by Figs. 3 through 6."""
from matplotlib.ticker import AutoMinorLocator


def ticks(ax, minor=True):
    ax.tick_params(which="major", direction="in", top=True, right=True, bottom=True, left=True)
    if minor:
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(
            which="minor",
            length=1.4,
            width=0.45,
            direction="in",
            top=True,
            right=True,
            bottom=True,
            left=True,
        )
