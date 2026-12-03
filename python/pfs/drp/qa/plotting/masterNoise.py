"""Figures of ``drpQa.py calib biasDark``: the noise candidate master biases and darks add.

- `plotAdded`: what the candidates and the masters in force add to an exposure, per detector.
- `plotShared`: the variance pairs of held-out dark frames share, against the prediction.
- `plotResiduals`: what is left of the held-out frames, as maps.
- `plotRegions`: the shared variance over a detector whose dark ISR fits per exposure.

DataFrames and arrays in, a `matplotlib.figure.Figure` out: no Butler, stack or task import.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

__all__ = ["plotAdded", "plotRegions", "plotResiduals", "plotShared"]

#: Colors: the candidates, the masters in force, the control, a prediction, a rule.
_CANDIDATE, _IN_FORCE, _CONTROL, _INK, _RULE = "#2a78d6", "#eb6834", "#8a8983", "#0b0b0b", "#c9c8c2"

_DIVERGING = LinearSegmentedColormap.from_list("masterNoiseDiverging", [_CANDIDATE, "#e9e8e2", _IN_FORCE])
_SEQUENTIAL = LinearSegmentedColormap.from_list("masterNoiseSequential", ["#eef3fa", _CANDIDATE, "#0d2f5c"])

#: How each way of reducing the held-out frames is named.
_NAMES = {
    "inForce": "Reduced with the masters in force",
    "candidate": "Reduced with the candidates",
    "control": "Control: one frame reduced each way",
}


def _bare(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", lw=0.6, color="#e6e5df")
    ax.set_axisbelow(True)


def plotAdded(added: pd.DataFrame, exposureTime: float) -> Figure:
    """Return what the masters add to an exposure, per detector.

    Parameters
    ----------
    added : `pandas.DataFrame`
        `pfs.drp.qa.comparison.calibMasters.addedTable`.
    exposureTime : `float`
        The exposure time (s).

    Returns
    -------
    `matplotlib.figure.Figure`
        One point per detector for the candidates and, where they were measured, the masters in
        force between held-out frames and by their variance planes: as a share of the
        exposure's own variance on sky-fiber traces where that is known, in e⁻² otherwise. The
        axis is logarithmic.
    """
    fig = Figure(figsize=(9.2, 4.4), layout="constrained")
    ax = fig.subplots()
    asShare = bool(len(added) and added["own"].notna().any())
    scale = 100 / added["own"] if asShare else 1.0
    x = np.arange(len(added))
    series = [
        ("inForceShared", _IN_FORCE, "o", "masters in force: between held-out dark frames"),
        ("inForcePlanes", _IN_FORCE, "^", "masters in force: by their variance planes"),
        ("added", _CANDIDATE, "s", "candidates"),
    ]
    for column, color, marker, label in series:
        values = added[column] * scale
        if values.notna().any():
            filled = column != "inForcePlanes"
            ax.scatter(
                x,
                values,
                s=64,
                marker=marker,
                facecolor=color if filled else "none",
                edgecolor="white" if filled else color,
                linewidth=1.2,
                zorder=3,
                label=label,
            )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xticks(x)
    ax.set_xticklabels(added["detector"])
    if asShare:
        ax.set_ylabel(
            f"variance added to a {exposureTime:g} s exposure\n(% of its own variance on sky-fiber traces)"
        )
    else:
        ax.set_ylabel(f"variance added to a {exposureTime:g} s exposure (e⁻² per pixel)")
    _bare(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False, fontsize=9)
    return fig


def plotShared(pairs: pd.DataFrame) -> Figure:
    """Return the variance pairs of held-out frames share, one panel per way of reducing them.

    Parameters
    ----------
    pairs : `pandas.DataFrame`
        `pfs.drp.qa.comparison.calibMasters.predictPairs`: ``config``, ``group``, ``detector``,
        ``covariance`` and ``predicted``.

    Returns
    -------
    `matplotlib.figure.Figure`
        Per panel and detector, each group of frames beside the others: a small point per pair,
        a large one for their mean, and a bar at the prediction. Each panel has its own scale,
        from its means and predictions; a pair outside it is drawn at the edge.
    """
    configs = [config for config in _NAMES if len(pairs) and (pairs["config"] == config).any()]
    fig = Figure(figsize=(4.7 * max(len(configs), 1), 4.6), layout="constrained")
    if not configs:
        return fig
    axes = np.atleast_1d(fig.subplots(1, len(configs)))
    detectors = sorted(set(pairs["detector"]), key=lambda name: ("brmn".index(name[0]), name[1:]))
    groups = list(dict.fromkeys(pairs["group"]))
    colors = [_CANDIDATE, _IN_FORCE, "#1baf7a", "#7a5cc4", _CONTROL]
    width = 0.7 / max(len(groups), 1)
    for ax, config in zip(axes, configs, strict=True):
        mine = pairs[pairs["config"] == config]
        means = mine.groupby(["group", "detector"])[["covariance", "predicted"]].mean()
        finite = means.to_numpy()[np.isfinite(means.to_numpy())]
        low = min(0.0, finite.min()) if len(finite) else 0.0
        high = max(finite.max(), 1e-3) if len(finite) else 1.0
        pad = 0.25 * (high - low)
        low, high = low - pad, high + pad
        for place, group in enumerate(groups):
            color = colors[place % len(colors)]
            for index, detector in enumerate(detectors):
                chosen = mine[(mine["group"] == group) & (mine["detector"] == detector)]
                if chosen.empty:
                    continue
                at = index + (place - (len(groups) - 1) / 2) * width
                values = np.clip(chosen["covariance"], low, high)
                ax.scatter(
                    np.full(len(values), at), values, s=10, color=color, alpha=0.4, linewidth=0, zorder=2
                )
                ax.scatter(
                    [at],
                    [chosen["covariance"].mean()],
                    s=52,
                    color=color,
                    edgecolor="white",
                    linewidth=1.1,
                    zorder=4,
                )
                predicted = chosen["predicted"].mean()
                ax.plot(
                    [at - width / 2.2, at + width / 2.2], [predicted, predicted], color=_INK, lw=1.6, zorder=3
                )
        ax.axhline(0, color=_RULE, lw=0.8, zorder=1)
        ax.set_title(_NAMES[config], loc="left", fontsize=10.5)
        ax.set_xticks(range(len(detectors)))
        ax.set_xticklabels(detectors)
        ax.set_ylim(low, high)
        _bare(ax)
    axes[0].set_ylabel("variance two dark frames share (e⁻² per pixel)")
    handles = [
        Line2D(
            [], [], marker="o", ls="", color=colors[place % len(colors)], markersize=7, label=f"{group}: mean"
        )
        for place, group in enumerate(groups)
    ]
    handles += [
        Line2D(
            [], [], marker="o", ls="", color=_CONTROL, alpha=0.5, markersize=4, label="one pair of frames"
        ),
        Line2D([], [], color=_INK, lw=1.6, label="predicted from the masters' noise"),
    ]
    fig.legend(
        handles=handles, loc="outside lower center", ncol=min(len(handles), 4), frameon=False, fontsize=9
    )
    return fig


def plotResiduals(
    maps: Mapping[tuple[str, str], np.ndarray], name: str, limit: float | None = None
) -> Figure:
    """Return what is left of the held-out frames reduced one way, as maps.

    Parameters
    ----------
    maps : mapping of (`str`, `str`) to `numpy.ndarray`
        The mean block-median map of the frames of each group and detector, by
        ``(group, detector)``.
    name : `str`
        How the masters the frames were reduced with are named.
    limit : `float`, optional
        The color scale runs from minus to plus this (e⁻); by default the 99th percentile of
        the maps' absolute values.

    Returns
    -------
    `matplotlib.figure.Figure`
        A row per detector and a column per group of frames, on one diverging scale about zero.
    """
    groups = list(dict.fromkeys(group for group, _ in maps))
    detectors = sorted({detector for _, detector in maps}, key=lambda each: ("brmn".index(each[0]), each[1:]))
    fig = Figure(
        figsize=(1.9 * max(len(groups), 1) + 2.2, 1.25 * max(len(detectors), 1) + 1.2), layout="constrained"
    )
    if not maps:
        return fig
    if limit is None:
        stacked = np.concatenate([np.abs(each[np.isfinite(each)]).ravel() for each in maps.values()])
        limit = float(np.percentile(stacked, 99)) if len(stacked) else 1.0
    axes = np.atleast_2d(fig.subplots(len(detectors), len(groups), squeeze=False))
    image = None
    for row, detector in enumerate(detectors):
        for column, group in enumerate(groups):
            ax = axes[row, column]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if (group, detector) in maps:
                image = ax.imshow(
                    maps[group, detector],
                    origin="lower",
                    cmap=_DIVERGING,
                    vmin=-limit,
                    vmax=limit,
                    interpolation="nearest",
                )
            if row == 0:
                ax.set_title(group, fontsize=9)
            if column == 0:
                ax.set_ylabel(detector, rotation=0, labelpad=14, fontsize=10)
    if image is not None:
        bar = fig.colorbar(image, ax=axes, shrink=0.6, aspect=30, pad=0.02)
        bar.set_label(
            f"left after bias and dark, reduced with the {name}\n(e⁻ per pixel; 32-pixel block medians)"
        )
    return fig


def plotRegions(regions: Mapping[tuple[str, str, str], np.ndarray]) -> Figure:
    """Return the variance held-out frames share over a detector, region by region.

    Parameters
    ----------
    regions : mapping of (`str`, `str`, `str`) to `numpy.ndarray`
        The mean shared variance over the pairs of a group in each region of the detector, by
        ``(detector, group, config)``: row 0 of an array is at y = 0.

    Returns
    -------
    `matplotlib.figure.Figure`
        A row per detector and group, a panel per way of reducing the frames, each with its
        own scale and the value written in every region.
    """
    rows = list(dict.fromkeys((detector, group) for detector, group, _ in regions))
    configs = [config for config in _NAMES if any(key[2] == config for key in regions)]
    fig = Figure(figsize=(4.6 * max(len(configs), 1), 4.1 * max(len(rows), 1)), layout="constrained")
    if not regions:
        return fig
    axes = np.atleast_2d(fig.subplots(len(rows), len(configs), squeeze=False))
    for place, (detector, group) in enumerate(rows):
        for column, config in enumerate(configs):
            ax = axes[place, column]
            ax.set_xticks([])
            ax.set_yticks([])
            grid = regions.get((detector, group, config))
            if grid is None:
                ax.set_axis_off()
                continue
            image = ax.imshow(grid, origin="lower", cmap=_SEQUENTIAL, interpolation="nearest")
            middle = (np.nanmin(grid) + np.nanmax(grid)) / 2
            for (yy, xx), value in np.ndenumerate(grid):
                if np.isfinite(value):
                    text = f"{value:.0f}" if abs(value) >= 10 else f"{value:.2f}"
                    ax.text(
                        xx,
                        yy,
                        text,
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if value > middle else _INK,
                    )
            ax.set_title(f"{detector}, {group}\n{_NAMES[config]}", loc="left", fontsize=10)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            bar = fig.colorbar(image, ax=ax, shrink=0.8, pad=0.02)
            bar.set_label("shared variance (e⁻² per pixel)")
    return fig
