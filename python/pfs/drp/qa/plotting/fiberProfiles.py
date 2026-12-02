"""Figures of a ``fiberProfiles`` calibration, drawn from stored numbers and profile arrays.

``plotWingExcess`` draws every fiber's wing excess (`pfs.drp.qa.metrics.fiberProfiles`) against its
fiber number, one panel per arm. Fibers are numbered along the slits, so a fault of a fiber shows as
a point standing above its neighbours, in the same place in each arm, and a calibration with none
is a flat line.

The other three draw what a person looks at before certifying a calibration:

- ``plotStatistics``: one detector, each per-swath statistic as a histogram and as a map with one cell
  per fiber and swath.
- ``plotStatisticsMosaic``: one arm, the same maps for its spectrographs side by side on one color
  scale per statistic, with the spectrographs' histograms overlaid.
- ``plotProfileShapes``: one detector, every fiber's mean profile overlaid, and the swaths of a sample
  of fibers.

``statisticRanges`` gives the range each statistic is drawn over, so that the detectors of an arm
share it.

DataFrames and arrays in, a `matplotlib.figure.Figure` out: no Butler, stack or task import.
"""

import textwrap
from collections.abc import Collection, Iterable, Mapping

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from pfs.drp.qa.metrics.fiberProfiles import STELLA_STATISTICS, WING_EXCESS_LIMIT

__all__ = [
    "plotProfileShapes",
    "plotStatistics",
    "plotStatisticsMosaic",
    "plotWingExcess",
    "statisticRanges",
]

#: Arms in the order of the panels, with their names.
_ARMS = {"b": "blue", "r": "red", "n": "near-infrared", "m": "medium-resolution red"}

#: Colours: the fibers under the limit, measured fibers over it, copies over it, the calibration in force.
_UNDER, _MEASURED, _COPY, _PREVIOUS = "#a9a8a1", "#2a78d6", "#eb6834", "#0b0b0b"

#: Fibers per spectrograph, for the rules between the slits.
_FIBERS_PER_SPECTROGRAPH = 651


def plotWingExcess(
    fibers: pd.DataFrame,
    previous: pd.DataFrame | None = None,
    *,
    limit: float = WING_EXCESS_LIMIT,
    title: str = "Wing light above the neighboring fibers",
    previousLabel: str = "in force",
) -> Figure:
    """Return each fiber's wing excess against its fiber number, one panel per arm.

    Parameters
    ----------
    fibers : `pandas.DataFrame`
        ``fiberProfilesQaFibers`` of the calibration: ``arm``, ``fiberId``, ``wingExcess`` and
        ``replaced``.
    previous : `pandas.DataFrame`, optional
        The same of the calibration in force: its fibers over the limit are drawn as open rings, so a
        fiber that was already over it is told from a new one.
    limit : `float`
        Wing excess above which a fiber is over the limit.
    title : `str`, optional
        The figure title.
    previousLabel : `str`, optional
        How the calibration in force is named in the legend.

    Returns
    -------
    `matplotlib.figure.Figure`
        A panel per arm the calibration holds, sharing both axes. Fibers under the limit are small
        gray points; over it, a measured profile is a filled circle and a copy a diamond. Every mark
        is named in the legend.
    """
    arms = [arm for arm in _ARMS if not fibers.empty and arm in set(fibers["arm"].astype(str))]
    fig = Figure(figsize=(12, 2.4 * max(len(arms), 1) + 1.0))
    if not arms:
        ax = fig.subplots()
        ax.set_title(title, loc="left")
        ax.text(0.5, 0.5, "no profiles", ha="center", va="center", transform=ax.transAxes)
        return fig
    axes = fig.subplots(len(arms), 1, sharex=True, sharey=True, squeeze=False)[:, 0]
    top = max(0.3, float(fibers["wingExcess"].max()) * 1.3)
    for ax, arm in zip(axes, arms, strict=True):
        sub = fibers[fibers["arm"].astype(str) == arm]
        over = sub["wingExcess"] > limit
        copy = sub["replaced"].astype(bool)
        ax.scatter(
            sub["fiberId"][~over],
            sub["wingExcess"][~over],
            s=5,
            color=_UNDER,
            linewidths=0,
            rasterized=True,
            label="under the limit",
        )
        if previous is not None and not previous.empty:
            old = previous[(previous["arm"].astype(str) == arm) & (previous["wingExcess"] > limit)]
            ax.scatter(
                old["fiberId"],
                old["wingExcess"],
                s=70,
                facecolors="none",
                edgecolors=_PREVIOUS,
                linewidths=0.9,
                zorder=2,
                label=f"over the limit in {previousLabel}",
            )
        ax.scatter(
            sub["fiberId"][over & ~copy],
            sub["wingExcess"][over & ~copy],
            s=30,
            color=_MEASURED,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
            label="over the limit, measured",
        )
        ax.scatter(
            sub["fiberId"][over & copy],
            sub["wingExcess"][over & copy],
            s=30,
            color=_COPY,
            marker="D",
            edgecolors="white",
            linewidths=0.8,
            zorder=4,
            label="over the limit, copy",
        )
        ax.axhline(limit, color="#52514e", linewidth=1)
        ax.set_yscale("symlog", linthresh=0.005, linscale=0.6)
        ax.set_ylim(-0.004, top)
        ticks = [tick for tick in (0, 0.01, 0.02, 0.05, 0.1, 0.2) if tick < top]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{tick:g}" for tick in ticks])
        ax.set_xlim(0, 4 * _FIBERS_PER_SPECTROGRAPH)
        for edge in range(1, 4):
            ax.axvline(edge * _FIBERS_PER_SPECTROGRAPH, color="#bdbcb5", linewidth=1.2)
        nMeasured, nCopy = int((over & ~copy).sum()), int((over & copy).sum())
        ax.set_title(
            f"{_ARMS[arm]}: {nMeasured} measured and {nCopy} copies over {limit:g}", loc="left", fontsize=10
        )
        ax.grid(True, color="#e8e7e2", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for number in range(1, 5):
        axes[0].text(
            (number - 0.5) * _FIBERS_PER_SPECTROGRAPH,
            top * 0.8,
            f"spectrograph {number}",
            ha="center",
            va="top",
            color="#8a8982",
            fontsize=9,
        )
    axes[len(axes) // 2].set_ylabel("wing fraction above the neighboring fibers")
    axes[-1].set_xlabel("fiber number, in order along the slits")
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig


#: Ink, secondary ink, rules, and the gray of a cell with no value.
_INK, _MUTED, _RULE, _NO_VALUE = "#0b0b0b", "#52514e", "#e8e7e2", "#c9c8c1"

#: Colors of named series, in order: the spectrographs of a mosaic, the named fibers of the profile shapes.
_SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")

#: A statistic that cannot be negative, light to dark; and one drawn about zero, with a neutral middle.
_SEQUENTIAL = LinearSegmentedColormap.from_list(
    "profileSequential", ["#f7fafe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
).with_extremes(bad=_NO_VALUE)
_DIVERGING = LinearSegmentedColormap.from_list(
    "profileDiverging", ["#104281", "#3987e5", "#b7d3f6", "#f0efec", "#f3b3ad", "#e34948", "#8f1f1f"]
).with_extremes(bad=_NO_VALUE)

#: Swaths of a sampled fiber, by detector row: dark at the bottom of the detector, light at the top.
_ROWS = LinearSegmentedColormap.from_list("profileRows", ["#0d366b", "#3987e5", "#1baf7a", "#eda100"])

#: Bins of a histogram, and the share of the values left outside the range at each end.
_BINS = 40
_TAIL = 0.005


def statisticRanges(
    swaths: pd.DataFrame, statistics: Mapping[str, tuple[str, bool]] = STELLA_STATISTICS, tail: float = _TAIL
) -> dict[str, tuple[float, float]]:
    """Return the range each statistic is drawn over.

    Parameters
    ----------
    swaths : `pandas.DataFrame`
        One row per fiber and swath, a column per statistic: of the detectors that are to share the
        ranges.
    statistics : mapping of `str` to (`str`, `bool`)
        Each statistic's description and whether it is signed.
    tail : `float`
        The share of the values left outside the range at each end.

    Returns
    -------
    `dict` [`str`, (`float`, `float`)]
        Lowest and highest value drawn, by statistic: the ``tail`` and ``1 - tail`` quantiles, made
        symmetric about zero for a signed statistic. ``(0, 1)`` for a statistic with no finite value.
    """
    ranges = {}
    for name, (_, signed) in statistics.items():
        values = swaths[name].to_numpy(dtype=float) if name in swaths else np.array([])
        values = values[np.isfinite(values)]
        if values.size == 0:
            ranges[name] = (0.0, 1.0)
            continue
        low, high = (float(q) for q in np.quantile(values, [tail, 1 - tail]))
        if signed:
            high = max(abs(low), abs(high))
            low = -high
        if high <= low:
            pad = abs(high) * 0.1 or 1.0
            low, high = low - pad, high + pad
        ranges[name] = (low, high)
    return ranges


def _colormap(signed: bool):
    return _DIVERGING if signed else _SEQUENTIAL


def _grid(swaths: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return a statistic as fibers (in order along the slit) by swaths (up the detector)."""
    return swaths.pivot_table(index="fiberId", columns="row", values=name, dropna=False, aggfunc="first")


def _drawMap(
    ax,
    swaths: pd.DataFrame,
    name: str,
    valueRange,
    signed: bool,
    flagged: Collection[int],
    fiberLabels: bool = True,
    rowLabels: bool = True,
):
    """Draw one statistic with a cell per fiber and swath; return whether any flagged fiber was marked."""
    grid = _grid(swaths, name)
    nFibers, nSwaths = grid.shape
    ax.set_gid(f"map-{name}")
    ax.pcolormesh(
        np.arange(nSwaths + 1),
        np.arange(nFibers + 1),
        np.ma.masked_invalid(grid.to_numpy(dtype=float)),
        cmap=_colormap(signed),
        norm=Normalize(*valueRange),
        rasterized=True,
    )
    ax.set_xlim(0, nSwaths)
    ax.set_ylim(0, nFibers)
    fiberTicks = np.linspace(0, nFibers - 1, min(nFibers, 5)).astype(int)
    ax.set_yticks(fiberTicks + 0.5)
    ax.set_yticklabels([str(int(grid.index[tick])) for tick in fiberTicks] if fiberLabels else [])
    swathTicks = np.linspace(0, nSwaths - 1, min(nSwaths, 4)).astype(int)
    ax.set_xticks(swathTicks + 0.5)
    ax.set_xticklabels([f"{grid.columns[tick]:.0f}" for tick in swathTicks] if rowLabels else [])
    ax.tick_params(labelsize=7, length=2)
    marked = [place + 0.5 for place, fiberId in enumerate(grid.index) if int(fiberId) in flagged]
    if marked:
        # Just outside the right edge, pointing at the fiber's row of cells.
        ax.scatter(
            np.full(len(marked), 1.025),
            marked,
            marker="<",
            s=14,
            color=_INK,
            linewidths=0,
            clip_on=False,
            transform=ax.get_yaxis_transform(),
            gid="flagged",
        )
    return bool(marked)


def _histogram(ax, values: np.ndarray, valueRange, **style):
    """Draw the values over the range, those outside it counted in the end bins; return (below, above)."""
    values = values[np.isfinite(values)]
    low, high = valueRange
    edges = np.linspace(low, high, _BINS + 1)
    counts, _ = np.histogram(np.clip(values, low, high), bins=edges)
    ax.stairs(counts, edges, **style)
    return int((values < low).sum()), int((values > high).sum())


def _outsideNote(below: int, above: int) -> str:
    """Return what the end bins of a histogram hold beyond the range, or nothing."""
    parts = [f"{below} below" if below else "", f"{above} above" if above else ""]
    parts = [part for part in parts if part]
    return f"end bins hold {' and '.join(parts)} the range" if parts else ""


def _flaggedLegend(fig: Figure, count: int, limit: float, **where):
    """Name the marker of the flagged fibers, once for the figure."""
    handle = fig.axes[0].scatter([], [], marker="<", s=22, color=_INK, linewidths=0)
    fig.legend(
        [handle],
        [f"fiber with wing light over {limit:g} above its neighbors ({count})"],
        frameon=False,
        fontsize=9,
        **where,
    )


def plotStatistics(
    swaths: pd.DataFrame,
    *,
    statistics: Mapping[str, tuple[str, bool]] = STELLA_STATISTICS,
    ranges: Mapping[str, tuple[float, float]] | None = None,
    flagged: Collection[int] = (),
    limit: float = WING_EXCESS_LIMIT,
    title: str = "fiberProfiles statistics",
) -> Figure:
    """Return each per-swath statistic of one detector as a histogram and a map.

    Parameters
    ----------
    swaths : `pandas.DataFrame`
        One row per fiber and swath of the detector: ``fiberId``, ``row`` (the detector row at the
        middle of the swath) and a column per statistic.
    statistics : mapping of `str` to (`str`, `bool`)
        The statistics to draw, in order: each one's description and whether it is signed.
    ranges : mapping of `str` to (`float`, `float`), optional
        The range each is drawn over (`statisticRanges`): give the arm's, so that its detectors are
        drawn alike. The detector's own when `None`.
    flagged : collection of `int`
        Fibers to mark at the edge of each map: those over the wing-excess limit.
    limit : `float`
        The limit the flagged fibers are over, for the legend.
    title : `str`
        The figure title.

    Returns
    -------
    `matplotlib.figure.Figure`
        Two statistics to a row. Each has a histogram of its swath values on a log count axis, with
        the median marked and the values outside the range counted in the end bins and said so; and
        a map with one cell per fiber (in order along the slit) and swath (up the detector), a gray
        cell where there is no value.
    """
    names = [name for name in statistics if name in swaths]
    ranges = dict(statisticRanges(swaths, statistics)) | dict(ranges or {})
    nRows = max((len(names) + 1) // 2, 1)
    fig = Figure(figsize=(17, 3.1 * nRows + 1.2))
    if not names or swaths.empty:
        ax = fig.subplots()
        ax.set_title(title, loc="left")
        ax.text(0.5, 0.5, "no statistics", ha="center", va="center", transform=ax.transAxes)
        return fig
    axes = fig.subplots(nRows, 4, squeeze=False, gridspec_kw={"width_ratios": [1, 1.25, 1, 1.25]})
    flagged = {int(fiberId) for fiberId in flagged}
    nMarked = len(flagged & {int(fiberId) for fiberId in swaths["fiberId"].unique()})
    for place, name in enumerate(names):
        description, signed = statistics[name]
        histAx, mapAx = axes[place // 2, 2 * (place % 2)], axes[place // 2, 2 * (place % 2) + 1]
        values = swaths[name].to_numpy(dtype=float)
        below, above = _histogram(histAx, values, ranges[name], fill=True, color="#a9a8a1")
        median = float(np.nanmedian(values)) if np.isfinite(values).any() else float("nan")
        histAx.axvline(median, color=_INK, linewidth=1.2, label=f"median {median:.4g}")
        histAx.set_yscale("log")
        histAx.set_xlabel(_outsideNote(below, above) or name, fontsize=8)
        histAx.xaxis.set_major_locator(MaxNLocator(5))
        histAx.set_ylabel("swaths", fontsize=8)
        histAx.tick_params(labelsize=7)
        histAx.legend(frameon=False, fontsize=8, loc="upper right")
        histAx.set_title(f"{name}: {description}", loc="left", fontsize=10, fontweight="bold")
        for side in ("top", "right"):
            histAx.spines[side].set_visible(False)
        _drawMap(mapAx, swaths, name, ranges[name], signed, flagged)
        mapAx.set_xlabel("detector row of the swath", fontsize=8)
        mapAx.set_ylabel("fiber, along the slit", fontsize=8)
        bar = fig.colorbar(
            ScalarMappable(Normalize(*ranges[name]), _colormap(signed)), ax=mapAx, extend="both", pad=0.06
        )
        bar.ax.tick_params(labelsize=7)
        bar.set_label(name, fontsize=8)
    for ax in axes.flatten()[2 * len(names) :]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    if nMarked:
        _flaggedLegend(fig, nMarked, limit, loc="upper right", bbox_to_anchor=(0.995, 0.995))
    return fig


def plotStatisticsMosaic(
    swaths: pd.DataFrame,
    *,
    arm: str,
    statistics: Mapping[str, tuple[str, bool]] = STELLA_STATISTICS,
    flagged: Collection[int] = (),
    limit: float = WING_EXCESS_LIMIT,
    title: str | None = None,
) -> Figure:
    """Return the statistics of an arm's spectrographs side by side: a statistic per column.

    Parameters
    ----------
    swaths : `pandas.DataFrame`
        One row per fiber and swath of the arm's detectors: ``spectrograph``, ``fiberId``, ``row``
        and a column per statistic.
    arm : `str`
        The arm, for the detector names.
    statistics : mapping of `str` to (`str`, `bool`)
        The statistics, in the order of the columns: each one's description and whether it is signed.
    flagged : collection of `int`
        Fibers to mark at the edge of each map: those over the wing-excess limit.
    limit : `float`
        The limit the flagged fibers are over, for the legend.
    title : `str`, optional
        The figure title.

    Returns
    -------
    `matplotlib.figure.Figure`
        A column per statistic. The top row overlays the spectrographs' histograms; below it each
        spectrograph has a row of maps, a cell per fiber and swath. Every panel of a column is drawn
        over the same range, with one color bar under the column.
    """
    names = [name for name in statistics if name in swaths]
    spectrographs = sorted(int(each) for each in swaths["spectrograph"].unique()) if len(swaths) else []
    title = title or f"fiberProfiles statistics, arm {arm}"
    fig = Figure(
        figsize=(2.75 * max(len(names), 1) + 1.2, 2.3 * (len(spectrographs) + 1) + 1.6), layout="constrained"
    )
    if not names or not spectrographs:
        ax = fig.subplots()
        ax.set_title(title, loc="left")
        ax.text(0.5, 0.5, "no statistics", ha="center", va="center", transform=ax.transAxes)
        return fig
    ranges = statisticRanges(swaths, statistics)
    axes = fig.subplots(len(spectrographs) + 1, len(names), squeeze=False)
    flagged = {int(fiberId) for fiberId in flagged}
    nMarked = len(flagged & {int(fiberId) for fiberId in swaths["fiberId"].unique()})
    bySpectrograph = {number: swaths[swaths["spectrograph"] == number] for number in spectrographs}
    outside = False
    for column, name in enumerate(names):
        description, signed = statistics[name]
        histAx = axes[0, column]
        below = above = 0
        for number, color in zip(spectrographs, _SERIES, strict=False):
            values = bySpectrograph[number][name].to_numpy(dtype=float)
            under, over = _histogram(histAx, values, ranges[name], color=color, linewidth=1.3)
            below, above = below + under, above + over
        histAx.set_yscale("log")
        histAx.set_title(
            f"{name}\n{textwrap.fill(description, 30)}", loc="left", fontsize=8.5, fontweight="bold"
        )
        outside = outside or bool(below or above)
        histAx.xaxis.set_major_locator(MaxNLocator(4))
        histAx.tick_params(labelsize=7)
        for side in ("top", "right"):
            histAx.spines[side].set_visible(False)
        for row, number in enumerate(spectrographs, start=1):
            mapAx = axes[row, column]
            last = row == len(spectrographs)
            _drawMap(mapAx, bySpectrograph[number], name, ranges[name], signed, flagged, column == 0, last)
            if last:
                mapAx.set_xlabel("detector row of the swath", fontsize=7)
        bar = fig.colorbar(
            ScalarMappable(Normalize(*ranges[name]), _colormap(signed)),
            ax=list(axes[1:, column]),
            orientation="horizontal",
            extend="both",
            fraction=0.035,
            pad=0.02,
        )
        bar.locator = MaxNLocator(4)
        bar.update_ticks()
        bar.ax.tick_params(labelsize=7)
        bar.set_label(name, fontsize=8)
    axes[0, 0].set_ylabel("swaths", fontsize=8)
    for row, number in enumerate(spectrographs, start=1):
        axes[row, 0].set_ylabel(f"{arm}{number}\nfiber, along the slit", fontsize=9)
    handles = [
        fig.axes[0].plot([], [], color=color, linewidth=1.6)[0] for color in _SERIES[: len(spectrographs)]
    ]
    fig.legend(
        handles,
        [f"{arm}{number}" for number in spectrographs],
        title="histograms" + (", the values outside a range counted in its end bins" if outside else ""),
        title_fontsize=9,
        loc="outside upper right",
        ncol=len(spectrographs),
        frameon=False,
        fontsize=9,
    )
    if nMarked:
        _flaggedLegend(fig, nMarked, limit, loc="outside lower right")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    return fig


def plotProfileShapes(
    profiles: Iterable[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    *,
    sample: Collection[int] = (),
    named: Mapping[int, str] | None = None,
    flagged: Collection[int] = (),
    limit: float = WING_EXCESS_LIMIT,
    title: str = "fiberProfiles shapes",
) -> Figure:
    """Return the profile shapes of one detector: every fiber overlaid, and a sample swath by swath.

    Parameters
    ----------
    profiles : iterable of (`int`, array, array, array)
        Each fiber's ``fiberId``, sample offsets from the trace center in pixels, swath rows and
        profile values of shape (nSwath, nSample), as `pfs.drp.qa.metrics.fiberProfiles.iterProfiles`
        yields them.
    sample : collection of `int`
        Fibers drawn swath by swath, a panel each, in order along the slit.
    named : mapping of `int` to `str`, optional
        Fibers drawn in color over the others, with the legend label of each.
    flagged : collection of `int`
        Fibers over the wing-excess limit: marked in the sample's panels.
    limit : `float`
        The limit the flagged fibers are over, for the legend.
    title : `str`
        The figure title.

    Returns
    -------
    `matplotlib.figure.Figure`
        Left: every fiber's profile, the mean of its swaths as a fraction of its peak, in gray, with
        their median and the named fibers. Right: a panel per sampled fiber, one line per swath,
        colored by the swath's detector row. The value axis is linear within 0.001 of zero and
        logarithmic beyond, so that a profile at or below zero is drawn.
    """
    named = dict(named or {})
    flagged = {int(fiberId) for fiberId in flagged}
    byFiber = {int(fiberId): (index, rows, values) for fiberId, index, rows, values in profiles}
    fig = Figure(figsize=(18, 8.6))
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.25])
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    ax = left.subplots()
    left.subplots_adjust(top=0.9, bottom=0.27, left=0.11, right=0.98)
    if not byFiber:
        ax.text(0.5, 0.5, "no profiles", ha="center", va="center", transform=ax.transAxes)
        return fig

    def scaled(values):
        """Return profiles as a fraction of their peak; a profile with no positive peak is all NaN."""
        values = np.ma.filled(np.ma.masked_invalid(np.ma.atleast_2d(values)).astype(float), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            peak = np.nanmax(np.where(np.isfinite(values), values, -np.inf), axis=1, keepdims=True)
            return np.where(peak > 0, values / peak, np.nan)

    def mean(values):
        with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as quiet:
            quiet.filter(RuntimeWarning)
            return scaled(
                np.nanmean(np.ma.filled(np.ma.masked_invalid(values).astype(float), np.nan), axis=0)
            )[0]

    span = (-3e-3, 1.5)
    index = next(iter(byFiber.values()))[0]
    others = [fiberId for fiberId in byFiber if fiberId not in named]
    stack = [mean(byFiber[fiberId][2]) for fiberId in others if len(byFiber[fiberId][0]) == len(index)]
    if stack:
        ax.plot(index, np.array(stack).T, color="#a9a8a1", linewidth=0.4, alpha=0.35, rasterized=True)
        ax.plot([], [], color="#a9a8a1", linewidth=1, label=f"{len(stack)} other fibers")
        with np.testing.suppress_warnings() as quiet:
            quiet.filter(RuntimeWarning)
            ax.plot(index, np.nanmedian(stack, axis=0), color=_INK, linewidth=1.7, label="their median")
    for (fiberId, label), color in zip(named.items(), _SERIES, strict=False):
        if fiberId in byFiber:
            ax.plot(
                byFiber[fiberId][0],
                mean(byFiber[fiberId][2]),
                color=color,
                linewidth=1.5,
                label=label,
                gid=f"named-{fiberId}",
            )
    ax.axhline(0, color=_MUTED, linewidth=0.8)
    ax.set_yscale("symlog", linthresh=1e-3, linscale=0.6)
    ax.set_ylim(*span)
    ax.set_xlim(index[0], index[-1])
    ax.set_xlabel("offset from the trace center (px)")
    ax.set_ylabel("profile, as a fraction of its peak (mean of the fiber's swaths)")
    ax.set_title("Every fiber", loc="left", fontsize=10)
    ax.grid(True, color=_RULE, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    chosen = sorted(int(fiberId) for fiberId in sample if int(fiberId) in byFiber)
    if not chosen:
        return fig
    nCols = int(np.ceil(np.sqrt(len(chosen))))
    nRows = int(np.ceil(len(chosen) / nCols))
    panels = right.subplots(nRows, nCols, sharex=True, sharey=True, squeeze=False)
    right.subplots_adjust(top=0.9, bottom=0.17, left=0.07, right=0.98, hspace=0.12, wspace=0.05)
    allRows = np.concatenate([byFiber[fiberId][1] for fiberId in chosen])
    norm = Normalize(float(allRows.min()), float(max(allRows.max(), allRows.min() + 1)))
    for panel, fiberId in zip(panels.flatten(), chosen, strict=False):
        offsets, rows, values = byFiber[fiberId]
        for row, line in zip(rows, scaled(values), strict=True):
            panel.plot(offsets, line, color=_ROWS(norm(row)), linewidth=0.7, gid="swath")
        panel.set_gid(f"fiber-{fiberId}")
        panel.axhline(0, color=_MUTED, linewidth=0.5)
        panel.text(
            0.04,
            0.95,
            f"{fiberId} \u25c0" if fiberId in flagged else str(fiberId),
            fontsize=8,
            fontweight="bold" if fiberId in flagged else "normal",
            ha="left",
            va="top",
            transform=panel.transAxes,
        )
        panel.set_yscale("symlog", linthresh=1e-3, linscale=0.6)
        panel.set_ylim(*span)
        panel.set_yticks([0, 1e-2, 1])
        panel.tick_params(labelsize=6.5, length=2)
    for panel in panels.flatten()[len(chosen) :]:
        panel.axis("off")
    bar = right.colorbar(
        ScalarMappable(norm, _ROWS),
        ax=list(panels.flatten()),
        orientation="horizontal",
        fraction=0.03,
        pad=0.07,
    )
    bar.set_label("detector row of the swath (one line per swath)", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    note = f"; \u25c0 wing light over {limit:g} above its neighbors" if flagged & set(chosen) else ""
    right.suptitle(
        f"{len(chosen)} fibers swath by swath, in order along the slit{note}", x=0.07, ha="left", fontsize=10
    )
    return fig
