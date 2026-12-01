"""The fiberProfiles figures draw from stored numbers and profile arrays (no Butler, no stack)."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from pfs.drp.qa.plotting.fiberProfiles import (
    plotProfileShapes,
    plotStatistics,
    plotStatisticsMosaic,
    plotWingExcess,
    statisticRanges,
)

#: Two statistics as the figures take them: an unsigned one and a signed one.
STATISTICS = {"wingFrac": ("share of the light in the wings", False), "centroid": ("center (px)", True)}


def rows(arm, excess=None, replaced=()):
    """Return per-fiber rows of one arm: ``excess`` by fiber, the rest near zero."""
    fiberId = np.arange(2000, 2040)
    return pd.DataFrame(
        {
            "arm": arm,
            "fiberId": fiberId,
            "wingExcess": [(excess or {}).get(int(ff), 0.0005) for ff in fiberId],
            "replaced": [int(ff) in replaced for ff in fiberId],
        }
    )


def offsets(ax, label):
    """Return the fiber numbers of the points drawn under a legend label."""
    for collection in ax.collections:
        if collection.get_label() == label:
            return sorted(int(x) for x, _ in collection.get_offsets())
    return []


def testOnePanelPerArmWithMeasuredAndCopiesApart():
    fibers = pd.concat([rows("r", {2009: 0.19, 2008: 0.06}, replaced=(2008,)), rows("n", {2009: 0.21})])
    fig = plotWingExcess(fibers)
    assert isinstance(fig, Figure) and len(fig.axes) == 2
    red, infrared = fig.axes
    assert red.get_title(loc="left") == "red: 1 measured and 1 copies over 0.01"
    assert offsets(red, "over the limit, measured") == [2009] and offsets(red, "over the limit, copy") == [
        2008
    ]
    assert offsets(infrared, "over the limit, measured") == [2009]
    # Negative control: a fiber under the limit is drawn as neither.
    assert 2010 not in offsets(red, "over the limit, measured") + offsets(red, "over the limit, copy")


def testTheCalibrationInForceIsDrawnAsRings():
    fibers, previous = rows("r", {2009: 0.19}), rows("r", {2020: 0.03})
    ax = plotWingExcess(fibers, previous, previousLabel="asis").axes[0]
    assert offsets(ax, "over the limit in asis") == [2020]
    assert offsets(plotWingExcess(fibers).axes[0], "over the limit in asis") == []


def testNoProfilesDrawsAnEmptyFigure():
    fig = plotWingExcess(pd.DataFrame(columns=["arm", "fiberId", "wingExcess", "replaced"]))
    assert isinstance(fig, Figure) and len(fig.axes) == 1


def swathTable(spectrograph=4, first=2000, nFibers=30, nSwaths=5, wing=None):
    """Return per-swath statistics of one detector; ``wing`` gives chosen fibers' wing fraction."""
    rng = np.random.default_rng(spectrograph)
    fiberId = np.repeat(np.arange(first, first + nFibers), nSwaths)
    table = pd.DataFrame(
        {
            "spectrograph": spectrograph,
            "fiberId": fiberId,
            "row": np.tile(np.linspace(200.0, 3800.0, nSwaths), nFibers),
            "wingFrac": 0.01 + 0.001 * rng.random(len(fiberId)),
            "centroid": 0.02 * rng.standard_normal(len(fiberId)) + 0.01,
        }
    )
    for fiber, value in (wing or {}).items():
        table.loc[table["fiberId"] == fiber, "wingFrac"] = value
    return table


def maps(fig, name):
    """Return the axes that map a statistic."""
    return [ax for ax in fig.axes if ax.get_gid() == f"map-{name}"]


def flaggedCount(ax):
    """Return how many fibers are marked at the edge of a map."""
    return sum(len(each.get_offsets()) for each in ax.collections if each.get_gid() == "flagged")


def testRangesLeaveTheTailsOutAndCenterASignedStatistic():
    table = swathTable(nFibers=300, wing={2010: 0.2})
    ranges = statisticRanges(table, STATISTICS)
    low, high = ranges["wingFrac"]
    assert 0.0095 < low < high < 0.2  # the one fiber at 0.2 is in the tail, not the range
    low, high = ranges["centroid"]
    assert low == -high and high > 0
    # Negative control: the same values read as unsigned are not centered on zero.
    low, high = statisticRanges(table, {"centroid": ("center", False)})["centroid"]
    assert low != -high
    assert statisticRanges(table.assign(wingFrac=np.nan), STATISTICS)["wingFrac"] == (0.0, 1.0)


def testStatisticsDrawAMapCellPerFiberAndSwath():
    table = swathTable(wing={2010: 0.2})
    fig = plotStatistics(table, statistics=STATISTICS, flagged=[2010, 2011, 999])
    assert isinstance(fig, Figure)
    (wingMap,), (centroidMap,) = maps(fig, "wingFrac"), maps(fig, "centroid")
    mesh = wingMap.collections[0]
    assert mesh.get_array().shape == (30, 5)
    # The fiber's own value is in its own row of cells: no neighbour is averaged into it.
    assert np.allclose(mesh.get_array()[10], 0.2) and mesh.get_array()[9].max() < 0.012
    # Only flagged fibers of this detector are marked.
    assert flaggedCount(wingMap) == 2 and flaggedCount(centroidMap) == 2
    assert flaggedCount(maps(plotStatistics(table, statistics=STATISTICS), "wingFrac")[0]) == 0


def testAGivenRangeIsTheOneDrawn():
    table = swathTable()
    fig = plotStatistics(table, statistics=STATISTICS, ranges={"wingFrac": (0.0, 0.5)})
    norm = maps(fig, "wingFrac")[0].collections[0].norm
    assert (norm.vmin, norm.vmax) == (0.0, 0.5)
    # Negative control: without it the range is the detector's own.
    own = maps(plotStatistics(table, statistics=STATISTICS), "wingFrac")[0].collections[0].norm
    assert own.vmax < 0.02


def testNoStatisticsDrawsAnEmptyFigure():
    fig = plotStatistics(pd.DataFrame(columns=["fiberId", "row"]), statistics=STATISTICS)
    assert isinstance(fig, Figure) and len(fig.axes) == 1
    empty = plotStatisticsMosaic(pd.DataFrame(columns=["spectrograph", "fiberId", "row"]), arm="r")
    assert isinstance(empty, Figure) and len(empty.axes) == 1


def testMosaicHasARowPerSpectrographOnOneRangePerStatistic():
    table = pd.concat([swathTable(3, first=1304), swathTable(4, wing={2010: 0.2})], ignore_index=True)
    fig = plotStatisticsMosaic(table, arm="r", statistics=STATISTICS, flagged=[2010])
    wingMaps = maps(fig, "wingFrac")
    assert len(wingMaps) == 2 and len(maps(fig, "centroid")) == 2
    norms = [(ax.collections[0].norm.vmin, ax.collections[0].norm.vmax) for ax in wingMaps]
    assert norms[0] == norms[1]
    # The flagged fiber is marked on its own spectrograph only.
    assert [flaggedCount(ax) for ax in wingMaps] == [0, 1]
    # The spectrographs' histograms are overlaid in the first panel of the column: one outline each.
    assert len(fig.axes[0].patches) == 2


def profileArrays(nFibers=30, nSwaths=4, bump=()):
    """Return profiles as ``iterProfiles`` yields them; ``bump`` fibers carry light in one wing."""
    index = np.linspace(-10, 10, 61)
    core = np.exp(-0.5 * (index / 1.3) ** 2)
    out = []
    for fiberId in range(2000, 2000 + nFibers):
        values = np.tile(core, (nSwaths, 1)) + 1e-3
        if fiberId in bump:
            values = values + 0.15 * np.exp(-0.5 * ((index - 6.5) / 1.3) ** 2)
        out.append((fiberId, index, np.linspace(200.0, 3800.0, nSwaths), values))
    return out


def testProfileShapesNameTheWorstAndDrawTheSampleSwathBySwath():
    profiles = profileArrays(bump=(2009,))
    fig = plotProfileShapes(
        profiles, sample=[2020, 2009, 2001, 5555], named={2009: "fiber 2009"}, flagged=[2009]
    )
    overlay = fig.subfigs[0].axes[0]
    named = [line for line in overlay.lines if line.get_gid() == "named-2009"]
    assert len(named) == 1 and named[0].get_label() == "fiber 2009"
    # The named profile carries the bump at +6.5 px; it is a fraction of the peak.
    y = named[0].get_ydata()
    assert np.isclose(np.nanmax(y), 1.0) and y[np.argmin(np.abs(named[0].get_xdata() - 6.5))] > 0.1
    # A panel per sampled fiber the detector holds, in order along the slit, one line per swath.
    panels = [ax for ax in fig.subfigs[1].axes if (ax.get_gid() or "").startswith("fiber-")]
    assert [ax.get_gid() for ax in panels] == ["fiber-2001", "fiber-2009", "fiber-2020"]
    assert all(sum(line.get_gid() == "swath" for line in ax.lines) == 4 for ax in panels)
    # Values at and below zero are on the axis: a log axis would have no place for them.
    assert overlay.get_yscale() == "symlog" and overlay.get_ylim()[0] < 0


def testProfileShapesWithoutProfilesOrSample():
    assert isinstance(plotProfileShapes([]), Figure)
    fig = plotProfileShapes(profileArrays(nFibers=3))
    assert len(fig.subfigs[1].axes) == 0
