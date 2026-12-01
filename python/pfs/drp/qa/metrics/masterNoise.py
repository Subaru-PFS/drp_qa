"""Noise that a master bias and dark add to every exposure they are subtracted from.

A master is subtracted from every exposure of its validity range, so its noise is the same in
each of them and does not average down when they are coadded. The reference (rule R1 of
``docs/qa-principles.md``) is the exposure's own variance on sky-fiber traces: the noise a master
adds matters as a share of that.

Stack-free: the task hands over images and boolean planes of usable pixels.

- `halfDifferenceNoise`: a master's noise from two half-masters, each built from half of its
  input frames. The variance plane is not used: it states the read noise over the number of
  frames, and holds neither the noise of a bias subtracted from every dark frame nor noise
  correlated between pixels.
- `sharedVariance`: the variance two reduced frames have in common, from the covariance of their
  adjacent-pixel differences. Two frames that are not inputs to a master share nothing but the
  masters subtracted from both.
- `addedVariance`: what a bias and a dark built with that bias add to an exposure, given each
  one's noise. The bias enters twice with opposite signs, once directly and once through the
  dark, so its noise cancels when the exposure is as long as the dark frames and is amplified
  when the dark frames are shorter. `sharedMasterVariance` is the same between two exposures
  of different lengths.
- `halfMasterNoise`: a master's four halves (alternate frames, and early against late) in one
  row: noise only, and noise with any change over the time its frames were taken.
- `highPass`, `frameVariance`, `pairCovariance`: the pieces of `sharedVariance`, for a set of
  frames whose pairs are all measured: the covariance of a pair with its bootstrap interval
  over regions of the detector, and the map of those regions.
- `residualFlatness`: what is left in a dark frame reduced with the masters: its level and
  the spread of its block medians.
- `traceVariance`: the variance plane on a set of fiber traces: the reference.

Where the dark's amplitude is fitted to each exposure (ISR does so on r3, whose glow changes
from night to night), the exposure time in these formulas is the time the dark was scaled to,
not the exposure's own.
"""

import warnings
from collections.abc import Mapping

import numpy as np

__all__ = [
    "BLOCK_SIDES",
    "BLOCK_SIZE",
    "HALF_PAIRS",
    "REGION_GRID",
    "addedVariance",
    "blockMedian",
    "frameVariance",
    "halfDifferenceNoise",
    "halfMasterNoise",
    "highPass",
    "pairCovariance",
    "residualFlatness",
    "robustSigma",
    "sharedAcrossMasters",
    "sharedMasterVariance",
    "sharedVariance",
    "traceVariance",
]

#: Side (pixels) of the blocks whose median is removed from pixel differences before they are
#: multiplied, so that a smooth residual two frames have in common (a glow the dark did not
#: match) is not counted as noise.
BLOCK_SIZE = 32

#: Sides (pixels) of the blocks a half-master difference is averaged over.
BLOCK_SIDES = (1, 4, 16, 64)

#: The pairs of half-masters: ``AB`` is alternate frames in time order, which holds noise only;
#: ``EL`` is the first half in time against the second, which also holds any change with time.
HALF_PAIRS = {"AB": ("A", "B"), "EL": ("early", "late")}

#: The detector is cut into this many regions a side for the bootstrap of a covariance and
#: for its map.
REGION_GRID = 8


def robustSigma(values: np.ndarray) -> float:
    """Return the standard deviation estimated from the interquartile range, ignoring NaN.

    Parameters
    ----------
    values : `numpy.ndarray` [`float`]
        The values.

    Returns
    -------
    sigma : `float`
        0.741 times the interquartile range: the standard deviation of a normal distribution.
    """
    q25, q75 = np.nanpercentile(values, [25, 75])
    return float(0.741 * (q75 - q25))


def _blockMean(image: np.ndarray, side: int) -> np.ndarray:
    """Return the means of ``side`` x ``side`` blocks of ``image``, ignoring NaN."""
    if side == 1:
        return image
    height, width = (image.shape[0] // side) * side, (image.shape[1] // side) * side
    blocks = image[:height, :width].reshape(height // side, side, width // side, side)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # a block with no usable pixel
        return np.nanmean(blocks, axis=(1, 3))


def halfDifferenceNoise(
    halfA: np.ndarray, halfB: np.ndarray, good: np.ndarray, blockSides: tuple[int, ...] = (1,)
) -> dict[int, float]:
    """Return the noise of a master from two half-masters.

    Each half is built from half of the master's input frames, so each has twice the master's
    variance and their difference four times: the master's noise is the scatter of the
    difference divided by 2.

    Parameters
    ----------
    halfA, halfB : `numpy.ndarray` [`float`], shape ``(height, width)``
        The two half-masters, in the units the noise is wanted in.
    good : `numpy.ndarray` [`bool`], shape ``(height, width)``
        The pixels to use.
    blockSides : `tuple` [`int`], optional
        Sides (pixels) of the blocks over which the difference is averaged before its scatter
        is taken. White noise falls as one over the side; noise correlated between pixels
        falls more slowly.

    Returns
    -------
    noise : `dict` [`int`, `float`]
        The master's noise per block side: for side 1, per pixel.
    """
    difference = _clippedDifference(halfA, halfB, good)
    return {side: robustSigma(_blockMean(difference, side)) / 2 for side in blockSides}


def _clippedDifference(halfA: np.ndarray, halfB: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Return ``halfA - halfB`` with unusable pixels and those beyond 5 sigma of the median as NaN."""
    difference = np.where(good, np.asarray(halfA, dtype=np.float64) - halfB, np.nan)
    sigma = robustSigma(difference)
    difference[np.abs(difference - np.nanmedian(difference)) > 5 * sigma] = np.nan
    return difference


def blockMedian(image: np.ndarray, side: int = BLOCK_SIZE) -> np.ndarray:
    """Return the medians of ``side`` x ``side`` blocks of ``image``, ignoring NaN.

    Parameters
    ----------
    image : `numpy.ndarray` [`float`], shape ``(height, width)``
        The image, NaN where it is not to be used.
    side : `int`, optional
        Side of the blocks (pixels). Rows and columns beyond the last whole block are dropped.

    Returns
    -------
    medians : `numpy.ndarray` [`float`], shape ``(height // side, width // side)``
        NaN for a block with no usable pixel.
    """
    height, width = (image.shape[0] // side) * side, (image.shape[1] // side) * side
    blocks = image[:height, :width].reshape(height // side, side, width // side, side)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # a block with no usable pixel
        return np.nanmedian(blocks.swapaxes(1, 2).reshape(height // side, width // side, -1), axis=2)


def halfMasterNoise(
    halves: Mapping[str, tuple[np.ndarray, np.ndarray]],
    candidate: tuple[np.ndarray, np.ndarray] | None = None,
    blockSides: tuple[int, ...] = BLOCK_SIDES,
    frames: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Return a master's noise from its four half-masters, as one row.

    Parameters
    ----------
    halves : mapping [`str`, (`numpy.ndarray`, `numpy.ndarray`)]
        The image and usable pixels of each half: ``A`` and ``B`` (alternate input frames in
        time order) and ``early`` and ``late`` (the first and second half in time).
    candidate : (`numpy.ndarray`, `numpy.ndarray`), optional
        The image and usable pixels of the master the halves were built to describe. With it,
        the row says whether the halves reproduce it.
    blockSides : `tuple` [`int`], optional
        Sides of the blocks the differences are averaged over.
    frames : mapping [`str`, `int`], optional
        The number of frames in ``A`` and in ``B``. A master of an odd number of frames has
        halves of unequal size, and is their mean weighted by it; without the numbers the two
        count the same.

    Returns
    -------
    row : `dict` [`str`, `float`]
        For each pair of `HALF_PAIRS` (``AB``, ``EL``): ``sigma<pair><side>``, the master's
        noise per block side (`halfDifferenceNoise`), and ``median<pair>``, the median of the
        difference. With ``candidate``: ``rebuiltMedian`` and ``rebuiltSigma``, the median and
        scatter of the mean of ``A`` and ``B`` less the candidate, which are zero when the
        halves were built from the candidate's own frames in the candidate's own way.
    """
    row: dict[str, float] = {}
    candidateGood = True if candidate is None else candidate[1]
    for name, (first, second) in HALF_PAIRS.items():
        good = halves[first][1] & halves[second][1] & candidateGood
        difference = _clippedDifference(halves[first][0], halves[second][0], good)
        row[f"median{name}"] = float(np.nanmedian(difference))
        for side in blockSides:
            row[f"sigma{name}{side}"] = robustSigma(_blockMean(difference, side)) / 2
    if candidate is not None:
        good = halves["A"][1] & halves["B"][1] & candidate[1]
        weightA, weightB = (frames["A"], frames["B"]) if frames else (1, 1)
        mean = (weightA * np.asarray(halves["A"][0], dtype=np.float64) + weightB * halves["B"][0]) / (
            weightA + weightB
        )
        rebuilt = np.where(good, mean - candidate[0], np.nan)
        row["rebuiltMedian"] = float(np.nanmedian(rebuilt))
        row["rebuiltSigma"] = robustSigma(rebuilt)
    return row


def highPass(
    image: np.ndarray, good: np.ndarray, blockSize: int = BLOCK_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Return adjacent-pixel differences along rows, less their block median, and which are usable.

    Parameters
    ----------
    image : `numpy.ndarray` [`float`], shape ``(height, width)``
        A reduced frame.
    good : `numpy.ndarray` [`bool`], shape ``(height, width)``
        Its usable pixels.
    blockSize : `int`, optional
        Side (pixels) of the blocks whose median difference is removed.

    Returns
    -------
    difference : `numpy.ndarray` [`float`]
        The differences, cut to whole blocks: one column narrower than the image at most.
    usable : `numpy.ndarray` [`bool`]
        Those between two usable pixels and within 5 sigma.
    """
    difference = image[:, 1:] - image[:, :-1]
    usable = good[:, 1:] & good[:, :-1]
    height = (difference.shape[0] // blockSize) * blockSize
    width = (difference.shape[1] // blockSize) * blockSize
    difference, usable = difference[:height, :width].copy(), usable[:height, :width].copy()
    local = blockMedian(np.where(usable, difference, np.nan), blockSize)
    difference -= np.repeat(np.repeat(np.nan_to_num(local), blockSize, axis=0), blockSize, axis=1)
    usable &= np.abs(difference) < 5 * robustSigma(difference[usable])
    return difference, usable


def sharedVariance(
    image1: np.ndarray,
    image2: np.ndarray,
    good1: np.ndarray,
    good2: np.ndarray,
    blockSize: int = BLOCK_SIZE,
) -> float:
    """Return the per-pixel variance two frames have in common.

    The difference of two adjacent pixels has twice the variance of white noise in one, so the
    mean product of the two frames' differences, halved, is the variance of the noise they
    share. Anything smooth cancels in the differences, and a block median is removed as well.

    Parameters
    ----------
    image1, image2 : `numpy.ndarray` [`float`], shape ``(height, width)``
        Two reduced frames.
    good1, good2 : `numpy.ndarray` [`bool`], shape ``(height, width)``
        The usable pixels of each (unmasked, so free of cosmic rays).
    blockSize : `int`, optional
        Side (pixels) of the blocks whose median difference is removed.

    Returns
    -------
    variance : `float`
        The shared variance, in the square of the images' units. Negative values are noise
        about zero: two frames with nothing in common give zero on average.
    """
    difference1, usable1 = highPass(image1, good1, blockSize)
    difference2, usable2 = highPass(image2, good2, blockSize)
    both = usable1 & usable2
    return float((difference1[both] * difference2[both]).mean() / 2)


def frameVariance(difference: np.ndarray, usable: np.ndarray) -> float:
    """Return a frame's own per-pixel variance from its `highPass` differences.

    The difference of two adjacent pixels has twice the variance of one.
    """
    return float((difference[usable] ** 2).mean() / 2)


def _regionMeans(values: np.ndarray, usable: np.ndarray, grid: int, minPixels: int) -> np.ndarray:
    """Return the mean of ``values`` where ``usable`` in each of ``grid`` x ``grid`` regions."""
    height, width = values.shape
    yEdges = np.linspace(0, height, grid + 1).astype(int)
    xEdges = np.linspace(0, width, grid + 1).astype(int)
    means = np.full((grid, grid), np.nan)
    for ii in range(grid):
        for jj in range(grid):
            region = (slice(yEdges[ii], yEdges[ii + 1]), slice(xEdges[jj], xEdges[jj + 1]))
            if usable[region].sum() >= minPixels:
                means[ii, jj] = values[region][usable[region]].mean()
    return means


def pairCovariance(
    difference1: np.ndarray,
    usable1: np.ndarray,
    difference2: np.ndarray,
    usable2: np.ndarray,
    grid: int = REGION_GRID,
    nBootstrap: int = 1000,
    seed: int = 12345,
    minPixels: int = 1000,
) -> dict:
    """Return the variance two frames share, with its interval and its map over the detector.

    Parameters
    ----------
    difference1, usable1, difference2, usable2 : `numpy.ndarray`
        Each frame's `highPass` differences and which are usable.
    grid : `int`, optional
        The detector is cut into ``grid`` x ``grid`` regions.
    nBootstrap : `int`, optional
        Resamplings of the regions for the interval.
    seed : `int`, optional
        Seed of the resampling.
    minPixels : `int`, optional
        A region with fewer usable pixels is left out.

    Returns
    -------
    result : `dict`
        ``covariance`` (as `sharedVariance`), ``low`` and ``high`` (the 16th and 84th
        percentiles of the mean over resampled regions), ``nPixels``, and ``regions``, the
        shared variance in each region (`numpy.ndarray`, ``(grid, grid)``, row 0 at y = 0).
    """
    both = usable1 & usable2
    product = difference1 * difference2 / 2
    regions = _regionMeans(product, both, grid, minPixels)
    finite = regions[np.isfinite(regions)]
    low = high = float("nan")
    if len(finite):
        rng = np.random.default_rng(seed)
        means = rng.choice(finite, size=(nBootstrap, len(finite))).mean(axis=1)
        low, high = (float(value) for value in np.percentile(means, [16, 84]))
    return {
        "covariance": float(product[both].mean()) if both.any() else float("nan"),
        "low": low,
        "high": high,
        "nPixels": int(both.sum()),
        "regions": regions,
    }


def residualFlatness(image: np.ndarray, good: np.ndarray, blockSize: int = BLOCK_SIZE) -> dict:
    """Return what is left in a dark frame after the masters were subtracted.

    Parameters
    ----------
    image : `numpy.ndarray` [`float`], shape ``(height, width)``
        The reduced dark frame.
    good : `numpy.ndarray` [`bool`], shape ``(height, width)``
        Its usable pixels.
    blockSize : `int`, optional
        Side (pixels) of the blocks whose medians make the map.

    Returns
    -------
    result : `dict`
        ``level`` (the median of the usable pixels), ``blockSigma`` (the scatter of the block
        medians: zero for a flat residual, but for the frame's own noise over the block),
        ``blockLow`` and ``blockHigh`` (their 1st and 99th percentiles) and ``map``, the block
        medians.
    """
    medians = blockMedian(np.where(good, image, np.nan), blockSize)
    low, high = np.nanpercentile(medians, [1, 99])
    return {
        "level": float(np.median(image[good])),
        "blockSigma": robustSigma(medians),
        "blockLow": float(low),
        "blockHigh": float(high),
        "map": medians,
    }


def traceVariance(
    variance: np.ndarray, good: np.ndarray, xCenters: np.ndarray, halfWidth: int = 2
) -> dict[str, float]:
    """Return the quantiles of a variance plane on fiber traces.

    Parameters
    ----------
    variance : `numpy.ndarray` [`float`], shape ``(height, width)``
        The exposure's variance plane.
    good : `numpy.ndarray` [`bool`], shape ``(height, width)``
        Its usable pixels.
    xCenters : `numpy.ndarray` [`float`], shape ``(nFibers, height)``
        The trace center of each fiber in every row.
    halfWidth : `int`, optional
        Pixels either side of the center that count as on the trace.

    Returns
    -------
    result : `dict` [`str`, `float`]
        ``nPixels``, and ``var05``, ``var25``, ``var50``, ``var75``, ``var95``: NaN with no
        usable pixel on a trace.
    """
    height, width = variance.shape
    rows = np.arange(height)
    onTrace = np.zeros(variance.shape, dtype=bool)
    for centers in np.atleast_2d(xCenters):
        finite = np.isfinite(centers)
        column = np.rint(np.where(finite, centers, -1)).astype(int)
        for offset in range(-halfWidth, halfWidth + 1):
            x = column + offset
            inside = finite & (x >= 0) & (x < width)
            onTrace[rows[inside], x[inside]] = True
    select = onTrace & good & np.isfinite(variance)
    result = {"nPixels": int(select.sum())}
    names = ("var05", "var25", "var50", "var75", "var95")
    values = np.percentile(variance[select], [5, 25, 50, 75, 95]) if select.any() else [np.nan] * 5
    result.update({name: float(value) for name, value in zip(names, values, strict=True)})
    return result


def sharedMasterVariance(
    biasVariance: float,
    darkVariance: float,
    time1: float,
    time2: float,
    darkFrameTime: float,
    darkBiasVariance: float | None = None,
) -> float:
    """Return the variance a master bias and dark put in common into two exposures.

    The dark is the mean of its frames less a bias, per second: ``(frames - bias) / T``. An
    exposure whose dark is scaled to a time ``t`` has ``bias + t * dark`` subtracted. With the
    dark built with the same bias, that is ``(1 - t/T) * bias + (t/T) * frames``, and two
    exposures share ``(1 - t1/T) * (1 - t2/T)`` of the bias's variance and ``t1 * t2 / T**2``
    of the frames'. With the dark built with another bias, nothing cancels: the exposures
    share the whole of the bias's variance, and ``t1 * t2 / T**2`` of the other's as well.

    Parameters
    ----------
    biasVariance : `float`
        Per-pixel variance of the master bias.
    darkVariance : `float`
        Per-pixel variance of the mean of the dark's frames, over ``darkFrameTime`` squared:
        the dark's own noise, per second squared, without its bias's.
    time1, time2 : `float`
        The time the dark was scaled to in each exposure (s): its dark time, or what ISR
        fitted where it fits the dark's amplitude.
    darkFrameTime : `float`
        Dark time of the frames the dark was built from (s).
    darkBiasVariance : `float`, optional
        Per-pixel variance of the bias the dark was built with, when it is not the bias
        subtracted from the exposures.

    Returns
    -------
    variance : `float`
        The shared variance. It can be negative: a bias enters an exposure shorter than the
        dark's frames and one longer with opposite signs.
    """
    ratio1, ratio2 = time1 / darkFrameTime, time2 / darkFrameTime
    dark = time1 * time2 * darkVariance
    if darkBiasVariance is None:
        return float((1 - ratio1) * (1 - ratio2) * biasVariance + dark)
    return float(biasVariance + ratio1 * ratio2 * darkBiasVariance + dark)


def sharedAcrossMasters(
    common: str | None,
    biasVariance: float,
    darkVariance: float,
    time1: float,
    time2: float,
    frameTime1: float,
    frameTime2: float,
) -> float:
    """Return the variance two exposures share when reduced with different sets of masters.

    The first exposure is reduced with candidates, the second with the masters in force. With
    a candidate bias and a candidate dark they have no master in common and share nothing.
    With one candidate only, the other master is the one in force for both:

    - ``common="dark"``, a candidate bias with the dark in force, which was built with the bias
      in force: the first exposure holds ``t1/T`` of the dark's frames and ``-t1/T`` of the bias
      in force, the second ``t2/T`` and ``1 - t2/T`` of them.
    - ``common="bias"``, a candidate dark built with the bias in force: each exposure keeps
      ``1 - t/T`` of that bias, ``T`` being the frame time of its own dark.

    Parameters
    ----------
    common : `str` or `None`
        ``"bias"``, ``"dark"``, or `None` for no master in common.
    biasVariance : `float`
        Per-pixel variance of the bias in force.
    darkVariance : `float`
        Per-pixel variance of the dark in force, per second squared, without its bias's.
    time1, time2 : `float`
        The time the dark was scaled to in each exposure (s).
    frameTime1, frameTime2 : `float`
        Dark time of the frames of the dark each exposure was reduced with (s).

    Returns
    -------
    variance : `float`
        The shared variance; zero with no master in common.
    """
    if common == "bias":
        return float((1 - time1 / frameTime1) * (1 - time2 / frameTime2) * biasVariance)
    if common == "dark":
        ratio1, ratio2 = time1 / frameTime2, time2 / frameTime2
        return float(time1 * time2 * darkVariance - ratio1 * (1 - ratio2) * biasVariance)
    return 0.0


def addedVariance(
    biasVariance: float,
    darkVariance: float,
    exposureTime: float,
    darkFrameTime: float,
    darkBiasVariance: float | None = None,
) -> float:
    """Return the variance a master bias and dark add to an exposure.

    `sharedMasterVariance` of an exposure with itself. With the dark built with the same
    bias, the bias noise enters with ``(1 - t/T)``: it cancels at ``t = T`` and is doubled at
    ``t = 3 T``.

    Parameters
    ----------
    biasVariance : `float`
        Per-pixel variance of the master bias.
    darkVariance : `float`
        Per-pixel variance of the mean of the dark's frames, over ``darkFrameTime`` squared:
        the dark's own noise, per second squared, without its bias's.
    exposureTime : `float`
        The time the dark is scaled to (s): the exposure's dark time, or what ISR fitted
        where it fits the dark's amplitude.
    darkFrameTime : `float`
        Dark time of the frames the dark was built from (s).
    darkBiasVariance : `float`, optional
        Per-pixel variance of the bias the dark was built with, when it is not the bias
        subtracted from the exposure.

    Returns
    -------
    variance : `float`
        The variance added to the exposure, identical in every exposure of that length.
    """
    return sharedMasterVariance(
        biasVariance, darkVariance, exposureTime, exposureTime, darkFrameTime, darkBiasVariance
    )
