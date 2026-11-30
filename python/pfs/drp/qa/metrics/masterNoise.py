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
  when the dark frames are shorter.
"""

import numpy as np

__all__ = [
    "BLOCK_SIZE",
    "addedVariance",
    "halfDifferenceNoise",
    "robustSigma",
    "sharedVariance",
]

#: Side (pixels) of the blocks whose median is removed from pixel differences before they are
#: multiplied, so that a smooth residual two frames have in common (a glow the dark did not
#: match) is not counted as noise.
BLOCK_SIZE = 32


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
    difference = np.where(good, halfA - halfB, np.nan)
    sigma = robustSigma(difference)
    difference[np.abs(difference - np.nanmedian(difference)) > 5 * sigma] = np.nan
    return {side: robustSigma(_blockMean(difference, side)) / 2 for side in blockSides}


def _highPass(image: np.ndarray, good: np.ndarray, blockSize: int) -> tuple[np.ndarray, np.ndarray]:
    """Return adjacent-pixel differences along rows, less their block median, and which are usable."""
    difference = image[:, 1:] - image[:, :-1]
    usable = good[:, 1:] & good[:, :-1]
    height = (difference.shape[0] // blockSize) * blockSize
    width = (difference.shape[1] // blockSize) * blockSize
    difference, usable = difference[:height, :width].copy(), usable[:height, :width].copy()
    blocks = np.where(usable, difference, np.nan).reshape(
        height // blockSize, blockSize, width // blockSize, blockSize
    )
    with np.errstate(all="ignore"):
        local = np.nanmedian(
            blocks.swapaxes(1, 2).reshape(height // blockSize, width // blockSize, -1), axis=2
        )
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
    difference1, usable1 = _highPass(image1, good1, blockSize)
    difference2, usable2 = _highPass(image2, good2, blockSize)
    both = usable1 & usable2
    return float((difference1[both] * difference2[both]).mean() / 2)


def addedVariance(
    biasVariance: float, darkVariance: float, exposureTime: float, darkFrameTime: float
) -> float:
    """Return the variance a master bias and dark add to an exposure.

    The dark is the mean of its frames less the bias, per second: ``(frames - bias) / T``. An
    exposure of time ``t`` has ``bias + t * dark`` subtracted, which is
    ``(1 - t/T) * bias + (t/T) * frames``. The bias noise therefore enters with ``(1 - t/T)``:
    it cancels at ``t = T`` and is doubled at ``t = 3 T``.

    Parameters
    ----------
    biasVariance : `float`
        Per-pixel variance of the master bias.
    darkVariance : `float`
        Per-pixel variance of the mean of the dark's frames, over ``darkFrameTime`` squared:
        the dark's own noise, per second squared, without the bias's.
    exposureTime : `float`
        Dark time of the exposure the masters are subtracted from (s).
    darkFrameTime : `float`
        Dark time of the frames the dark was built from (s).

    Returns
    -------
    variance : `float`
        The variance added to the exposure, identical in every exposure of that length.
    """
    ratio = exposureTime / darkFrameTime
    return float((1 - ratio) ** 2 * biasVariance + exposureTime**2 * darkVariance)
