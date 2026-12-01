"""`pfs.drp.qa.metrics.masterNoise`: the noise master biases and darks add to every exposure."""

import numpy as np
import pytest

from pfs.drp.qa.metrics.masterNoise import (
    addedVariance,
    blockMedian,
    frameVariance,
    halfDifferenceNoise,
    halfMasterNoise,
    highPass,
    pairCovariance,
    residualFlatness,
    sharedMasterVariance,
    sharedVariance,
    traceVariance,
)

SHAPE = (256, 512)
READ_NOISE = 3.5


def frames(rng, number, level=0.0, sigma=READ_NOISE):
    """Return ``number`` frames of white noise about ``level``."""
    return level + sigma * rng.standard_normal((number, *SHAPE))


def testHalfDifferenceNoiseIsTheNoiseOfTheFullMaster():
    """Two halves of 60 frames each give the noise of the 120-frame master."""
    rng = np.random.default_rng(1)
    stack = frames(rng, 120)
    good = np.ones(SHAPE, dtype=bool)
    noise = halfDifferenceNoise(stack[0::2].mean(axis=0), stack[1::2].mean(axis=0), good, blockSides=(1, 8))
    expected = READ_NOISE / np.sqrt(120)
    assert noise[1] == pytest.approx(expected, rel=0.03)
    # White noise falls as one over the block side.
    assert noise[8] == pytest.approx(expected / 8, rel=0.1)

    # Negative control: the scatter of the difference over sqrt(2) is the noise of one half,
    # not of the master.
    oneHalf = noise[1] * 2 / np.sqrt(2)
    assert not np.isclose(oneHalf, expected, rtol=0.2)
    assert oneHalf > expected


def testHalfDifferenceNoiseIgnoresStructureAndBadPixels():
    """Structure both halves hold cancels, and pixels outside ``good`` are not used."""
    rng = np.random.default_rng(2)
    stack = frames(rng, 40)
    structure = np.linspace(0, 50, SHAPE[1])[None, :] * np.ones(SHAPE)
    halfA, halfB = stack[0::2].mean(axis=0) + structure, stack[1::2].mean(axis=0) + structure
    good = np.ones(SHAPE, dtype=bool)
    halfA[:20] += 100.0
    good[:20] = False
    assert halfDifferenceNoise(halfA, halfB, good)[1] == pytest.approx(READ_NOISE / np.sqrt(40), rel=0.03)


def testSharedVarianceFindsWhatTwoFramesHaveInCommon():
    """A noise pattern in both frames is recovered; their own noise and a shared gradient are not."""
    rng = np.random.default_rng(3)
    common = 0.8 * rng.standard_normal(SHAPE)
    gradient = np.linspace(0, 200, SHAPE[1])[None, :] * np.ones(SHAPE)
    own1, own2 = frames(rng, 2)
    good = np.ones(SHAPE, dtype=bool)
    shared = sharedVariance(own1 + common + gradient, own2 + common + gradient, good, good)
    assert shared == pytest.approx(0.8**2, abs=0.1)

    # Negative control: frames with nothing in common but the gradient share no noise.
    nothing = sharedVariance(own1 + gradient, own2 + gradient, good, good)
    assert abs(nothing) < 0.1
    assert not np.isclose(nothing, 0.8**2, atol=0.3)


def testSharedVarianceLeavesOutMaskedPixels():
    """A cosmic ray on the same pixels of both frames is not counted when it is masked."""
    rng = np.random.default_rng(4)
    own1, own2 = frames(rng, 2)
    good = np.ones(SHAPE, dtype=bool)
    own1[100:110, 200:260] += 12.0
    own2[100:110, 200:260] += 12.0
    good[100:110, 200:260] = False
    assert abs(sharedVariance(own1, own2, good, good)) < 0.1


@pytest.mark.parametrize(
    ("exposureTime", "darkFrameTime", "nDark", "nBias"),
    [(900.0, 300.0, 25, 25), (900.0, 900.0, 120, 273), (900.0, 950.0, 120, 273), (450.0, 900.0, 120, 273)],
)
def testAddedVarianceMatchesMastersBuiltAndApplied(exposureTime, darkFrameTime, nDark, nBias):
    """Masters built from frames and subtracted from two exposures leave the predicted shared variance."""
    rng = np.random.default_rng(5)
    darkRate = 0.002
    bias = frames(rng, nBias).mean(axis=0)
    dark = (frames(rng, nDark, level=darkRate * darkFrameTime).mean(axis=0) - bias) / darkFrameTime
    reduced = [frame - bias - exposureTime * dark for frame in frames(rng, 2, level=darkRate * exposureTime)]
    good = np.ones(SHAPE, dtype=bool)
    measured = sharedVariance(reduced[0], reduced[1], good, good)

    biasVariance = READ_NOISE**2 / nBias
    darkVariance = READ_NOISE**2 / nDark / darkFrameTime**2
    predicted = addedVariance(biasVariance, darkVariance, exposureTime, darkFrameTime)
    assert measured == pytest.approx(predicted, rel=0.1, abs=0.06)

    # Negative control: adding the bias's and the dark's noise as if the dark did not hold the
    # bias gets the bias term wrong unless the exposure is half as long as the dark frames.
    independent = biasVariance + exposureTime**2 * darkVariance
    if exposureTime != darkFrameTime / 2:
        assert not np.isclose(independent, predicted, rtol=0.05)


def testAddedVarianceBiasTermBySign():
    """The bias noise cancels at the dark frames' exposure time and is doubled at three times it."""
    assert addedVariance(1.0, 0.0, 900.0, 900.0) == 0.0
    assert addedVariance(1.0, 0.0, 900.0, 300.0) == pytest.approx(4.0)
    assert addedVariance(1.0, 0.0, 0.0, 300.0) == pytest.approx(1.0)
    # Negative control: the bias does not enter with the sum of the two factors.
    assert addedVariance(1.0, 0.0, 900.0, 300.0) < (1 + 900.0 / 300.0) ** 2


def testHalfMasterNoiseTellsDriftFromNoise():
    """A level that changes while the frames are taken shows early against late, not in alternate frames."""
    rng = np.random.default_rng(6)
    stack = frames(rng, 80)
    slope = np.linspace(0, 1, SHAPE[1])[None, :] * np.ones(SHAPE)
    stack[40:] += 0.5 * slope  # the second half in time sits on a gradient
    good = np.ones(SHAPE, dtype=bool)
    halves = {
        "A": (stack[0::2].mean(axis=0), good),
        "B": (stack[1::2].mean(axis=0), good),
        "early": (stack[:40].mean(axis=0), good),
        "late": (stack[40:].mean(axis=0), good),
    }
    row = halfMasterNoise(halves, (stack.mean(axis=0), good), blockSides=(1, 64))
    expected = READ_NOISE / np.sqrt(80)
    assert row["sigmaAB1"] == pytest.approx(expected, rel=0.03)
    # Alternate frames: white noise, which falls as one over the block side.
    assert row["sigmaAB64"] * 64 / row["sigmaAB1"] == pytest.approx(1.0, rel=0.5)
    assert row["sigmaEL64"] > 3 * row["sigmaAB64"]
    assert row["medianEL"] == pytest.approx(-0.25, abs=0.02)
    # The mean of the two alternate-frame halves is the master.
    assert row["rebuiltSigma"] == pytest.approx(0.0, abs=1e-9)

    # Negative control: halves of other frames do not reproduce the master.
    other = frames(rng, 80)
    halves["A"], halves["B"] = (other[0::2].mean(axis=0), good), (other[1::2].mean(axis=0), good)
    assert halfMasterNoise(halves, (stack.mean(axis=0), good))["rebuiltSigma"] > 0.5 * expected


def testPairCovarianceGivesTheSharedVarianceItsIntervalAndItsMap():
    """`pairCovariance` is `sharedVariance` with an interval, and its map shows where the frames share more."""
    rng = np.random.default_rng(7)
    common = 0.8 * rng.standard_normal(SHAPE)
    common[:, SHAPE[1] // 2 :] *= 2  # twice the noise in common over the right half
    own1, own2 = frames(rng, 2)
    good = np.ones(SHAPE, dtype=bool)
    first, second = highPass(own1 + common, good), highPass(own2 + common, good)
    result = pairCovariance(*first, *second, grid=4, minPixels=100)
    assert result["covariance"] == pytest.approx(sharedVariance(own1 + common, own2 + common, good, good))
    assert result["low"] < result["covariance"] < result["high"]
    assert result["regions"].shape == (4, 4)
    left, right = result["regions"][:, :2].mean(), result["regions"][:, 2:].mean()
    assert left == pytest.approx(0.8**2, abs=0.15)
    assert right == pytest.approx(4 * 0.8**2, abs=0.4)
    # Negative control: the map is not flat.
    assert right > 2 * left

    assert frameVariance(*first) == pytest.approx(READ_NOISE**2 + 2.5 * 0.8**2, rel=0.05)


def testResidualFlatnessMeasuresWhatIsLeft():
    """A flat residual has the block scatter of its own noise; a gradient left behind widens it."""
    rng = np.random.default_rng(8)
    (flat,) = frames(rng, 1, level=0.3)
    good = np.ones(SHAPE, dtype=bool)
    result = residualFlatness(flat, good)
    assert result["level"] == pytest.approx(0.3, abs=0.03)
    assert result["map"].shape == (SHAPE[0] // 32, SHAPE[1] // 32)
    # The median of 1024 pixels of noise.
    assert result["blockSigma"] == pytest.approx(1.2533 * READ_NOISE / 32, rel=0.25)
    sloped = residualFlatness(flat + np.linspace(-2, 2, SHAPE[1])[None, :], good)
    assert sloped["blockSigma"] > 5 * result["blockSigma"]
    assert sloped["blockLow"] < -1.5 and sloped["blockHigh"] > 1.5


def testBlockMedianIgnoresUnusablePixels():
    image = np.ones((64, 64))
    image[:32, :32] = np.nan
    image[40, 40] = 1e6
    medians = blockMedian(image, 32)
    assert np.isnan(medians[0, 0])
    assert medians[1, 1] == 1.0


def testTraceVarianceReadsOnlyTheTraces():
    """The quantiles are of the pixels within the half width of a trace center, masked ones apart."""
    variance = np.full((100, 60), 10.0)
    variance[:, 18:23] = 40.0  # a trace centered on x = 20
    variance[:, 38:43] = 60.0  # another on x = 40
    good = np.ones(variance.shape, dtype=bool)
    centers = np.array([np.full(100, 20.2), np.full(100, 39.8)])
    result = traceVariance(variance, good, centers)
    assert result["nPixels"] == 2 * 5 * 100
    assert result["var05"] == 40.0 and result["var95"] == 60.0
    good[:, 38:43] = False
    assert traceVariance(variance, good, centers)["var50"] == 40.0
    # Negative control: off the traces the variance is another.
    assert traceVariance(variance, good, np.array([np.full(100, 30.0)]))["var50"] == 10.0
    assert np.isnan(traceVariance(variance, ~np.ones(variance.shape, dtype=bool), centers)["var50"])


def testSharedMasterVarianceBetweenExposuresOfDifferentLengths():
    """Two exposures share the bias by the product of what each keeps of it, which can be negative."""
    assert sharedMasterVariance(1.0, 0.0, 900.0, 900.0, 900.0) == 0.0
    assert sharedMasterVariance(1.0, 0.0, 450.0, 1350.0, 900.0) == pytest.approx(-0.25)
    assert sharedMasterVariance(0.0, 1e-6, 600.0, 1200.0, 900.0) == pytest.approx(0.72)
    assert addedVariance(2.0, 1e-6, 600.0, 900.0) == sharedMasterVariance(2.0, 1e-6, 600.0, 600.0, 900.0)
    # A dark built with another bias: nothing cancels, and that bias comes in through the dark.
    assert sharedMasterVariance(1.0, 0.0, 900.0, 900.0, 900.0, darkBiasVariance=0.5) == pytest.approx(1.5)
    assert sharedMasterVariance(1.0, 0.0, 900.0, 900.0, 300.0, darkBiasVariance=0.5) == pytest.approx(5.5)
    # Negative control: with the same bias in the dark it cancels at the dark frames' length.
    assert sharedMasterVariance(1.0, 0.0, 900.0, 900.0, 900.0, darkBiasVariance=1.0) > 1.0


def testADarkScaledPerExposureIsBuiltAndAppliedAsPredicted():
    """Where the dark is scaled to a fitted time, that time, not the exposure's, sets what two frames share."""
    rng = np.random.default_rng(9)
    nBias, nDark, darkFrameTime, darkTime = 20, 20, 900.0, 900.0
    bias = frames(rng, nBias).mean(axis=0)
    dark = (frames(rng, nDark).mean(axis=0) - bias) / darkFrameTime
    scaled = (0.3 * darkTime, 1.6 * darkTime)
    reduced = [frame - bias - time * dark for frame, time in zip(frames(rng, 2), scaled, strict=True)]
    good = np.ones(SHAPE, dtype=bool)
    measured = sharedVariance(reduced[0], reduced[1], good, good)
    biasVariance, darkVariance = READ_NOISE**2 / nBias, READ_NOISE**2 / nDark / darkFrameTime**2
    predicted = sharedMasterVariance(biasVariance, darkVariance, *scaled, darkFrameTime)
    assert measured == pytest.approx(predicted, abs=0.08)
    # Negative control: by the exposures' own dark time the bias would cancel and the dark enter once.
    unscaled = sharedMasterVariance(biasVariance, darkVariance, darkTime, darkTime, darkFrameTime)
    assert not np.isclose(unscaled, predicted, atol=0.2)
    assert abs(measured - unscaled) > 0.2
