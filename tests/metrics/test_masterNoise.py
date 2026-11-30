"""`pfs.drp.qa.metrics.masterNoise`: the noise master biases and darks add to every exposure."""

import numpy as np
import pytest

from pfs.drp.qa.metrics.masterNoise import addedVariance, halfDifferenceNoise, sharedVariance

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
