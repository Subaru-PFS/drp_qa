"""Tests for `pfs.drp.qa.metrics.badPsf`.

The data are synthetic sky-subtracted spectra: a detector's fibres on a common
wavelength grid, pure noise around a set of sky lines, with planted residuals of a
known symmetry. The negative controls pin the convention the whole method rests on:
a purely *even* residual (a width/shape mismatch) is a ``symmetricOutlier`` -- the
bad-PSF flag -- and not a ``dipoleOutlier``; a purely *odd* residual (a centroid
shift) is the reverse. They also pin that the per-line median rejects a single-line
cosmic ray, that masking is load-bearing, and that a smooth baseline is removed.
"""

import numpy as np
import pandas as pd
import pytest

from pfs.drp.qa.metrics.badPsf import (
    BADPSF_COLUMNS,
    CONFIRMED_COLUMNS,
    confirmBadPsf,
    flagBadPsf,
    robustRms,
    skyLineResiduals,
)

#: A synthetic detector: fibres, a sky-line set, and the pixel grid around them.
N_FIBER = 40
LINES = [600.0, 650.0, 700.0]  # nm
LAMBDA_MIN, LAMBDA_MAX, DLAMBDA = 595.0, 705.0, 0.05  # nm; ~6 pixels across the 0.15 nm core
SIGMA = 1.0  # noise per pixel; variance is SIGMA**2 so chi ~ N(0, 1)
HALF_WINDOW = 0.15  # nm, the default core half-width
BAD_FIBER = 17  # a 0-based fibre index to plant a defect on


def makeDetector(seed: int = 1):
    """Return (fiberId, wavelength, flux, variance, mask) for a healthy detector.

    Every fibre shares the grid; the sky-subtracted flux is pure noise, so each sky
    line subtracts to the noise and no fibre is an outlier.
    """
    rng = np.random.default_rng(seed)
    nPix = round((LAMBDA_MAX - LAMBDA_MIN) / DLAMBDA) + 1
    grid = LAMBDA_MIN + DLAMBDA * np.arange(nPix)
    fiberId = np.arange(1, N_FIBER + 1, dtype=np.int32)
    wavelength = np.tile(grid, (N_FIBER, 1))
    flux = rng.normal(0.0, SIGMA, (N_FIBER, nPix))
    variance = np.full((N_FIBER, nPix), SIGMA**2)
    mask = np.zeros((N_FIBER, nPix), dtype=np.int64)
    return fiberId, wavelength, flux, variance, mask


def _core(wavelength: np.ndarray, line: float, half: float = HALF_WINDOW) -> np.ndarray:
    return np.abs(wavelength - line) <= half


def injectSymmetric(flux, wavelength, fiber, amp, lines=LINES):
    """Add an even residual: the same ``amp`` sigma across the whole core of each line."""
    for line in lines:
        flux[fiber, _core(wavelength[fiber], line)] += amp * SIGMA


def injectDipole(flux, wavelength, fiber, amp, lines=LINES):
    """Add an odd residual: +amp sigma blueward of each line centre, -amp redward."""
    for line in lines:
        delta = wavelength[fiber] - line
        flux[fiber, (np.abs(delta) <= HALF_WINDOW) & (delta < 0)] += amp * SIGMA
        flux[fiber, (np.abs(delta) <= HALF_WINDOW) & (delta >= 0)] -= amp * SIGMA


def residualsFor(fiberId, wavelength, flux, variance, mask, **kwargs):
    return skyLineResiduals(fiberId, wavelength, flux, variance, mask, LINES, **kwargs)


def testRobustRms():
    assert robustRms([]) != robustRms([])  # NaN is not equal to itself
    assert robustRms([1.0, 1.0, 1.0]) == 0.0
    big = np.random.default_rng(0).normal(0.0, 2.0, 100000)
    assert robustRms(big) == pytest.approx(2.0, abs=0.05)


def testHealthyDetectorHasNoOutliers():
    fiberId, wavelength, flux, variance, mask = makeDetector()
    flagged = flagBadPsf(residualsFor(fiberId, wavelength, flux, variance, mask))
    assert set(flagged.columns) == set(BADPSF_COLUMNS) | {"dipoleOutlier", "symmetricOutlier", "outlier"}
    assert flagged["outlier"].sum() == 0
    assert flagged["dipoleOutlier"].sum() == 0
    assert (flagged["nLines"] == len(LINES)).all()


def testEvenResidualIsBadPsfNotDipole():
    """A width/shape mismatch flags symmetric; the odd channel stays quiet.

    Negative control: a purely even residual is *not* a dipole, so a bad PSF is not
    mistaken for a slit (centroid) offset.
    """
    fiberId, wavelength, flux, variance, mask = makeDetector()
    injectSymmetric(flux, wavelength, BAD_FIBER, amp=5.0)
    flagged = flagBadPsf(residualsFor(fiberId, wavelength, flux, variance, mask))

    bad = flagged[flagged["fiberId"] == fiberId[BAD_FIBER]].iloc[0]
    assert bool(bad["symmetricOutlier"]) and bool(bad["outlier"])
    assert not bool(bad["dipoleOutlier"])  # negative control
    assert flagged["symmetricOutlier"].sum() == 1


def testOddResidualIsDipoleNotBadPsf():
    """A centroid shift flags dipole; the even channel stays quiet.

    Negative control: a purely odd residual is *not* flagged as a bad PSF, so a slit
    offset does not land on the bad-PSF list.
    """
    fiberId, wavelength, flux, variance, mask = makeDetector()
    injectDipole(flux, wavelength, BAD_FIBER, amp=4.0)
    flagged = flagBadPsf(residualsFor(fiberId, wavelength, flux, variance, mask))

    bad = flagged[flagged["fiberId"] == fiberId[BAD_FIBER]].iloc[0]
    assert bool(bad["dipoleOutlier"])
    assert not bool(bad["symmetricOutlier"]) and not bool(bad["outlier"])  # negative control


def testSingleLineCosmicRayDoesNotCarry():
    """Negative control: a huge residual on one of three lines is lost in the median."""
    fiberId, wavelength, flux, variance, mask = makeDetector()
    injectSymmetric(flux, wavelength, BAD_FIBER, amp=50.0, lines=[LINES[0]])  # one line only
    flagged = flagBadPsf(residualsFor(fiberId, wavelength, flux, variance, mask))
    assert not bool(flagged.loc[flagged["fiberId"] == fiberId[BAD_FIBER], "outlier"].iloc[0])


def testMaskingIsLoadBearing():
    """A masked bad-pixel residual is dropped; the same residual unmasked is flagged."""
    fiberId, wavelength, flux, variance, mask = makeDetector()
    injectSymmetric(flux, wavelength, BAD_FIBER, amp=8.0)
    badBit = 0x1
    for line in LINES:
        mask[BAD_FIBER, _core(wavelength[BAD_FIBER], line)] |= badBit

    masked = flagBadPsf(residualsFor(fiberId, wavelength, flux, variance, mask, badBits=badBit))
    assert not bool(masked.loc[masked["fiberId"] == fiberId[BAD_FIBER], "outlier"].iloc[0])

    unmasked = flagBadPsf(residualsFor(fiberId, wavelength, flux, variance, mask, badBits=0))
    assert bool(unmasked.loc[unmasked["fiberId"] == fiberId[BAD_FIBER], "outlier"].iloc[0])


def testSmoothBaselineIsRemoved():
    """Negative control: a large constant offset over the whole fibre is not a residual."""
    fiberId, wavelength, flux, variance, mask = makeDetector()
    flux[BAD_FIBER, :] += 100.0 * SIGMA  # a smooth pedestal, no line structure
    flagged = flagBadPsf(residualsFor(fiberId, wavelength, flux, variance, mask))
    assert not bool(flagged.loc[flagged["fiberId"] == fiberId[BAD_FIBER], "outlier"].iloc[0])


def testUnselectedFiberDoesNotRaiseAlarmOrSetScale():
    fiberId, wavelength, flux, variance, mask = makeDetector()
    injectSymmetric(flux, wavelength, BAD_FIBER, amp=40.0)  # a wild, broken fibre
    select = np.ones(N_FIBER, dtype=bool)
    select[BAD_FIBER] = False

    flagged = flagBadPsf(residualsFor(fiberId, wavelength, flux, variance, mask, select=select))
    assert flagged["outlier"].sum() == 0
    assert flagged.attrs["symmetricScale"] < 2.0  # the wild fibre did not inflate it


def testShapeMismatchRaises():
    fiberId, wavelength, flux, variance, mask = makeDetector()
    with pytest.raises(ValueError, match="same shape"):
        skyLineResiduals(fiberId, wavelength, flux[:, :-1], variance, mask, LINES)


def testFiberCountMismatchRaises():
    fiberId, wavelength, flux, variance, mask = makeDetector()
    with pytest.raises(ValueError, match="aligned to fiberId"):
        skyLineResiduals(fiberId[:-1], wavelength, flux, variance, mask, LINES)


# --- cross-visit confirmation ------------------------------------------------


def longFrame(records):
    """Build a `flagBadPsf`-shaped long frame from (spectrograph, arm, visit, fiberId, flagged)."""
    rows = []
    for spec, arm, visit, fiberId, flagged in records:
        rows.append(
            {
                "spectrograph": spec,
                "arm": arm,
                "visit": visit,
                "fiberId": fiberId,
                "selected": True,
                "symmetricOutlier": flagged,
                "dipoleOutlier": False,
                "symmetric": 6.0 if flagged else 0.1,
            }
        )
    return pd.DataFrame(rows)


def testConfirmNeedsTwoArmsAndMostVisits():
    records = []
    # fibre 941: both arms, all three visits -> confirmed.
    for visit in (1, 2, 3):
        records += [(2, "b", visit, 941, True), (2, "r", visit, 941, True)]
    # fibre 999: three visits but only one arm -> not confirmed (minArms).
    for visit in (1, 2, 3):
        records += [(2, "b", visit, 999, True)]
    # fibre 940: both arms but flagged on only one of three visits -> not confirmed (minFraction).
    records += [(2, "b", 1, 940, True), (2, "r", 1, 940, True)]
    for visit in (2, 3):
        records += [(2, "b", visit, 940, False), (2, "r", visit, 940, False)]

    confirmed = confirmBadPsf(longFrame(records), minArms=2, minFraction=0.5)
    assert list(confirmed.columns) == list(CONFIRMED_COLUMNS)
    assert confirmed["fiberId"].to_list() == [941]
    row = confirmed.iloc[0]
    assert row["nArms"] == 2
    assert row["arms"] == "b,r"
    assert row["nVisits"] == 3
    assert row["nFlagged"] == 6
    assert 999 not in confirmed["fiberId"].to_list()  # negative control: one arm
    assert 940 not in confirmed["fiberId"].to_list()  # negative control: one visit of three


def testConfirmEmpty():
    confirmed = confirmBadPsf(longFrame([(1, "b", 1, 100, False)]), minArms=2)
    assert confirmed.empty
    assert list(confirmed.columns) == list(CONFIRMED_COLUMNS)
