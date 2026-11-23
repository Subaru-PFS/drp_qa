"""Per-fiber sky-line residuals of a sky-subtracted spectrum, and the fibers whose PSF is bad.

A fibre with a damaged line-spread function -- dust or a bubble on the slit
(INSTRM-2530) -- is subtracted badly by the 1D sky model, which assumes a clean
per-fibre LSF. Around an isolated, bright airglow line the mis-subtraction is left
behind as a structured residual in the sky-subtracted spectrum (``pfsMerged`` /
``pfsArm``), whereas a healthy fibre subtracts to the noise. This was found by eye
in PIPE2D-1677; this module measures it quantitatively, following the dipole sketch
in PIPE2D-1696 (R. Lupton, P. Price).

The residual around the line, in units of sigma (``chi = (flux - continuum) /
sqrt(variance)``), carries two independent signals, separated by their symmetry
about the line centre:

- **dipole** -- the *odd* part, ``mean(chi | left) - mean(chi | right)``. A shifted
  line centroid over- and under-subtracts the two wings with opposite sign. This is
  a wavelength/slit *offset*, the same defect `pfs.drp.qa.metrics.slitOffsets`
  measures from the detectorMap; it is kept here only to be separated out.
- **symmetric** -- the *even* part, ``mean(chi | core)``. A mismatched line *width*
  or *shape* over- or under-subtracts the core on both sides with the same sign.
  This is the bad-PSF signal: it does not come from a centroid shift.

So a fibre that is a ``symmetric`` outlier but not a ``dipole`` outlier (and not a
slit-offset outlier in `slitOffsets`) has a genuinely bad PSF, not an offset. The
two statistics come from the same left/right chi, split once.

This module is the stack-free measurement; it takes arrays and never imports the
LSST stack (rule R5). Reading ``pfsMerged``/``pfsArm`` from a Butler and turning the
mask planes into ``badBits`` is the driver's job (PIPE2D-1696), as the Butler side of
`slitOffsets` lives in the calibration-comparison layer. Flagging is per detector
``(arm, spectrograph)`` and never pools detectors, arms or lines (rule R7); the
cross-fibre scale is the robust RMS of the good fibres (rule R5). Nothing here is a
gate: a bad PSF is a static property of the slit, confirmed across visits
(`confirmBadPsf`), not a per-visit verdict.
"""

import warnings
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "BADPSF_COLUMNS",
    "CONFIRMED_COLUMNS",
    "SKY_LINES",
    "confirmBadPsf",
    "flagBadPsf",
    "robustRms",
    "skyLineResiduals",
]


#: Default isolated airglow lines per arm, in nm (vacuum, as ``pfsMerged.wavelength``).
#: ``[O I]`` 557.7 nm is the brightest, cleanest blue line (R. Lupton, PIPE2D-1696);
#: the 840.1 nm OH line is the one P. Price measured the dipole on. The driver may
#: override these once the set is confirmed on stored run data.
SKY_LINES = {
    "b": [557.7339],
    "r": [840.148],
}

#: Columns of the per-fibre sky-line residual table, in order, with their dtypes:
#: one row per fibre of a detector, the number of lines it was measured on, its odd
#: (``dipole``) and even (``symmetric``) residual in sigma, and whether it was
#: trusted for the scale. `flagBadPsf` adds the three outlier columns.
BADPSF_COLUMNS = {
    "fiberId": "int32",
    "nLines": "int64",
    "dipole": "float64",
    "symmetric": "float64",
    "selected": "boolean",
}

#: Columns of the cross-visit confirmed-outlier table `confirmBadPsf` returns.
CONFIRMED_COLUMNS = {
    "spectrograph": "int64",
    "fiberId": "int32",
    "nArms": "int64",
    "arms": "string",
    "nVisits": "int64",
    "nFlagged": "int64",
    "medianSymmetric": "float64",
}


def robustRms(values: Any) -> float:
    """Return the robust RMS of the finite values: 0.741 times the interquartile range.

    The definition of ``pfs.drp.stella.utils.math.robustRms``, which this stack-free
    module cannot import (rule R5); shared with
    `pfs.drp.qa.metrics.slitOffsets.robustRms`.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    lower, upper = np.percentile(values, (25.0, 75.0))
    return float(0.741 * (upper - lower))


def _nanmedian(values: np.ndarray, axis: int) -> np.ndarray:
    """``np.nanmedian`` that returns NaN for an all-NaN slice without warning.

    A fibre with every line masked (or every pixel of its continuum annulus) has an
    all-NaN slice; NaN is the right answer -- it was not measured -- so the warning
    is noise.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def _lineResiduals(
    wavelength: np.ndarray,
    flux: np.ndarray,
    variance: np.ndarray,
    good: np.ndarray,
    line: float,
    *,
    halfWindow: float,
    continuum: tuple[float, float],
    minPixels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-fibre (dipole, symmetric) residual in sigma for one sky line.

    Each fibre carries its own wavelength solution, so the window is selected per
    fibre from its ``wavelength`` row. The local continuum (the median of the
    sky-subtracted flux in the annulus ``continuum`` around the line, excluding the
    core) is removed so a smooth baseline -- object continuum, imperfect zero -- does
    not count. A half-window with fewer than ``minPixels`` good pixels on either side
    gives NaN for that fibre and line.
    """
    delta = wavelength - line
    absDelta = np.abs(delta)
    core = (absDelta <= halfWindow) & good
    annulus = (absDelta > continuum[0]) & (absDelta <= continuum[1]) & good

    # Robust local baseline per fibre; NaN where the annulus is empty.
    contFlux = np.where(annulus, flux, np.nan)
    baseline = _nanmedian(contFlux, axis=1)
    baseline = np.where(np.isfinite(baseline), baseline, 0.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        chi = (flux - baseline[:, None]) / np.sqrt(variance)
    chi = np.where(np.isfinite(chi), chi, 0.0)

    left = core & (delta < 0.0)
    right = core & (delta >= 0.0)
    nLeft = left.sum(axis=1)
    nRight = right.sum(axis=1)

    def _mean(where: np.ndarray, count: np.ndarray) -> np.ndarray:
        total = np.where(where, chi, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count > 0, total / count, np.nan)

    leftChi = _mean(left, nLeft)
    rightChi = _mean(right, nRight)
    symmetric = _mean(core, nLeft + nRight)

    enough = (nLeft >= minPixels) & (nRight >= minPixels)
    dipole = np.where(enough, leftChi - rightChi, np.nan)
    symmetric = np.where(enough, symmetric, np.nan)
    return dipole, symmetric


def skyLineResiduals(
    fiberId: Any,
    wavelength: Any,
    flux: Any,
    variance: Any,
    mask: Any,
    lines: Any,
    *,
    badBits: int = 0,
    select: Any = None,
    halfWindow: float = 0.15,
    continuum: tuple[float, float] = (0.4, 0.9),
    minPixels: int = 2,
) -> pd.DataFrame:
    """Return each fibre's odd and even sky-line residual on one detector.

    For every fibre and every line, the residual around the line is split into its
    odd part (``dipole``, a centroid shift) and its even part (``symmetric``, a
    width/shape mismatch -- the bad-PSF signal), both in sigma. The per-line values
    are combined across the lines by their median (rule R5), so a cosmic ray or an
    object emission line on one line does not carry the fibre.

    Parameters
    ----------
    fiberId : array_like of `int`
        The detector's fibres (``spectra.fiberId``).
    wavelength, flux, variance : array_like, shape ``(nFiber, nPixel)``
        The sky-subtracted spectrum, aligned to ``fiberId`` (``pfsMerged``/``pfsArm``).
        ``wavelength`` is in nm, per fibre.
    mask : array_like of `int`, shape ``(nFiber, nPixel)``
        The mask plane. A pixel is dropped where ``mask & badBits`` is non-zero, or
        where flux/variance is not finite or variance is not positive.
    lines : array_like of `float`
        The isolated sky-line wavelengths to measure, in nm (e.g. ``SKY_LINES[arm]``).
    badBits : `int`, optional
        The OR of the mask bits that make a pixel bad (``BAD``, ``CR``, ``NO_DATA``,
        ``SATURATED``, ...). The driver reads these from ``spectra.flags``. Default 0
        trusts every finite pixel.
    select : array_like of `bool`, optional
        Which fibres to trust for the cross-fibre scale (e.g. the ``GOOD`` science
        fibres). Default: every fibre measured on at least one line. A residual is
        computed for every fibre regardless, so an unselected fibre is placed but does
        not set the scale.
    halfWindow : `float`, optional
        Half-width of the line core, in nm. The even/odd split is about the line centre
        within this window.
    continuum : `(float, float)`, optional
        Inner and outer half-width, in nm, of the annulus the local baseline is taken
        from (outside the core, near the line).
    minPixels : `int`, optional
        Minimum good pixels required on each side of the line for a fibre to be
        measured on it.

    Returns
    -------
    `pandas.DataFrame`
        One row per fibre (`BADPSF_COLUMNS` without the outlier columns, which
        `flagBadPsf` adds): ``fiberId``, ``nLines``, ``dipole``, ``symmetric``,
        ``selected``.
    """
    fiberId = np.asarray(fiberId, dtype=np.int32)
    wavelength = np.asarray(wavelength, dtype=float)
    flux = np.asarray(flux, dtype=float)
    variance = np.asarray(variance, dtype=float)
    mask = np.asarray(mask)
    lines = [float(x) for x in np.atleast_1d(lines)]
    nFiber = len(fiberId)
    if not (wavelength.shape == flux.shape == variance.shape == mask.shape):
        raise ValueError("wavelength, flux, variance and mask must have the same shape")
    if wavelength.ndim != 2 or wavelength.shape[0] != nFiber:
        raise ValueError("spectra arrays must be (nFiber, nPixel) aligned to fiberId")

    good = ((np.asarray(mask, dtype=np.int64) & int(badBits)) == 0) & np.isfinite(flux) & (variance > 0)

    perLineDipole = np.full((len(lines), nFiber), np.nan)
    perLineSymmetric = np.full((len(lines), nFiber), np.nan)
    for i, line in enumerate(lines):
        perLineDipole[i], perLineSymmetric[i] = _lineResiduals(
            wavelength,
            flux,
            variance,
            good,
            line,
            halfWindow=halfWindow,
            continuum=continuum,
            minPixels=minPixels,
        )

    dipole = _nanmedian(perLineDipole, axis=0)
    symmetric = _nanmedian(perLineSymmetric, axis=0)
    nLines = np.isfinite(perLineSymmetric).sum(axis=0)

    measured = nLines > 0
    selected = measured if select is None else (np.asarray(select, dtype=bool) & measured)

    return pd.DataFrame(
        {
            "fiberId": fiberId,
            "nLines": nLines.astype(np.int64),
            "dipole": dipole,
            "symmetric": symmetric,
            "selected": selected,
        }
    )


def flagBadPsf(
    residuals: pd.DataFrame,
    *,
    threshold: float = 5.0,
    minScale: float = 0.5,
) -> pd.DataFrame:
    """Flag the fibres whose sky-line residual is an outlier on this detector.

    The scale is the pooled robust RMS of the selected fibres' residuals, taken
    separately for the even and the odd statistic (rule R5, R7), floored at
    ``minScale`` sigma so a quiet detector does not flag shot noise. A fibre is a
    ``symmetricOutlier`` -- the bad-PSF flag -- when its ``symmetric`` residual
    exceeds ``threshold`` scales, and a ``dipoleOutlier`` when its ``dipole`` does.

    ``outlier`` is the ``symmetricOutlier``: the bad-PSF signal the ticket is about.
    ``dipoleOutlier`` rides along so the driver can set it aside as a slit-offset
    (confirming it against `pfs.drp.qa.metrics.slitOffsets`), not fold it in.

    Parameters
    ----------
    residuals : `pandas.DataFrame`
        The output of `skyLineResiduals`.
    threshold : `float`, optional
        How many robust scales a residual must exceed to be an outlier. A per-fibre
        cut for building the bad-PSF list, not a gate limit.
    minScale : `float`, optional
        Floor on the robust scale, in sigma.

    Returns
    -------
    `pandas.DataFrame`
        ``residuals`` with ``dipoleOutlier``, ``symmetricOutlier`` and ``outlier``
        added, and ``attrs['dipoleScale']`` / ``attrs['symmetricScale']`` set.
    """
    frame = residuals.copy()
    trusted = frame[frame["selected"].astype(bool)]
    dipoleScale = max(robustRms(trusted["dipole"]), minScale)
    symmetricScale = max(robustRms(trusted["symmetric"]), minScale)

    frame["dipoleOutlier"] = (frame["dipole"].abs() > threshold * dipoleScale).fillna(False)
    frame["symmetricOutlier"] = (frame["symmetric"].abs() > threshold * symmetricScale).fillna(False)
    # An unselected fibre is placed but not judged: it never raises an alarm on its own.
    frame.loc[~frame["selected"].astype(bool), ["dipoleOutlier", "symmetricOutlier"]] = False
    frame["outlier"] = frame["symmetricOutlier"]
    frame.attrs["dipoleScale"] = dipoleScale
    frame.attrs["symmetricScale"] = symmetricScale
    return frame


def confirmBadPsf(
    flagged: pd.DataFrame,
    *,
    minArms: int = 2,
    minFraction: float = 0.5,
) -> pd.DataFrame:
    """Return the fibres confirmed as bad-PSF across visits and arms.

    A bad PSF is a static property of the slit, so a real one shows up again and
    again: in most of the visits a fibre is measured on, and in more than one arm
    (R. Lupton: the residual should be consistent across bands). This keeps a cosmic
    ray or a one-off object line, which flags a fibre on a single visit or arm, out
    of the list.

    Parameters
    ----------
    flagged : `pandas.DataFrame`
        The `flagBadPsf` rows of every ``(visit, arm, spectrograph)`` measured,
        stacked, with ``visit``, ``arm`` and ``spectrograph`` columns added. Only
        selected rows are considered.
    minArms : `int`, optional
        Fewest distinct arms a fibre must be a ``symmetricOutlier`` in to be confirmed.
    minFraction : `float`, optional
        Fewest, as a fraction of the ``(visit, arm)`` observations of the fibre, that
        must be ``symmetricOutlier`` for it to be confirmed.

    Returns
    -------
    `pandas.DataFrame`
        One row per confirmed ``(spectrograph, fiberId)`` (`CONFIRMED_COLUMNS`):
        the arms it was flagged in, how many observations and how many flagged, and
        the median ``symmetric`` residual over the flagged observations.
    """
    empty = pd.DataFrame({name: pd.Series(dtype=dt) for name, dt in CONFIRMED_COLUMNS.items()})
    if flagged.empty:
        return empty

    selected = flagged[flagged["selected"].astype(bool)]
    rows = []
    for (spectrograph, fiberId), group in selected.groupby(["spectrograph", "fiberId"], sort=True):
        nObs = len(group)
        hits = group[group["symmetricOutlier"].astype(bool)]
        arms = sorted(str(a) for a in hits["arm"].unique())
        nFlagged = len(hits)
        if len(arms) < minArms or nFlagged < minFraction * nObs:
            continue
        rows.append(
            {
                "spectrograph": int(spectrograph),
                "fiberId": int(fiberId),
                "nArms": len(arms),
                "arms": ",".join(arms),
                "nVisits": int(group["visit"].nunique()),
                "nFlagged": nFlagged,
                "medianSymmetric": float(np.nanmedian(hits["symmetric"])),
            }
        )

    if not rows:
        return empty
    return pd.DataFrame(rows).astype(CONFIRMED_COLUMNS).reset_index(drop=True)
