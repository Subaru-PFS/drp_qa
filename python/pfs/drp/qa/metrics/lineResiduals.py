"""Line residuals against the calibration and the visit's detectorMap: the measurement.

``dmLineResiduals`` measures every line of ``lines`` against two references
(``reference``):

- ``calib``: ``detectorMap_calib``, the calibration the visit is reduced
  against (rule R1 of ``docs/qa-principles.md``). An offset from it is drift:
  has the instrument moved away from the calibration?
- ``visit``: the visit's own ``detectorMap``, which ``reduceExposure``
  adjusted to these lines. The lines the fit used measure the fit; those it
  held back (``RESERVED``) measure how well the adjusted map predicts lines it
  was not fitted to, as it must for a science frame.

The lines are the fit's own: the good rows of ``lines`` (unflagged, no ``BAD``
status bit, as ``fitDetectorMap``'s ``lineFlags``) that it marked
``DETECTORMAP_USED`` or ``DETECTORMAP_RESERVED``. There is no other selection
and no clipping (R5: the statistics are robust), and trace centroids are kept
whatever the lamp.

- Trace centroids (``description == "Trace"``) measure x only: their row is
  fixed, so ``dx = x - detectorMap.getXCenter(fiberId, y)``.
- Lamp lines measure both: ``(dx, dy) = (x, y) - detectorMap.findPoint(fiberId,
  wavelength)``.

Residuals are measured minus reference, the sign of drp_stella's. Per
reference, species (``description``, R7) and ``statusType``, the median and
robust RMS of ``dx`` and ``dy``, the median of ``dy`` in km/s, ``nLines`` and
``linesPerFiber`` (per lit fiber, so a design lighting one fiber group is not
read as sparse). A species with fewer than ``minLines`` lines gets NaN
statistics: not measured. The components are kept apart, never combined.

The median and the robust RMS say how far the lines sit from a reference, not
how that varies across the detector. Moving the slit along the optical axis
makes the image larger or smaller about the middle of the detector, so the x
residuals grow with the distance from it: the median hardly moves, and the
scatter grows whichever way the slit went. `residualShape` fits that variation,
per species and reference: ``stretchX``, the change of the x residual per
1000 pixels of x (signed: positive when the image is larger than the reference
has it), and ``curvatureX``, its curvature in x, since the change is not a pure
stretch. Stored for the lines the fit used and held back together (``BOTH``, or
``UNFITTED``), for a species with `MIN_SHAPE_LINES` lines spread widely enough
in x to tell the offset, the stretch and the curvature apart.

In km/s (``medianDeltaYKms``, and ``dyKms<Ref>`` per line), each line's ``dy``
is multiplied by ``c * dispersion / wavelength``, with the dispersion (nm per
pixel) of the reference detectorMap at that line, before the median is taken:
a pixel is a different velocity on each arm, and along it. The dispersion is
signed, the wavelength gained per pixel of y, so the value is the velocity of
the line as measured from where the reference puts it, positive to the red; it
has the sign of ``dy`` where wavelength increases with y. Trace centroids have
none, and a line the detectorMap gives no dispersion for is left out of the
median.

``statusType`` is ``BOTH`` (``USED`` and ``RESERVED`` together), ``USED`` or
``RESERVED``. When the visit's fit marked no line, it did not run or failed,
and the visit is reduced against the calibration unadjusted: every good line is
then measured once, as ``UNFITTED``, and the summary's ``fitted`` is false.

``seqType`` is the frame's IIC sequence type, the ``W_SEQTYP`` of the raw
header or, when that lacks it, of the visit's pfsConfig
(`pfs.drp.qa.metrics.registry.sequenceOf`), stored as it is read: what the
frame is judged as is worked out from it afterwards
(`pfs.drp.qa.metrics.registry.frameType`). ``obsType`` is the observation type
the same registry gives it, as ``imageQualityQa`` stores it (`observationType`:
``trace`` for a quartz, ``arc``, ``twilight``, ...). It is a population column:
trace centroids are measured on every frame, but on an arc the continuum is
faint and they scatter two to three times more than on a quartz, so what is
normal for their scatter depends on the frame type.

Nothing is judged here: every number is stored, with no verdict. Which of
them are judged, on which frames and against what, is described in
`pfs.drp.qa.metrics.gate`. The weighted RMS and the softening are not
recomputed either: ``imageQualityQa`` reads drp_stella's own from the
``reduceExposure`` log (``iqQaMetrics``, ``iqQaSpeciesMetrics``).

Stack-free: the detectorMaps are duck-typed (``fiberId``, ``getXCenter``,
``findPoint``, ``getDispersion``), so it is tested with fakes.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from pfs.drp.qa.metrics import registry

__all__ = [
    "BAD_STATUS",
    "BOTH",
    "CALIB",
    "LINE_COLUMNS",
    "MIN_SHAPE_LINES",
    "QUARTZ",
    "REFERENCES",
    "RESERVED",
    "RESIDUAL_COLUMNS",
    "RESIDUAL_METRICS",
    "SHAPE_METRICS",
    "SKY_SPECIES",
    "STATUS_TYPES",
    "SUMMARY_COLUMNS",
    "TRACE",
    "UNFITTED",
    "USED",
    "VISIT",
    "addObsType",
    "cameraSet",
    "frameType",
    "lineResiduals",
    "lineTable",
    "longResiduals",
    "observationType",
    "residualShape",
    "residualSummary",
    "robustRms",
    "sequenceType",
    "speciesResiduals",
    "wideResiduals",
]

#: The ``description`` of trace centroids in ``lines``.
TRACE = "Trace"
#: Line species of the night sky, measured on twilights and science frames.
SKY_SPECIES = ("OH", "O2", "OI", "NaI")
#: The ``obsType`` of a quartz frame: the only frames trace scatter is judged on.
QUARTZ = "trace"

#: drp_stella's ``ReferenceLineStatus.BAD`` (NOT_VISIBLE, BLEND, SUSPECT,
#: REJECTED, BROAD): the status bits ``fitDetectorMap`` drops by default.
BAD_STATUS = 0x1F
#: drp_stella's ``ReferenceLineStatus.DETECTORMAP_USED`` and ``DETECTORMAP_RESERVED``.
_USED_BIT, _RESERVED_BIT = 0x20, 0x40

#: Values of ``reference``: ``detectorMap_calib``, and the visit's adjusted ``detectorMap``.
CALIB, VISIT = "calib", "visit"
REFERENCES = (CALIB, VISIT)

#: Values of ``statusType``: lines the visit's detectorMap fit used, those it
#: held back, and both together.
USED, RESERVED, BOTH = "USED", "RESERVED", "BOTH"
STATUS_TYPES = (BOTH, USED, RESERVED)
#: ``statusType`` of every good line of a detector whose fit marked none.
UNFITTED = "UNFITTED"

#: The residual statistics, with the component each comes from. ``medianDeltaYKms`` is in km/s, the others
#: in pixels.
RESIDUAL_METRICS = {
    "medianDeltaX": "x",
    "robustRmsDeltaX": "x",
    "medianDeltaY": "y",
    "robustRmsDeltaY": "y",
    "medianDeltaYKms": "y",
}

#: The per-line column each statistic is taken over, less the reference's suffix (``dyKmsVisit``, ...).
_LINE_VALUES = {
    "medianDeltaX": "dx",
    "robustRmsDeltaX": "dx",
    "medianDeltaY": "dy",
    "robustRmsDeltaY": "dy",
    "medianDeltaYKms": "dyKms",
}

#: How the x residuals of a species vary across the detector (`residualShape`): the change per 1000 pixels of
#: x (pixels per 1000 pixels) and the curvature in x (pixels per 1000 pixels squared).
SHAPE_METRICS = ("stretchX", "curvatureX")
#: Fewest lines of a species for its `SHAPE_METRICS`: a four-term fit over the detector.
MIN_SHAPE_LINES = 100
#: The unit of detector position in the fit of `residualShape`, pixels.
_SHAPE_UNIT = 1000.0
#: Largest condition number of the terms in x of `residualShape`'s fit (offset, stretch, curvature) for its
#: numbers to be given. Lines over the whole detector have 3; lines within 1200 pixels about the middle, within
#: 2400 pixels of one edge, or at two positions only, have more than 10 and do not tell the terms apart.
_MAX_SHAPE_CONDITION = 10.0

#: The speed of light, km/s.
_C_KMS = 299792.458

#: The counts reported for every species.
_COUNT_METRICS = ("nLines", "linesPerFiber")

#: Columns of ``dmLineResidualMetrics``, in order, with their dtypes: one row
#: per detector, reference, species, ``statusType`` and metric.
RESIDUAL_COLUMNS = {
    "visit": "int64",
    "arm": "string",
    "spectrograph": "int64",
    "cameraSet": "string",
    "obsType": "string",
    "seqType": "string",
    "reference": "string",
    "description": "string",
    "statusType": "string",
    "metric": "string",
    "value": "float64",
}

#: Columns of ``dmLineResidualData``, in order, with their dtypes: one row per
#: line measured, with its residual against each reference in pixels, then
#: ``dy`` in km/s (NaN where that reference predicts nothing, and ``dy`` for
#: trace centroids).
LINE_COLUMNS = {
    "visit": "int64",
    "arm": "string",
    "spectrograph": "int64",
    "fiberId": "int32",
    "wavelength": "float64",
    "x": "float64",
    "y": "float64",
    "xErr": "float64",
    "yErr": "float64",
    "description": "string",
    "statusType": "string",
    **{f"d{c}{ref.capitalize()}": "float64" for ref in REFERENCES for c in "xy"},
    **{f"dyKms{ref.capitalize()}": "float64" for ref in REFERENCES},
}

#: Columns of ``dmLineResidualSummary`` set by `residualSummary`.
SUMMARY_COLUMNS = ("fitted", "nSpecies", "nSpeciesMeasured")

#: Arms in the order camera sets are named (``brn``, ``bmn``, ``bm``).
_ARM_ORDER = "brmn"
#: Arm of each bit of ``PfsConfig.camMask``: cameras b1 r1 n1 m1 b2 ... (``PfsConfig._allCams``).
_CAM_MASK_ARMS = "brnm" * 4


def robustRms(values: Any) -> float:
    """Return the robust RMS of the finite values: 0.741 times the interquartile range.

    The definition of ``pfs.drp.stella.utils.math.robustRms``, which this
    stack-free module cannot import (rule R5).
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    lower, upper = np.percentile(values, (25.0, 75.0))
    return float(0.741 * (upper - lower))


def cameraSet(pfsConfig: Any, arm: str | None = None) -> str | None:
    """Return the arms a visit read, e.g. ``"brn"``, ``"bmn"``, ``"br"`` or ``"bm"``.

    b-arm offsets from the calibration depend on it: in Runs 25 and 28–30 the b
    cameras sit −0.45 to −0.47 px from ``detectorMap_calib`` when read with m,
    about 0 when read with r and n, and up to +0.11 px when read with r alone.
    It is a population column, nothing more.

    Parameters
    ----------
    pfsConfig : `pfs.datamodel.PfsConfig` or `None`
        Duck-typed: ``camMask`` (``W_CAMMSK``) when non-zero, else ``arms``
        (``ARMS``, which datamodel defaults to ``"brn"`` when the header
        lacks it).
    arm : `str`, optional
        The detector's own arm, always included.

    Returns
    -------
    `str` or `None`
        The arms in ``b, r, m, n`` order; `None` without a pfsConfig.
    """
    if pfsConfig is None:
        return None
    camMask = int(getattr(pfsConfig, "camMask", 0) or 0)
    if camMask:
        arms = {_CAM_MASK_ARMS[bit] for bit in range(len(_CAM_MASK_ARMS)) if camMask & (1 << bit)}
    else:
        arms = set(str(getattr(pfsConfig, "arms", "") or ""))
    if arm:
        arms.add(arm)
    named = "".join(a for a in _ARM_ORDER if a in arms)
    return named or None


def observationType(header: Any) -> str | None:
    """Return the frame's observation type, as ``imageQualityQa`` classifies it.

    Parameters
    ----------
    header : mapping or `None`
        The visit's header (``PfsConfig.header``, or any ``get``): ``W_SEQTYP``
        and ``W_SEQNAM``.

    Returns
    -------
    `str` or `None`
        `pfs.drp.qa.metrics.registry.observationType` of the header's
        sequence: ``arc``, ``trace`` (a quartz), ``dark``, ``bias``,
        ``twilight``, ``allsky`` or ``science`` (``scienceObject`` by its
        sequence name), ``unknown`` when ``W_SEQTYP`` is absent or has no
        measurement of its own; `None` without a header. The values of
        ``iqQaMetrics.obsType``: one classification serves both tasks.
    """
    if header is None:
        return None
    return registry.observationType(*registry.sequenceOf(header))


def frameType(rawHeader: Any, pfsConfigHeader: Any) -> str | None:
    """Return the frame's observation type from the raw header, the pfsConfig's standing in.

    The raw header always carries ``W_SEQTYP``; Run25 and Run26 pfsConfigs do
    not. The pfsConfig's is read only when the raw header has none
    (`pfs.drp.qa.metrics.registry.sequenceOf`): a raw whose sequence type has
    no measurement of its own is ``unknown``, whatever the pfsConfig says.

    Parameters
    ----------
    rawHeader, pfsConfigHeader : mapping or `None`
        The raw exposure's header and ``PfsConfig.header``.

    Returns
    -------
    `str` or `None`
        As `observationType`: ``unknown`` when neither header says, `None`
        only when neither header is at hand.
    """
    if rawHeader is None and pfsConfigHeader is None:
        return None
    return registry.observationType(*registry.sequenceOf(rawHeader, pfsConfigHeader))


def sequenceType(rawHeader: Any, pfsConfigHeader: Any) -> str | None:
    """Return the frame's IIC sequence type, by the headers `frameType` reads; `None` when neither has one."""
    return registry.sequenceOf(rawHeader, pfsConfigHeader)[0] or None


def addObsType(metrics: pd.DataFrame, kinds: pd.DataFrame | None) -> pd.DataFrame:
    """Return ``metrics`` with ``obsType`` filled from ``kinds`` where it is missing, null or ``unknown``.

    Tables stored before ``obsType`` was a column, or by a task
    whose header lacked ``W_SEQTYP`` (Run25 and Run26 pfsConfigs, before the
    raw header was read), have it from ``iqQaMetrics``, which classifies the
    same frame from the calexp's header.

    Parameters
    ----------
    metrics : `pandas.DataFrame`
        Rows with ``visit``, ``arm`` and ``spectrograph``.
    kinds : `pandas.DataFrame` or `None`
        Rows with the same keys and ``obsType``; `None` leaves ``metrics`` as
        it is.
    """
    if kinds is None or "obsType" not in kinds.columns:
        return metrics
    keys = ["visit", "arm", "spectrograph"]
    lookup = kinds[[*keys, "obsType"]].drop_duplicates(keys).rename(columns={"obsType": "_obsType"})
    merged = metrics.merge(lookup, on=keys, how="left")
    merged.index = metrics.index
    if "obsType" in merged.columns:
        known = merged["obsType"].notna() & (merged["obsType"] != "unknown")
        merged["obsType"] = merged["obsType"].where(known, merged["_obsType"])
    else:
        merged["obsType"] = merged["_obsType"]
    return merged.drop(columns="_obsType")


def lineResiduals(
    lines: pd.DataFrame, references: Mapping[str, Any], badStatus: int = BAD_STATUS
) -> pd.DataFrame:
    """Return each line's residual from each reference detectorMap.

    Parameters
    ----------
    lines : `pandas.DataFrame`
        ``lines`` (``ArcLineSet.data``): ``fiberId``, ``wavelength``, ``x``,
        ``y``, ``flag``, ``status``, ``description``; ``xErr`` and ``yErr``
        are copied when present.
    references : mapping [`str`, `pfs.drp.stella.DetectorMap` or `None`]
        The detectorMaps by `REFERENCES` name; one that is absent or `None`
        gives NaN residuals. Duck-typed: ``fiberId``, vectorised
        ``getXCenter(fiberId, y)``, ``findPoint(fiberId, wavelength)``
        (an ``(N, 2)`` array) and ``getDispersion(fiberId, wavelength)``
        (nm per pixel; one without it gives NaN in km/s).
    badStatus : `int`, optional
        Status bits that exclude a line, as ``fitDetectorMap``'s ``lineFlags``.

    Returns
    -------
    `pandas.DataFrame`
        One row per line measured: good (unflagged, no ``badStatus`` bit,
        finite position, and a finite wavelength for a lamp line), with a
        finite residual against some reference (a detectorMap predicts NaN
        off the detector, and nothing for a fiber it lacks), and marked by the
        visit's fit; or, when the fit marked none, every such line. Columns
        ``fiberId``, ``wavelength``, ``x``, ``y``, ``xErr``, ``yErr``,
        ``description``, ``statusType`` (``USED``, ``RESERVED`` or
        `UNFITTED`), and ``dx<Ref>``, ``dy<Ref>`` per reference
        (``dxCalib``, ``dyVisit``, ...), measured minus reference, in pixels;
        then ``dyKms<Ref>``, ``dy<Ref>`` in km/s by that reference's
        dispersion at the line. ``dy`` is NaN for trace centroids.
    """
    num = len(lines)
    fiberId = lines["fiberId"].to_numpy(dtype=np.int32)
    x, y = lines["x"].to_numpy(dtype=float), lines["y"].to_numpy(dtype=float)
    description = lines["description"].astype(str).to_numpy()
    wavelength = (
        lines["wavelength"].to_numpy(dtype=float) if "wavelength" in lines.columns else np.full(num, np.nan)
    )
    status = lines["status"].to_numpy(dtype=np.int64) if "status" in lines.columns else np.zeros(num, int)
    isTrace = description == TRACE

    good = ~lines["flag"].to_numpy(dtype=bool)
    good &= (status & badStatus) == 0
    good &= np.isfinite(x) & np.isfinite(y)
    good &= isTrace | np.isfinite(wavelength)

    columns: dict[str, np.ndarray] = {}
    velocities: dict[str, np.ndarray] = {}
    measured = np.zeros(num, dtype=bool)
    for name in REFERENCES:
        dx, dy, dyKms = _residuals(references.get(name), fiberId, x, y, wavelength, isTrace, good)
        columns[f"dx{name.capitalize()}"] = dx
        columns[f"dy{name.capitalize()}"] = dy
        velocities[f"dyKms{name.capitalize()}"] = dyKms
        # The component a line measures: a NaN prediction would count as a line with no value.
        measured |= np.where(isTrace, np.isfinite(dx), np.isfinite(dy))
    good &= measured

    # USED wins over RESERVED, as in dmResiduals; a fit never sets both.
    statusType = np.where(status & _USED_BIT, USED, np.where(status & _RESERVED_BIT, RESERVED, ""))
    marked = statusType != ""
    if (good & marked).any():
        good &= marked
    else:
        statusType = np.full(num, UNFITTED)

    def column(name: str) -> np.ndarray:
        return lines[name].to_numpy(dtype=float) if name in lines.columns else np.full(num, np.nan)

    frame = {
        "fiberId": fiberId,
        "wavelength": wavelength,
        "x": x,
        "y": y,
        "xErr": column("xErr"),
        "yErr": column("yErr"),
        "description": description,
        "statusType": statusType,
        **columns,
        **velocities,
    }
    return pd.DataFrame({key: value[good] for key, value in frame.items()})


def _residuals(
    detectorMap: Any,
    fiberId: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    wavelength: np.ndarray,
    isTrace: np.ndarray,
    good: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(dx, dy, dyKms)`` of the ``good`` lines from one detectorMap; NaN elsewhere.

    ``dx`` and ``dy`` are in pixels; ``dyKms`` is ``dy`` in km/s, by the detectorMap's dispersion at each line.
    """
    dx = np.full(len(fiberId), np.nan)
    dy = np.full(len(fiberId), np.nan)
    dyKms = np.full(len(fiberId), np.nan)
    if detectorMap is None:
        return dx, dy, dyKms
    # getXCenter raises on a fiber a splined detectorMap lacks.
    use = good & np.isin(fiberId, np.asarray(detectorMap.fiberId))
    traces = use & isTrace
    if traces.any():
        dx[traces] = x[traces] - np.asarray(
            detectorMap.getXCenter(np.ascontiguousarray(fiberId[traces]), np.ascontiguousarray(y[traces])),
            dtype=float,
        )
    lamps = use & ~isTrace
    if lamps.any():
        points = np.asarray(
            detectorMap.findPoint(
                np.ascontiguousarray(fiberId[lamps]), np.ascontiguousarray(wavelength[lamps])
            ),
            dtype=float,
        )
        dx[lamps] = x[lamps] - points[:, 0]
        dy[lamps] = y[lamps] - points[:, 1]
        dyKms[lamps] = dy[lamps] * _kmsPerPixel(detectorMap, fiberId[lamps], wavelength[lamps])
    return dx, dy, dyKms


def _kmsPerPixel(detectorMap: Any, fiberId: np.ndarray, wavelength: np.ndarray) -> np.ndarray:
    """Return the velocity a pixel of y spans at each line, km/s: ``c * dispersion / wavelength``.

    The dispersion is the detectorMap's ``getDispersion(fiberId, wavelength)``, nm per pixel: the wavelength
    gained per pixel of y, so negative where wavelength falls with y. NaN where there is none: a detectorMap
    without ``getDispersion``, or a line at which it predicts nothing.
    """
    getDispersion = getattr(detectorMap, "getDispersion", None)
    if getDispersion is None:
        return np.full(len(fiberId), np.nan)
    dispersion = np.asarray(
        getDispersion(np.ascontiguousarray(fiberId), np.ascontiguousarray(wavelength)), dtype=float
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = _C_KMS * dispersion / wavelength
    return np.where(np.isfinite(scale), scale, np.nan)


def lineTable(
    residuals: pd.DataFrame, dataId: Mapping[str, Any], maxTraceRowsPerFiber: int = 0
) -> pd.DataFrame:
    """Return ``dmLineResidualData``: `lineResiduals` with the detector, in `LINE_COLUMNS`.

    A fit can keep millions of trace rows (twilight b3/b4 kept about 2
    million), so the trace centroids may be sampled: those the fit used, and
    those it held back (``RESERVED``), each to at most ``maxTraceRowsPerFiber``
    per fiber. Lamp and sky lines, and ``UNFITTED`` rows, are always kept
    whole. Only the stored table is sampled, never the statistics, so a trace
    statistic recomputed from the table is an estimate of the stored one.

    Parameters
    ----------
    residuals : `pandas.DataFrame`
        `lineResiduals`.
    dataId : mapping
        ``visit``, ``arm``, ``spectrograph``.
    maxTraceRowsPerFiber : `int`, optional
        Most ``USED``, and most ``RESERVED``, trace rows kept per fiber,
        evenly spaced in y; 0 keeps them all.

    Returns
    -------
    `pandas.DataFrame`
        `LINE_COLUMNS`, in the order of ``residuals``; empty, with the same
        columns, when there are no lines.
    """
    if maxTraceRowsPerFiber > 0:
        residuals = residuals[_sampleTraces(residuals, maxTraceRowsPerFiber)]
    frame = residuals.assign(visit=dataId["visit"], arm=dataId["arm"], spectrograph=dataId["spectrograph"])
    return frame.reindex(columns=list(LINE_COLUMNS)).astype(LINE_COLUMNS)


def _sampleTraces(residuals: pd.DataFrame, maxRows: int) -> np.ndarray:
    """Return which rows to keep: at most ``maxRows`` of each fiber's USED, and RESERVED, trace rows; all others.

    Each fiber's rows of one status type are kept evenly spaced in y.
    """
    keep = np.ones(len(residuals), dtype=bool)
    sampled = (
        (residuals["description"] == TRACE) & residuals["statusType"].isin((USED, RESERVED))
    ).to_numpy()
    if not sampled.any():
        return keep
    traces = residuals[sampled]
    position = np.flatnonzero(sampled)
    # Each row's rank in y within its fiber and status type, and that group's row count.
    groups = traces.groupby(["fiberId", "statusType"])["y"]
    rank = groups.rank(method="first").to_numpy(dtype=int) - 1
    count = groups.transform("size").to_numpy(dtype=int)
    # Keep the ranks nearest maxRows evenly spaced points, as np.linspace(0, count - 1, maxRows) would.
    # The point a rank falls nearest, capped at the last: with one point, both ends would round to it.
    step = (count - 1) / max(maxRows - 1, 1)
    point = np.minimum(np.round(rank / np.where(step > 0, step, 1)), maxRows - 1)
    nearest = np.round(point * step)
    keep[position] = (count <= maxRows) | (rank == nearest)
    return keep


def residualShape(x: Any, y: Any, dx: Any, center: tuple[float, float]) -> tuple[float, float]:
    """Return how the x residuals vary across the detector: their stretch and curvature in x.

    The residuals are fitted with ``dx = c + a u + b v + q u^2``, where ``u``
    and ``v`` are the x and y of each line from ``center``, in units of 1000
    pixels. The offset ``c`` and the term in y take up a shift and a rotation,
    so that ``a`` and ``q`` do not depend on them. Lines more than 4 times the
    scatter from the fit are left out, over 5 passes; the scatter is the robust
    RMS (rule R5).

    Parameters
    ----------
    x, y : array-like
        Measured positions of the lines, pixels.
    dx : array-like
        Their x residuals from the reference, measured minus reference, pixels.
    center : `tuple` [`float`, `float`]
        The middle of the detector, ``(x, y)`` in pixels. ``a`` is the slope
        there, so it must be the same point for every exposure of a camera.

    Returns
    -------
    stretchX : `float`
        ``a``, pixels per 1000 pixels: positive when lines sit further from
        the middle of the detector in x than the reference puts them.
    curvatureX : `float`
        ``q``, pixels per 1000 pixels squared.
        Both are NaN with fewer than `MIN_SHAPE_LINES` finite lines, in the
        fit or left in it, or when those lines do not tell the offset, the
        stretch and the curvature apart (`_MAX_SHAPE_CONDITION`): lines at two
        positions in x, on a few neighboring fibers, or all to one side of the
        middle of the detector.
    """
    x, y, dx = (np.asarray(values, dtype=float) for values in (x, y, dx))
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(dx)
    if good.sum() < MIN_SHAPE_LINES:
        return np.nan, np.nan
    x, y, dx = x[good], y[good], dx[good]
    u = (x - center[0]) / _SHAPE_UNIT
    design = np.column_stack([np.ones_like(u), u, (y - center[1]) / _SHAPE_UNIT, u * u])
    keep = np.abs(dx - np.median(dx)) <= 10.0 * max(robustRms(dx), 1e-3)
    solution = np.full(4, np.nan)
    for _ in range(5):
        if keep.sum() < MIN_SHAPE_LINES:
            return np.nan, np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            condition = np.linalg.cond(design[keep][:, [0, 1, 3]])
        if not condition <= _MAX_SHAPE_CONDITION:
            return np.nan, np.nan
        # Least squares through the normal equations; lstsq, so that lines on one row (no extent in y,
        # where the offset and the term in y cannot be told apart) still give the terms in x.
        normal = design[keep].T @ design[keep]
        solution = np.linalg.lstsq(normal, design[keep].T @ dx[keep], rcond=None)[0]
        residual = dx - design @ solution
        keep = np.abs(residual) <= 4.0 * max(robustRms(residual[keep]), 1e-6)
    return float(solution[1]), float(solution[3])


def speciesResiduals(
    residuals: pd.DataFrame,
    minLines: int,
    litFibers: set[int] | None = None,
    center: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Return the residual statistics of each species, per reference and ``statusType``.

    Parameters
    ----------
    residuals : `pandas.DataFrame`
        `lineResiduals`.
    minLines : `int`
        Fewest lines a species needs, in each set, for its statistics; below
        it they are NaN (not measured).
    litFibers : `set` [`int`], optional
        The fibers the pfsConfig lights (``imageQualityQa.litFibers``);
        ``linesPerFiber`` is NaN without them, or when none is lit.
    center : `tuple` [`float`, `float`], optional
        The middle of the detector, ``(x, y)`` in pixels, for `residualShape`;
        the `SHAPE_METRICS` are NaN without it.

    Returns
    -------
    `pandas.DataFrame`
        One row per reference (`REFERENCES` order), species (sorted) and
        ``statusType`` (`STATUS_TYPES` order, or `UNFITTED` alone):
        ``reference``, ``description``, ``statusType``, ``nLines`` (lines
        with a residual against that reference in the component the species
        measures: x for trace centroids, y for lamp lines), ``linesPerFiber``
        (of those, the lines on lit fibers per lit fiber), and the
        `RESIDUAL_METRICS`; the y statistics are NaN for trace centroids.
        ``medianDeltaYKms`` is the median of the lines' ``dyKms<Ref>``, NaN
        when fewer than ``minLines`` of them have one, or when ``residuals``
        lacks the column (a ``dmLineResidualData`` stored before it). The
        `SHAPE_METRICS` (`residualShape` of the x residuals) are measured on
        the ``BOTH`` set, or the `UNFITTED` one, of a species with at least
        ``minLines`` lines, and NaN on the others.
    """
    rows = []
    unfitted = (residuals["statusType"] == UNFITTED).any()
    for reference in REFERENCES:
        suffix = reference.capitalize()
        for description, group in residuals.groupby("description", sort=True):
            isTrace = description == TRACE
            primary = group[f"dx{suffix}" if isTrace else f"dy{suffix}"]
            group = group[np.isfinite(primary.to_numpy(dtype=float))]
            if unfitted:
                sets = [(UNFITTED, group)]
            else:
                sets = [(BOTH, group)] + [(s, group[group["statusType"] == s]) for s in (USED, RESERVED)]
            for statusType, lines in sets:
                nLines = len(lines)
                row = {
                    "reference": reference,
                    "description": description,
                    "statusType": statusType,
                    "nLines": nLines,
                    "linesPerFiber": np.nan,
                }
                if litFibers:
                    row["linesPerFiber"] = float(lines["fiberId"].isin(litFibers).sum()) / len(litFibers)
                for metric, component in RESIDUAL_METRICS.items():
                    column = f"{_LINE_VALUES[metric]}{suffix}"
                    values = lines[column].to_numpy(dtype=float) if column in lines.columns else np.empty(0)
                    values = values[np.isfinite(values)]
                    # Too few lines, or too few with a value: a line with no dispersion has no km/s.
                    if values.size < max(minLines, 1) or (isTrace and component == "y"):
                        row[metric] = np.nan
                    elif metric.startswith("median"):
                        row[metric] = float(np.median(values))
                    else:
                        row[metric] = robustRms(values)
                shape = (np.nan, np.nan)
                if center is not None and statusType in (BOTH, UNFITTED) and nLines >= minLines:
                    shape = residualShape(lines["x"], lines["y"], lines[f"dx{suffix}"], center)
                row |= dict(zip(SHAPE_METRICS, shape, strict=True))
                rows.append(row)
    columns = ["reference", "description", "statusType", *_COUNT_METRICS, *RESIDUAL_METRICS, *SHAPE_METRICS]
    return pd.DataFrame(rows, columns=columns).astype({"nLines": "int64"})


def residualSummary(species: pd.DataFrame, minLines: int) -> dict[str, Any]:
    """Return what a detector's ``dmLineResidualSummary`` row says of the measurement: no verdict.

    Parameters
    ----------
    species : `pandas.DataFrame`
        `speciesResiduals`.
    minLines : `int`
        As given to `speciesResiduals`.

    Returns
    -------
    `dict`
        `SUMMARY_COLUMNS`. ``fitted`` is false when the visit's fit marked
        no line (`UNFITTED`). ``nSpecies`` counts the species with a line
        against the calibration (its ``BOTH`` or ``UNFITTED`` rows), and
        ``nSpeciesMeasured`` those of them with ``minLines`` lines: 0 when
        nothing against the calibration was measurable.
    """
    calib = species[(species["reference"] == CALIB) & species["statusType"].isin((BOTH, UNFITTED))]
    return {
        "fitted": not (species["statusType"] == UNFITTED).any(),
        "nSpecies": len(calib),
        "nSpeciesMeasured": int((calib["nLines"] >= minLines).sum()),
    }


def wideResiduals(
    metrics: pd.DataFrame,
    reference: str,
    statusTypes: Sequence[str],
    summary: pd.DataFrame | None = None,
    kinds: pd.DataFrame | None = None,
    excludeCalibInputs: bool = False,
) -> pd.DataFrame:
    """Return ``dmLineResidualMetrics`` rows of one reference as one row per detector and species.

    The long table pivoted on ``metric``: a column per statistic, the form
    of the test fixtures made from stored tables.
    `pfs.drp.qa.metrics.gate.longLines` turns it back.

    Parameters
    ----------
    metrics : `pandas.DataFrame`
        ``dmLineResidualMetrics`` rows (`RESIDUAL_COLUMNS`), of any number of
        detectors.
    reference : `str`
        `CALIB` or `VISIT`: the rows kept.
    statusTypes : sequence of `str`
        The ``statusType`` values kept: ``(BOTH, UNFITTED)`` for the drift
        against the calibration, ``(RESERVED,)`` for the scatter the adjusted
        map leaves.
    summary : `pandas.DataFrame`, optional
        ``dmLineResidualSummary`` rows of the same detectors: adds the
        calibration columns (``calibId``, ``calibRun``, ``calibCreated``,
        ``calibFirstVisit``, ``calibLastVisit``, those present).
    kinds : `pandas.DataFrame`, optional
        A table with ``visit``, ``arm``, ``spectrograph`` and ``obsType`` or
        ``seqName``, e.g. ``iqQaMetrics``: adds ``seqName``, which names the
        lamp of an arc, and fills ``obsType`` where the stored rows lack it
        (`addObsType`: tables made before it was a column).
    excludeCalibInputs : `bool`, optional
        Drop the detectors whose visit lies within the input visits of the
        calibration they were measured against (``calibFirstVisit`` to
        ``calibLastVisit``, inclusive): a calibration's own inputs sit at zero
        against it by construction, and their adjusted maps are fitted to the
        lines the calibration was. Needs ``summary``.

    Returns
    -------
    `pandas.DataFrame`
        ``visit``, ``arm``, ``spectrograph``, ``cameraSet``, ``obsType`` (when
        stored), ``reference``, ``description``, ``statusType``, a column per
        metric (``nLines``, ``linesPerFiber``, `RESIDUAL_METRICS` and
        `SHAPE_METRICS`, NaN where the species measures no such component, or
        the stored table has no such metric: one made before
        ``medianDeltaYKms``, or before the shape), then the calibration and
        kind columns; sorted by detector and species.

    Raises
    ------
    ValueError
        If ``excludeCalibInputs`` without ``summary``.
    """
    if excludeCalibInputs and summary is None:
        raise ValueError("excludeCalibInputs needs the summary, which holds each calibration's input visits")
    keys = ["visit", "arm", "spectrograph"]
    stored = ["obsType"] if "obsType" in metrics.columns else []
    index = [*keys, "cameraSet", *stored, "reference", "description", "statusType"]
    columns = [*index, *_COUNT_METRICS, *RESIDUAL_METRICS, *SHAPE_METRICS]
    rows = metrics[(metrics["reference"] == reference) & metrics["statusType"].isin(tuple(statusTypes))]
    if rows.empty:
        wide = pd.DataFrame(columns=columns)
    else:
        # pivot, not pivot_table: a detector with no pfsConfig has a null cameraSet, which a groupby drops.
        wide = rows.pivot(index=index, columns="metric", values="value").reset_index()
        wide.columns.name = None
        wide = wide.reindex(columns=columns)
    if summary is not None:
        calibColumns = [
            column
            for column in ("calibId", "calibRun", "calibCreated", "calibFirstVisit", "calibLastVisit")
            if column in summary
        ]
        wide = wide.merge(summary[[*keys, *calibColumns]].drop_duplicates(keys), on=keys, how="left")
        if excludeCalibInputs:
            first = pd.to_numeric(wide["calibFirstVisit"], errors="coerce")
            last = pd.to_numeric(wide["calibLastVisit"], errors="coerce")
            own = first.notna() & last.notna() & (wide["visit"] >= first) & (wide["visit"] <= last)
            wide = wide[~own.to_numpy()]
    if kinds is not None:
        wide = addObsType(wide, kinds)
        if "seqName" in kinds:
            wide = wide.merge(kinds[[*keys, "seqName"]].drop_duplicates(keys), on=keys, how="left")
    return wide.sort_values([*keys, "description"], ignore_index=True)


def longResiduals(
    species: pd.DataFrame,
    dataId: Mapping[str, Any],
    camera: str | None = None,
    obsType: str | None = None,
    seqType: str | None = None,
) -> pd.DataFrame:
    """Return ``dmLineResidualMetrics``: one row per reference, species, ``statusType`` and metric.

    Each has rows for ``nLines``, ``linesPerFiber`` and the statistics of the
    components the species measures (x for trace centroids; x and y, with
    ``medianDeltaYKms``, for lamp and sky lines), NaN when it has too few
    lines; and, on the ``BOTH`` or `UNFITTED` set, for the `SHAPE_METRICS`.
    No row carries a verdict: `pfs.drp.qa.metrics.gate` judges them.

    Parameters
    ----------
    species : `pandas.DataFrame`
        `speciesResiduals`.
    dataId : mapping
        ``visit``, ``arm``, ``spectrograph``.
    camera : `str`, optional
        `cameraSet`.
    obsType : `str`, optional
        `observationType`.
    seqType : `str`, optional
        `sequenceType`.

    Returns
    -------
    `pandas.DataFrame`
        `RESIDUAL_COLUMNS`; empty, with the same columns, when there are no species.
    """
    rows = []
    for record in species.to_dict("records"):
        reference, description = record["reference"], record["description"]
        components = "x" if description == TRACE else "xy"
        metrics = [*_COUNT_METRICS, *(m for m, c in RESIDUAL_METRICS.items() if c in components)]
        if record["statusType"] in (BOTH, UNFITTED):
            metrics += [metric for metric in SHAPE_METRICS if metric in record]
        for metric in metrics:
            rows.append(
                {
                    "visit": dataId["visit"],
                    "arm": dataId["arm"],
                    "spectrograph": dataId["spectrograph"],
                    "cameraSet": camera,
                    "obsType": obsType,
                    "seqType": seqType,
                    "reference": reference,
                    "description": description,
                    "statusType": record["statusType"],
                    "metric": metric,
                    "value": float(record[metric]),
                }
            )
    return pd.DataFrame(rows, columns=list(RESIDUAL_COLUMNS)).astype(RESIDUAL_COLUMNS)
