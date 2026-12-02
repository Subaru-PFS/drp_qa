"""The QA numbers, verdicts and normal values as qadb rows.

Each numbers table of qadb mirrors one table of numbers, column for column with
the names in snake_case (`snakeCase`), keyed by the processing (a collection and
Butler RUN: ``data_processing_pipe2d``), the visit and the camera (``b1``): the
tasks' Butler tables, and the twilight metrics the loader computes once a
sequence is complete. ``qa_gate`` holds the one verdict per image
(`pfs.drp.qa.metrics.gate`), and ``qa_normal_value`` each camera's normal
values (`pfs.drp.qa.metrics.normalValues`). No numbers table holds a verdict.

One numbers table is not keyed by the image: ``fiber_profiles_qa_fiber``, the
per-fiber rows of a ``fiberProfiles`` calibration, is keyed by the collection,
the detector and the calibration, which every quartz of a run shares.

Nothing here touches a database: every function takes and returns
`pandas.DataFrame`, with Python scalars and `None` for missing values, ready
for `pfs.drp.qa.qadb.writer`.

The tables are ``spt_qa_database``'s (its ``qadb.models``); a column added to a
Butler table reaches qadb only once both that schema and the spec here name it.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "DETECTOR_HEALTH",
    "FIBER_PROFILES",
    "IMAGE_KEYS",
    "IMAGE_QUALITY",
    "IMAGE_QUALITY_SPECIES",
    "KEYS",
    "LINE_RESIDUAL",
    "LINE_RESIDUAL_METRIC",
    "NORMAL_VALUE",
    "NORMAL_VALUE_KEYS",
    "PROFILE_FIBER",
    "PROFILE_FIBER_COLUMNS",
    "PROFILE_FIBER_KEYS",
    "PROFILE_SWATH",
    "PROFILE_SWATH_COLUMNS",
    "PROFILE_SWATH_KEYS",
    "QA_GATE",
    "SLIT_OFFSET_CONFIRMED_COLUMNS",
    "SLIT_OFFSET_CONFIRMED_KEYS",
    "TWILIGHT_QA",
    "TableSpec",
    "cameraName",
    "gateRows",
    "imageRows",
    "normalValueFrame",
    "normalValueRows",
    "profileFiberFrame",
    "profileFiberRows",
    "profileSwathFrame",
    "profileSwathRows",
    "slitOffsetConfirmedFrame",
    "slitOffsetConfirmedRows",
    "snakeCase",
]

#: Key columns of every per-image table.
KEYS = ("processing_id", "pfs_visit_id", "camera_name")

#: Columns identifying an image in a Butler table.
IMAGE_KEYS = ("visit", "arm", "spectrograph")

_ACRONYM = re.compile(r"([A-Z]+)([A-Z][a-z])")
_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")


def snakeCase(name: str) -> str:
    """Return a Butler column name as a qadb column name.

    ``medFwhm`` is ``med_fwhm``, ``pctLowSN`` is ``pct_low_sn`` and
    ``fitReservedXRms`` is ``fit_reserved_x_rms``; a name already in snake_case
    is unchanged.
    """
    return _BOUNDARY.sub(r"\1_\2", _ACRONYM.sub(r"\1_\2", name)).lower()


def cameraName(arm: Any, spectrograph: Any) -> str:
    """Return the camera name of an arm and spectrograph, e.g. ``b1``."""
    return f"{arm}{int(spectrograph)}"


@dataclass(frozen=True)
class TableSpec:
    """A qadb table mirroring a Butler table.

    Parameters
    ----------
    name : `str`
        The qadb table.
    source : `str`
        The Butler dataset type.
    columns : mapping [`str`, `str`]
        The Butler columns copied, in order, with the type each is stored as:
        ``int``, ``float``, ``bool``, ``str`` or ``datetime`` (anything
        `pandas.to_datetime` reads; null when it doesn't). The qadb column is
        `snakeCase` of the Butler column.
    extraKeys : `tuple` [`str`, ...], optional
        Butler columns that, with `KEYS`, identify a row of a long table;
        stored as strings.
    renames : `tuple` [`tuple` [`str`, `str`], ...], optional
        Butler columns whose qadb column is not their `snakeCase`, as
        ``(butlerColumn, qadbColumn)`` pairs.
    """

    name: str
    source: str
    columns: Mapping[str, str]
    extraKeys: tuple[str, ...] = ()
    renames: tuple[tuple[str, str], ...] = ()

    def qadbColumn(self, column: str) -> str:
        """Return the qadb column of a Butler column."""
        return dict(self.renames).get(column) or snakeCase(column)

    @property
    def keys(self) -> tuple[str, ...]:
        """The qadb key columns."""
        return (*KEYS, *(self.qadbColumn(key) for key in self.extraKeys))

    @property
    def qadbColumns(self) -> tuple[str, ...]:
        """Every qadb column, keys first."""
        return (*self.keys, *(self.qadbColumn(column) for column in self.columns))


IMAGE_QUALITY = TableSpec(
    "image_quality_qa",
    "iqQaMetrics",
    {
        "spectrograph": "int",
        "arm": "str",
        "obsType": "str",
        "seqName": "str",
        "seqType": "str",
        "illumination": "str",
        "lamps": "str",
        "traceOnly": "bool",
        "medFwhm": "float",
        "medDxCenter": "float",
        "dxCenterRms": "float",
        "pctFlagged": "float",
        "pctLowSN": "float",
        "pctMeasFail": "float",
        "nLines": "int",
        "linesPerFiber": "float",
        "nLitFibers": "int",
        "nFibers": "int",
        "nTraceRows": "int",
        "nSaturatedLines": "int",
        "pctSaturatedPixels": "float",
        "calexpRun": "str",
    },
)

IMAGE_QUALITY_SPECIES = TableSpec(
    "image_quality_qa_species", "iqQaSpeciesMetrics", {"value": "float"}, extraKeys=("description", "metric")
)

#: ``detector_health_qa``: the reduction's detector statistics, long format. Keyed by the
#: image, the amplifier (empty for a whole-detector statistic, as on the n arm) and the
#: metric. Stored, not judged: no check reads it. Its rows do not belong to an image-quality
#: row, so it is loaded on its own rather than as a long partner of a per-image table.
DETECTOR_HEALTH = TableSpec(
    "detector_health_qa", "reductionStats", {"value": "float"}, extraKeys=("amplifier", "metric")
)

#: ``fiber_profiles_qa``: the detector metrics of the ``fiberProfiles`` calibration in force on a quartz
#: image, long format, with the calibration they are of (``calib_visit0``, ``calib_run``). Its rows key to
#: the image, so it is loaded on its own, as ``detector_health_qa`` is.
FIBER_PROFILES = TableSpec(
    "fiber_profiles_qa",
    "fiberProfilesQaMetrics",
    {"value": "float", "calibVisit0": "int", "calibRun": "str"},
    extraKeys=("metric",),
)

LINE_RESIDUAL = TableSpec(
    "dm_line_residual_qa",
    "dmLineResidualSummary",
    {
        "spectrograph": "int",
        "arm": "str",
        "cameraSet": "str",
        "obsType": "str",
        "seqType": "str",
        "fitted": "bool",
        "nSpecies": "int",
        "nSpeciesMeasured": "int",
        "calibId": "str",
        "calibRun": "str",
        "calibCreated": "datetime",
        "calibFirstVisit": "int",
        "calibLastVisit": "int",
    },
)

LINE_RESIDUAL_METRIC = TableSpec(
    "dm_line_residual_qa_metric",
    "dmLineResidualMetrics",
    {"value": "float"},
    extraKeys=("reference", "description", "statusType", "metric"),
)

TWILIGHT_QA = TableSpec(
    "twilight_qa",
    "twilightMetrics",
    {
        "spectrograph": "int",
        "arm": "str",
        "sequence": "int",
        "seqName": "str",
        "nExposures": "int",
        "snr": "float",
        "brightness": "float",
        "tooFaint": "bool",
        "nReference": "int",
        "noise": "float",
        "satFraction": "float",
        "nMeasured": "int",
        "twilightLevelOffset": "float",
        "twilightResidRms": "float",
        "twilightPatch": "float",
        "twilightArmMean": "float",
        "twilightArmHalfDiff": "float",
    },
    renames=(("sequence", "iic_sequence_id"),),
)

#: ``qa_gate``: the gate's verdict on an image, the check that decided it, and why.
QA_GATE = (*KEYS, "frame_type", "qa_status", "qa_decided_by", "qa_reason", "mode", "decided_at")

#: ``qa_normal_value``: by qadb column, the column of `pfs.drp.qa.metrics.normalValues.NORMAL_COLUMNS`.
NORMAL_VALUE = {
    "collection_name": "collection",
    "metric": "metric",
    "camera": "camera",
    "frame_type": "frameType",
    "selector": "selector",
    "valid_from": "validFrom",
    "value": "value",
    "n_frames": "count",
    "source_visits": "sourceVisits",
    "accepted_by": "acceptedBy",
    "accepted_at": "acceptedAt",
    "reason": "reason",
}

#: What identifies a ``qa_normal_value`` row: storing the same key again replaces it.
NORMAL_VALUE_KEYS = ("collection_name", "metric", "camera", "frame_type", "selector", "valid_from")

_NORMAL_TYPES = {"valid_from": "int", "value": "float", "n_frames": "int", "accepted_at": "datetime"}


def _scalar(value: Any, dtype: str) -> Any:
    """Return ``value`` as a Python ``dtype`` scalar, or `None` when missing or not finite."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    if dtype == "int":
        return int(value)
    if dtype == "float":
        return float(value)
    if dtype == "bool":
        return bool(value)
    if dtype == "datetime":
        when = pd.to_datetime(value, errors="coerce")
        return None if pd.isna(when) else when.to_pydatetime()
    if isinstance(value, list | tuple):
        return ",".join(str(item) for item in value)
    return str(value)


def _column(frame: pd.DataFrame, name: str, dtype: str) -> list[Any]:
    """Return a Butler column as Python scalars, all `None` when the table lacks it."""
    if name not in frame.columns:
        return [None] * len(frame)
    return [_scalar(value, dtype) for value in frame[name].to_numpy(dtype=object)]


def _processingIds(frame: pd.DataFrame, processingId: int | Mapping[str, int]) -> list[int]:
    """Return each row's processing: one id, or the id of the row's ``run``."""
    if isinstance(processingId, Mapping):
        if "run" not in frame.columns:
            raise ValueError("A mapping of processing ids by run needs a 'run' column")
        return [int(processingId[run]) for run in frame["run"]]
    return [int(processingId)] * len(frame)


def imageRows(frame: pd.DataFrame, spec: TableSpec, processingId: int | Mapping[str, int]) -> pd.DataFrame:
    """Return a Butler table's rows as rows of its qadb table.

    Parameters
    ----------
    frame : `pandas.DataFrame`
        Rows of ``spec.source``, with `IMAGE_KEYS` (and ``run`` when
        ``processingId`` is a mapping).
    spec : `TableSpec`
        The table.
    processingId : `int` or mapping [`str`, `int`]
        The processing of every row, or of each row's Butler ``run``.

    Returns
    -------
    `pandas.DataFrame`
        ``spec.qadbColumns``, in order, as Python scalars with `None` where the
        Butler table has no value or lacks the column. The row order is kept.
    """
    rows = {
        "processing_id": _processingIds(frame, processingId),
        "pfs_visit_id": _column(frame, "visit", "int"),
        "camera_name": [
            cameraName(arm, spectrograph)
            for arm, spectrograph in zip(frame["arm"], frame["spectrograph"], strict=True)
        ],
    }
    for key in spec.extraKeys:
        rows[spec.qadbColumn(key)] = _column(frame, key, "str")
    for column, dtype in spec.columns.items():
        rows[spec.qadbColumn(column)] = _column(frame, column, dtype)
    return pd.DataFrame(rows, columns=list(spec.qadbColumns), dtype=object)


def gateRows(
    verdicts: pd.DataFrame, processingId: int | Mapping[str, int], mode: str, decidedAt: Any
) -> pd.DataFrame:
    """Return the gate's verdicts as ``qa_gate`` rows.

    Parameters
    ----------
    verdicts : `pandas.DataFrame`
        `pfs.drp.qa.metrics.gate.gate`: `IMAGE_KEYS`, ``frameType``,
        ``qaStatus``, ``qaDecidedBy`` and ``qaReason`` (and ``run`` when
        ``processingId`` is a mapping).
    processingId : `int` or mapping [`str`, `int`]
        As for `imageRows`.
    mode : `str`
        ``realtime``, ``comparison`` or ``backfill``.
    decidedAt : `datetime.datetime`
        When the gate decided.

    Returns
    -------
    `pandas.DataFrame`
        `QA_GATE`, one row per image, in the order given.
    """
    rows = {
        "processing_id": _processingIds(verdicts, processingId),
        "pfs_visit_id": _column(verdicts, "visit", "int"),
        "camera_name": [
            cameraName(arm, spectrograph)
            for arm, spectrograph in zip(verdicts["arm"], verdicts["spectrograph"], strict=True)
        ],
        "frame_type": _column(verdicts, "frameType", "str"),
        "qa_status": _column(verdicts, "qaStatus", "str"),
        "qa_decided_by": _column(verdicts, "qaDecidedBy", "str"),
        "qa_reason": _column(verdicts, "qaReason", "str"),
        "mode": [mode] * len(verdicts),
        "decided_at": [decidedAt] * len(verdicts),
    }
    return pd.DataFrame(rows, columns=list(QA_GATE), dtype=object)


def normalValueRows(normalValues: pd.DataFrame) -> pd.DataFrame:
    """Return normal values (`pfs.drp.qa.metrics.normalValues.NORMAL_COLUMNS`) as ``qa_normal_value`` rows."""
    rows = {
        column: _column(normalValues, source, _NORMAL_TYPES.get(column, "str"))
        for column, source in NORMAL_VALUE.items()
    }
    # A value kept per arm, or with no lamp or species, has an empty selector, not a null: it is part of the key.
    for column in ("frame_type", "selector"):
        rows[column] = [value or "" for value in rows[column]]
    return pd.DataFrame(rows, columns=list(NORMAL_VALUE), dtype=object)


def normalValueFrame(rows: pd.DataFrame) -> pd.DataFrame:
    """Return ``qa_normal_value`` rows as `pfs.drp.qa.metrics.normalValues.NORMAL_COLUMNS`."""
    frame = rows.rename(columns=NORMAL_VALUE)
    return frame.reindex(columns=list(NORMAL_VALUE.values())).reset_index(drop=True)


#: ``fiber_profiles_qa_fiber``: by ``fiberProfilesQaFibers`` column after the calibration's, the type it is
#: stored as. One row per fiber of a calibration, not of an image: every quartz of a run measures the same
#: calibration, so its 600 fibers per detector are kept once, however many quartzes are loaded.
PROFILE_FIBER = {
    "fiberId": "int",
    "calibObsDate": "datetime",
    "nSwath": "int",
    "nMeasured": "int",
    "fwhm": "float",
    "fwhmRange": "float",
    "centroid": "float",
    "wingFrac": "float",
    "wingMax": "float",
    "minimum": "float",
    "variation": "float",
    "maskedFrac": "float",
    "placeholder": "bool",
    "wingExcess": "float",
    "fwhmExcess": "float",
    "replaced": "bool",
    "donors": "str",
}

#: What identifies a ``fiber_profiles_qa_fiber`` row: the collection whose quartzes measured it, the detector,
#: the calibration (the first visit it was built from and the Butler RUN it was read from) and the fiber. Storing
#: the same key again replaces it. The collection is part of it because two collections can measure one
#: calibration with different drp_qa versions, a redo beside the QA actor's: each keeps the rows its own detector
#: metrics were made from.
PROFILE_FIBER_KEYS = ("collection_name", "camera_name", "calib_visit0", "calib_run", "fiber_id")

#: Columns of ``fiber_profiles_qa_fiber``, in order: the key, the image the rows were last loaded from
#: (``processing_id``, ``pfs_visit_id``), then the fiber's statistics.
PROFILE_FIBER_COLUMNS = (
    *PROFILE_FIBER_KEYS,
    "processing_id",
    "pfs_visit_id",
    *(snakeCase(column) for column in PROFILE_FIBER if column != "fiberId"),
)

#: ``fiber_profiles_qa_swath``: its column by ``fiberProfilesQaSwaths`` column after the calibration's and the
#: fiber's. One row per swath of a fiber of a calibration: drp_stella's own statistics
#: (``FiberProfile.calculateStatistics``), which the dashboard's report on a calibration draws. ``row``, ``min``
#: and ``max`` are words of SQL, so the columns are named apart.
PROFILE_SWATH = {
    "row": "swath_row",
    "centroid": "centroid",
    "width": "width",
    "min": "profile_min",
    "max": "profile_max",
    "skew": "skew",
    "r90": "r90",
    "wingFrac": "wing_frac",
    "variation": "variation",
}

#: What identifies a ``fiber_profiles_qa_swath`` row: as `PROFILE_FIBER_KEYS`, and the swath's place up the
#: detector, from 0.
PROFILE_SWATH_KEYS = (*PROFILE_FIBER_KEYS, "swath")

#: Columns of ``fiber_profiles_qa_swath``, in order: the key, the image the rows were last loaded from, then
#: the swath's row and statistics.
PROFILE_SWATH_COLUMNS = (*PROFILE_SWATH_KEYS, "processing_id", "pfs_visit_id", *PROFILE_SWATH.values())

#: Columns of ``slit_offset_confirmed``, in order; the key is `SLIT_OFFSET_CONFIRMED_KEYS`.
SLIT_OFFSET_CONFIRMED_COLUMNS = (
    "run",
    "collection_name",
    "spectrograph",
    "fiber_id",
    "n_arms",
    "arms",
    "max_spatial_resid",
    "max_spectral_resid",
    "created_at",
)

#: What identifies a ``slit_offset_confirmed`` row: storing the same key again replaces it.
SLIT_OFFSET_CONFIRMED_KEYS = ("run", "spectrograph", "fiber_id")

#: Its qadb column by the `crossArmConfirmed` column read back from it.
_SLIT_OFFSET_READ = {
    "run": "run",
    "spectrograph": "spectrograph",
    "fiber_id": "fiberId",
    "n_arms": "nArms",
    "arms": "arms",
    "max_spatial_resid": "maxSpatialResid",
    "max_spectral_resid": "maxSpectralResid",
}


def slitOffsetConfirmedRows(
    confirmed: pd.DataFrame, run: str, collection: str, when: datetime | None = None
) -> pd.DataFrame:
    """Return `pfs.drp.qa.metrics.slitOffsets.crossArmConfirmed` rows as ``slit_offset_confirmed`` rows.

    Parameters
    ----------
    confirmed : `pandas.DataFrame`
        `crossArmConfirmed` output (`CONFIRMED_COLUMNS`).
    run : `str`
        The observing run (the key), e.g. ``run31``.
    collection : `str`
        The ``detectorMap_calib`` collection the offsets came from (provenance).
    when : `datetime.datetime`, optional
        The ``created_at`` stamp; default now, UTC.
    """
    when = when or datetime.now(UTC)
    if confirmed.empty:
        return pd.DataFrame(columns=list(SLIT_OFFSET_CONFIRMED_COLUMNS))
    return pd.DataFrame(
        {
            "run": run,
            "collection_name": collection,
            "spectrograph": confirmed["spectrograph"].astype(int),
            "fiber_id": confirmed["fiberId"].astype(int),
            "n_arms": confirmed["nArms"].astype(int),
            "arms": confirmed["arms"].astype(str),
            "max_spatial_resid": confirmed["maxSpatialResid"].astype(float),
            "max_spectral_resid": confirmed["maxSpectralResid"].astype(float),
            "created_at": when,
        },
        columns=list(SLIT_OFFSET_CONFIRMED_COLUMNS),
    )


def slitOffsetConfirmedFrame(rows: pd.DataFrame) -> pd.DataFrame:
    """Return ``slit_offset_confirmed`` rows as `crossArmConfirmed` columns, with ``run``.

    One frame for every run; group by ``run`` for
    `pfs.drp.qa.metrics.slitOffsets.offsetTrajectory`.
    """
    frame = rows.rename(columns=_SLIT_OFFSET_READ)
    return frame.reindex(columns=list(_SLIT_OFFSET_READ.values())).reset_index(drop=True)


def profileFiberRows(
    fibers: pd.DataFrame, processingId: int | Mapping[str, int], collection: str
) -> pd.DataFrame:
    """Return ``fiberProfilesQaFibers`` rows as ``fiber_profiles_qa_fiber`` rows.

    Parameters
    ----------
    fibers : `pandas.DataFrame`
        Rows of ``fiberProfilesQaFibers``: `IMAGE_KEYS`, ``calibVisit0``, ``calibRun`` and the columns of
        `PROFILE_FIBER` (and ``run`` when ``processingId`` is a mapping). One image's rows per
        calibration: the same fiber of the same calibration given twice is written twice.
    processingId : `int` or mapping [`str`, `int`]
        As for `imageRows`.
    collection : `str`
        The collection the images were loaded from.

    Returns
    -------
    `pandas.DataFrame`
        `PROFILE_FIBER_COLUMNS`, in order, as Python scalars with `None` where there is no value. A
        calibration read without its first visit or its RUN has -1 or an empty string there, not a null:
        both are part of the key.
    """
    rows = {
        "collection_name": [collection] * len(fibers),
        "camera_name": [
            cameraName(arm, spectrograph)
            for arm, spectrograph in zip(fibers["arm"], fibers["spectrograph"], strict=True)
        ],
        "calib_visit0": [-1 if value is None else value for value in _column(fibers, "calibVisit0", "int")],
        "calib_run": [value or "" for value in _column(fibers, "calibRun", "str")],
        "fiber_id": _column(fibers, "fiberId", "int"),
        "processing_id": _processingIds(fibers, processingId),
        "pfs_visit_id": _column(fibers, "visit", "int"),
    }
    for column, dtype in PROFILE_FIBER.items():
        if column != "fiberId":
            rows[snakeCase(column)] = _column(fibers, column, dtype)
    return pd.DataFrame(rows, columns=list(PROFILE_FIBER_COLUMNS), dtype=object)


def profileSwathRows(
    swaths: pd.DataFrame, processingId: int | Mapping[str, int], collection: str
) -> pd.DataFrame:
    """Return ``fiberProfilesQaSwaths`` rows as ``fiber_profiles_qa_swath`` rows.

    Parameters
    ----------
    swaths : `pandas.DataFrame`
        Rows of ``fiberProfilesQaSwaths``: `IMAGE_KEYS`, ``calibVisit0``, ``calibRun``, ``fiberId``,
        ``swath`` and the columns of `PROFILE_SWATH` (and ``run`` when ``processingId`` is a mapping).
        One image's rows per calibration.
    processingId : `int` or mapping [`str`, `int`]
        As for `imageRows`.
    collection : `str`
        The collection the images were loaded from.

    Returns
    -------
    `pandas.DataFrame`
        `PROFILE_SWATH_COLUMNS`, in order, as Python scalars with `None` where there is no value; the
        calibration's first visit and RUN as in `profileFiberRows`.
    """
    rows = {
        "collection_name": [collection] * len(swaths),
        "camera_name": [
            cameraName(arm, spectrograph)
            for arm, spectrograph in zip(swaths["arm"], swaths["spectrograph"], strict=True)
        ],
        "calib_visit0": [-1 if value is None else value for value in _column(swaths, "calibVisit0", "int")],
        "calib_run": [value or "" for value in _column(swaths, "calibRun", "str")],
        "fiber_id": _column(swaths, "fiberId", "int"),
        "swath": _column(swaths, "swath", "int"),
        "processing_id": _processingIds(swaths, processingId),
        "pfs_visit_id": _column(swaths, "visit", "int"),
    }
    for column, name in PROFILE_SWATH.items():
        rows[name] = _column(swaths, column, "float")
    return pd.DataFrame(rows, columns=list(PROFILE_SWATH_COLUMNS), dtype=object)


def profileSwathFrame(rows: pd.DataFrame) -> pd.DataFrame:
    """Return ``fiber_profiles_qa_swath`` rows as ``fiberProfilesQaSwaths`` columns.

    Parameters
    ----------
    rows : `pandas.DataFrame`
        Rows of the table (`PROFILE_SWATH_COLUMNS`).

    Returns
    -------
    `pandas.DataFrame`
        ``arm``, ``spectrograph``, ``calibVisit0``, ``calibRun``, ``visit`` (the image the rows were
        last loaded from), ``fiberId``, ``swath``, then the columns of `PROFILE_SWATH` as floats: what
        `pfs.drp.qa.plotting.fiberProfiles.plotStatistics` and ``plotStatisticsMosaic`` draw.
    """
    camera = rows["camera_name"].astype(str)
    frame = pd.DataFrame(
        {
            "arm": camera.str[0],
            "spectrograph": camera.str[1:].astype("int64"),
            "calibVisit0": rows["calib_visit0"].astype("int64"),
            "calibRun": rows["calib_run"].astype(str),
            "visit": rows["pfs_visit_id"].astype("int64"),
            "fiberId": rows["fiber_id"].astype("int64"),
            "swath": rows["swath"].astype("int64"),
        }
    )
    for column, name in PROFILE_SWATH.items():
        frame[column] = pd.to_numeric(rows[name], errors="coerce").astype("float64")
    return frame.reset_index(drop=True)


def profileFiberFrame(rows: pd.DataFrame) -> pd.DataFrame:
    """Return ``fiber_profiles_qa_fiber`` rows as ``fiberProfilesQaFibers`` columns.

    Parameters
    ----------
    rows : `pandas.DataFrame`
        Rows of the table (`PROFILE_FIBER_COLUMNS`).

    Returns
    -------
    `pandas.DataFrame`
        ``arm``, ``spectrograph``, ``calibVisit0``, ``calibRun``, ``visit`` (the image the rows were
        last loaded from), then the columns of `PROFILE_FIBER`, with floats and booleans as such: what
        `pfs.drp.qa.plotting.fiberProfiles.plotWingExcess` draws.
    """
    camera = rows["camera_name"].astype(str)
    frame = pd.DataFrame(
        {
            "arm": camera.str[0],
            "spectrograph": camera.str[1:].astype("int64"),
            "calibVisit0": rows["calib_visit0"].astype("int64"),
            "calibRun": rows["calib_run"].astype(str),
            "visit": rows["pfs_visit_id"].astype("int64"),
        }
    )
    for column, dtype in PROFILE_FIBER.items():
        values = rows[snakeCase(column)]
        if dtype == "float":
            values = pd.to_numeric(values, errors="coerce").astype("float64")
        elif dtype == "int":
            # The fiber is part of the key; a count the table lacks stays missing.
            values = values.astype("int64") if column == "fiberId" else pd.to_numeric(values).astype("Int64")
        elif dtype == "bool":
            # A null is a fiber whose flag was not stored: not a copy, not a placeholder.
            values = values.map(lambda value: False if pd.isna(value) else bool(value)).astype(bool)
        frame[column] = values.to_numpy()
    return frame.reset_index(drop=True)
