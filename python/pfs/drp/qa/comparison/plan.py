"""Plan a comparison: what is measured, what still needs work, and the ``pipetask`` runs that do it.

Coverage is per detector image: the cameras opdb says took an exposure, joined with what the
Butler holds (`pfs.drp.qa.comparison.butlerQueries.detectorHoldings`). Visits the QA tasks don't
measure are counted, not expanded. A detector image is ``judged`` once the QA tasks have run on it:
they store numbers, and the verdict is given when the numbers are loaded into qadb
(`pfs.drp.qa.metrics.gate`), not here.

The reductions are drp_stella's ``reduceExposure`` with the configuration ``drpActor`` uses for
the sequence type (`drpActorConfig`), and ``cosmicray`` combines the exposures of one sequence
only, as ``drpActor``, which reduces one sequence at a time. Reductions already in
``drpActor/reductions`` and QA results already in the output collection are reused through
``--skip-existing-in``, so re-running a plan after more nights only adds quanta. Detector images
whose reduction failed (`failedQuanta`, read from the ``pipetask`` logs) are ``failed``, not
rescheduled: the same exposure fails the same way every time.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import pandas as pd

from pfs.drp.qa.comparison.classify import NOT_MEASURED_TYPES, shakaColumn
from pfs.drp.qa.comparison.reduction import (
    MEASURE_LABELS,
    MEASURE_PIPELINE,
    REDUCE_LABELS,
    REDUCE_PIPELINE,
    cosmicrayConfig,
    cosmicrayGroups,
    drpActorConfig,
)

__all__ = [
    "MEASURE_LABELS",
    "MEASURE_PIPELINE",
    "REDUCE_LABELS",
    "REDUCE_PIPELINE",
    "STATUS_ORDER",
    "Pass",
    "coverage",
    "drpActorConfig",
    "expectedDetectors",
    "failedQuanta",
    "measureBiasesDarks",
    "outputCollection",
    "passes",
    "pipetaskCommand",
    "selectCadences",
    "summarize",
    "visitExpression",
]

#: Coverage of a judged visit's detector, from done to blocked.
STATUS_ORDER = ("judged", "to judge", "to reduce", "failed", "no pfsConfig", "no raw", "raw not in opdb")

#: A failed quantum in a ``pipetask`` log.
_FAILED_RE = re.compile(r"Execution of task '(\w+)' on quantum \{([^}]*)\} failed\. Exception (.*)$")
#: A ``key: value`` of a data ID; strings are quoted.
_DATA_ID_RE = re.compile(r"(\w+): '?([^,']*)'?")

_CAMERA_RE = re.compile(r"^([brnm])([1-4])$")


def visitExpression(visits: Iterable[int]) -> str:
    """Return a Butler query expression selecting ``visits``.

    Consecutive visits collapse into ``first..last`` ranges, so the expression
    stays short enough to paste.

    Parameters
    ----------
    visits : iterable of `int`
        Visit numbers, in any order; duplicates are ignored.

    Returns
    -------
    `str`
        E.g. ``"visit IN (133025..133055, 149217)"``.

    Raises
    ------
    ValueError
        If there are no visits.
    """
    ordered = sorted(set(visits))
    if not ordered:
        raise ValueError("No visits")
    ranges = [[ordered[0], ordered[0]]]
    for visit in ordered[1:]:
        if visit == ranges[-1][1] + 1:
            ranges[-1][1] = visit
        else:
            ranges.append([visit, visit])
    terms = [str(first) if first == last else f"{first}..{last}" for first, last in ranges]
    return f"visit IN ({', '.join(terms)})"


def selectCadences(visits: pd.DataFrame, cadences: Sequence[str]) -> pd.DataFrame:
    """Measure only the arcs and traces of some cadences, e.g. the calibration sets.

    Parameters
    ----------
    visits : `pandas.DataFrame`
        From `pfs.drp.qa.comparison.classify.classifyVisits`.
    cadences : sequence of `str`
        ``set``, ``daily``, ``single`` and/or ``bootstrap``; empty for all.

    Returns
    -------
    `pandas.DataFrame`
        ``visits`` with every other judged visit, sky frames included, no longer judged, with
        reason ``cadence not selected``. Other visits stay, so the coverage still lists them.
    """
    if not cadences:
        return visits
    deselect = visits["judged"].astype(bool) & ~visits["cadence"].isin(cadences)
    visits = visits.copy()
    visits.loc[deselect, ["judged", "validated"]] = False
    visits.loc[deselect, "reason"] = "cadence not selected"
    return visits


def measureBiasesDarks(visits: pd.DataFrame) -> pd.DataFrame:
    """Measure the biases and darks too, which are otherwise only listed.

    No check judges a bias or a dark, so by default they are not reduced. Measured, each gets its
    detector-health numbers (`pfs.drp.qa.reductionStats`) and a row saying it is not judged.

    Parameters
    ----------
    visits : `pandas.DataFrame`
        From `pfs.drp.qa.comparison.classify.classifyVisits`.

    Returns
    -------
    `pandas.DataFrame`
        ``visits`` with the visits of `pfs.drp.qa.comparison.classify.NOT_MEASURED_TYPES` measured
        (``judged``), unvalidated. A test exposure, or one outside every period, stays as it was.
    """
    include = visits["sequence_type"].isin(NOT_MEASURED_TYPES) & visits["reason"].astype(str).str.startswith(
        "no method for"
    )
    visits = visits.copy()
    visits.loc[include, "judged"] = True
    visits.loc[include, "reason"] = "unvalidated"
    return visits


def expectedDetectors(visits: pd.DataFrame) -> pd.DataFrame:
    """Expand each visit into the detectors opdb says took an exposure.

    Parameters
    ----------
    visits : `pandas.DataFrame`
        ``pfs_visit_id`` and ``cameras`` (``b1,r1,n1``).

    Returns
    -------
    `pandas.DataFrame`
        ``visit``, ``arm`` and ``spectrograph``.
    """
    rows = []
    for visit, cameras in zip(visits["pfs_visit_id"], visits["cameras"].fillna(""), strict=True):
        for camera in str(cameras).split(","):
            match = _CAMERA_RE.match(camera.strip())
            if match:
                rows.append((int(visit), match.group(1), int(match.group(2))))
    return pd.DataFrame(rows, columns=["visit", "arm", "spectrograph"])


def failedQuanta(text: str) -> pd.DataFrame:
    """Return the detector images whose quanta failed in a ``pipetask run`` log.

    Parameters
    ----------
    text : `str`
        The log.

    Returns
    -------
    `pandas.DataFrame`
        ``visit``, ``arm``, ``spectrograph``, ``task`` and ``error`` (the
        exception and its message), one row per failed quantum with a detector
        data ID, in the log's order.
    """
    columns = ["visit", "arm", "spectrograph", "task", "error"]
    rows = []
    for line in text.splitlines():
        match = _FAILED_RE.search(line)
        if match is None:
            continue
        dataId = dict(_DATA_ID_RE.findall(match.group(2)))
        if not {"visit", "arm", "spectrograph"} <= dataId.keys():
            continue
        rows.append(
            (
                int(dataId["visit"]),
                dataId["arm"],
                int(dataId["spectrograph"]),
                match.group(1),
                match.group(3).strip(),
            )
        )
    return pd.DataFrame(rows, columns=columns)


def coverage(
    visits: pd.DataFrame, holdings: pd.DataFrame, failed: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Return the status of each detector image of the judged visits.

    Parameters
    ----------
    visits : `pandas.DataFrame`
        From `pfs.drp.qa.comparison.classify.classifyVisits`.
    holdings : `pandas.DataFrame`
        From `pfs.drp.qa.comparison.butlerQueries.detectorHoldings`.
    failed : `pandas.DataFrame`, optional
        ``visit``, ``arm`` and ``spectrograph`` of images whose reduction or
        QA task failed (`failedQuanta`); those not judged since are
        ``failed``.

    Returns
    -------
    `pandas.DataFrame`
        ``visit``, ``arm``, ``spectrograph``, the visit's ``period``,
        ``sequence_type``, ``cadence``, ``shaka`` (its shaka label, or ``""``;
        `pfs.drp.qa.comparison.classify.shakaLabel`), ``iic_sequence_id``,
        ``category`` and ``night``,
        and ``status``, one of `STATUS_ORDER`: ``raw not in opdb`` for a
        detector with raw data that opdb didn't list.
    """
    keys = ["visit", "arm", "spectrograph"]
    judged = visits[visits["judged"]]
    expected = expectedDetectors(judged).assign(expected=True)
    held = holdings[holdings["visit"].isin(judged["pfs_visit_id"])]
    # A spectrograph has one red camera, read as arm r (low resolution) or m (medium); match the
    # camera, not the arm, and keep the Butler's arm where it has one.
    match = ["visit", "spectrograph", "camera"]
    detectors = (
        expected.rename(columns={"arm": "opdbArm"})
        .assign(camera=lambda f: _camera(f["opdbArm"]))
        .merge(held.assign(camera=lambda f: _camera(f["arm"])), on=match, how="outer")
    )
    detectors["arm"] = detectors["arm"].fillna(detectors["opdbArm"])
    detectors = detectors.drop(columns=["opdbArm", "camera"])
    for column in ("expected", "raw", "reduced", "judged"):
        detectors[column] = detectors[column].astype("boolean").fillna(False).astype(bool)
    if "pfsConfig" not in detectors:
        detectors["pfsConfig"] = True
    detectors["pfsConfig"] = detectors["pfsConfig"].astype("boolean").fillna(False).astype(bool)

    status = pd.Series("to reduce", index=detectors.index, dtype=object)
    status[detectors["reduced"]] = "to judge"
    if failed is not None and not failed.empty:
        failedKeys = failed.assign(camera=lambda f: _camera(f["arm"]))[["visit", "spectrograph", "camera"]]
        cameras = detectors[["visit", "spectrograph"]].assign(camera=_camera(detectors["arm"]))
        isFailed = pd.MultiIndex.from_frame(cameras).isin(
            pd.MultiIndex.from_frame(failedKeys.astype(cameras.dtypes))
        )
        status[isFailed] = "failed"
    # Without a pfsConfig the visit can't be reduced, and one such quantum stops the whole graph,
    # so none of the visit's pending detectors is scheduled.
    status[~detectors["pfsConfig"]] = "no pfsConfig"
    status[detectors["judged"]] = "judged"
    status[~detectors["raw"] & ~detectors["judged"]] = "no raw"
    status[~detectors["expected"]] = "raw not in opdb"
    detectors["status"] = status

    info = judged[
        ["pfs_visit_id", "period", "sequence_type", "cadence", "iic_sequence_id", "category", "night"]
    ].copy()
    # A shaka exposure (one fiber group lit) is reported apart from fully lit arcs and traces.
    info["shaka"] = shakaColumn(judged)
    detectors = detectors.merge(info.rename(columns={"pfs_visit_id": "visit"}), on="visit", how="left")
    columns = [
        *keys,
        "period",
        "sequence_type",
        "cadence",
        "shaka",
        "iic_sequence_id",
        "category",
        "night",
        "status",
    ]
    return detectors[columns].sort_values(keys, ignore_index=True)


def summarize(visits: pd.DataFrame, detectors: pd.DataFrame) -> pd.DataFrame:
    """Count a period's visits and detector images by what happens to them.

    Parameters
    ----------
    visits : `pandas.DataFrame`
        From `pfs.drp.qa.comparison.classify.classifyVisits`.
    detectors : `pandas.DataFrame`
        From `coverage`.

    Returns
    -------
    `pandas.DataFrame`
        One row per ``sequence_type``, ``cadence``, ``shaka`` (shaka exposures
        apart from fully lit arcs and traces) and ``category``: the number of
        ``visits``, the ``reason`` (``gated``, ``unvalidated`` or why they
        aren't measured), and one column per `STATUS_ORDER` counting the detector
        images of measured visits.
    """
    group = ["sequence_type", "cadence", "shaka", "category"]
    labelled = visits.assign(
        sequence_type=visits["sequence_type"].fillna("(none)"),
        shaka=shakaColumn(visits),
    )
    counts = labelled.groupby([*group, "reason"], dropna=False).size().rename("visits").reset_index()
    if detectors.empty:
        images = pd.DataFrame(columns=[*group, *STATUS_ORDER])
    else:
        # Counted per reason too: gated and unvalidated visits of one type and cadence are separate rows.
        reasons = visits[["pfs_visit_id", "reason"]].rename(columns={"pfs_visit_id": "visit"})
        images = (
            detectors.merge(reasons, on="visit", how="left")
            .pivot_table(
                index=[*group, "reason"],
                columns="status",
                values="visit",
                aggfunc="size",
                fill_value=0,
            )
            .reindex(columns=list(STATUS_ORDER), fill_value=0)
            .reset_index()
        )
        images.columns.name = None
    summary = counts.merge(images, on=[*group, *(["reason"] if "reason" in images else [])], how="left")
    for status in STATUS_ORDER:
        summary[status] = summary[status].fillna(0).astype(int)
    summary.loc[~summary["reason"].isin(["gated", "unvalidated"]), list(STATUS_ORDER)] = 0
    return summary.sort_values(["reason", *group], ignore_index=True)


@dataclass(frozen=True)
class Pass:
    """One ``pipetask run``: visits sharing ``drpActor``'s configuration and whether they're gated.

    Parameters
    ----------
    name : `str`
        ``calibration``, ``sky``, ``darks`` or ``masterDarks`` (by the
        configuration, `_passName`), prefixed ``unvalidated-`` for the types
        that aren't gated.
    types : `tuple` [`str`, ...]
        The sequence types in it.
    visits : `tuple` [`int`, ...]
        The visits.
    config : `dict` [`str`, `bool`]
        ``pipetask -c`` overrides, from `drpActorConfig`.
    groups : `dict` [`int`, `int`]
        Visit to cosmic-ray group, the group being the first visit of its
        sequence: ``cosmicray``'s ``groups`` with ``grouping="manual"``.
    judgeOnly : `bool`, optional
        Whether every image is already reduced, so the pass has only a ``measure``
        phase (the QA tasks, `MEASURE_LABELS`) and no ``reduce`` phase; its name
        ends ``-judge``.
    """

    name: str
    types: tuple[str, ...]
    visits: tuple[int, ...]
    config: dict[str, bool] = field(hash=False)
    groups: dict[int, int] = field(hash=False)
    judgeOnly: bool = False

    def cosmicrayConfig(self) -> str:
        """Return the ``cosmicray`` config file that groups by sequence."""
        return cosmicrayConfig(self.groups)


def passes(visits: pd.DataFrame, detectors: pd.DataFrame) -> list[Pass]:
    """Group the visits with work left into passes, by configuration and whether they're gated.

    The gated passes come first in the list, so the calibration recipe's visits are done before
    the unvalidated ones, which can be many.

    Each is split by sequence: a sequence with an image ``to reduce`` gets a ``reduce`` phase on
    every visit of the sequence, so ``cosmicray`` combines all of it (the quanta already done are
    skipped with ``--skip-existing-in``), and a ``measure`` phase; a sequence whose images are all
    reduced gets a ``measure`` phase alone (a ``-judge`` pass). The two phases are separate
    ``pipetask run`` commands (`pipetaskCommand`): the ``measure`` phase reads the reductions from
    the output chain, so it never reruns ``cosmicray``.

    Parameters
    ----------
    visits : `pandas.DataFrame`
        From `pfs.drp.qa.comparison.classify.classifyVisits`.
    detectors : `pandas.DataFrame`
        From `coverage`; a visit with any detector ``to reduce`` or ``to
        judge`` has work left.

    Returns
    -------
    `list` [`Pass`]
        Gated first, then by name.
    """
    pending = set(detectors.loc[detectors["status"].isin(["to reduce", "to judge"]), "visit"])
    judged = visits[visits["judged"].astype(bool)]
    todo = judged[judged["pfs_visit_id"].isin(pending)]
    if todo.empty:
        return []

    # A sequence with an image to reduce is reduced whole, so cosmicray combines all of it; the
    # quanta already done are skipped (--skip-existing-in).
    toReduce = set(detectors.loc[detectors["status"] == "to reduce", "visit"])
    reduceSequences = set(todo.loc[todo["pfs_visit_id"].isin(toReduce), "iic_sequence_id"].dropna())
    whole = judged[judged["iic_sequence_id"].isin(reduceSequences)]
    # A visit with raw but no pfsConfig can't be in a pass: pipetask's graph builder refuses the
    # whole pass over the missing prerequisite rather than skipping its quanta (Run31, 152678).
    noPfsConfig = set(detectors.loc[detectors["status"] == "no pfsConfig", "visit"])
    whole = whole[~whole["pfs_visit_id"].isin(noPfsConfig)]
    todo = pd.concat([todo, whole]).drop_duplicates("pfs_visit_id")
    groups = cosmicrayGroups(judged[judged["iic_sequence_id"].isin(set(todo["iic_sequence_id"].dropna()))])
    todo = todo.assign(
        configKey=todo["sequence_type"].map(_configKey),
        judgeOnly=~todo["iic_sequence_id"].isin(reduceSequences),
    )
    result = []
    for (_, validated, judgeOnly), group in todo.groupby(["configKey", "validated", "judgeOnly"]):
        types = sorted(group["sequence_type"].unique())
        config = drpActorConfig(types[0])
        name = _passName(config)
        name = name if validated else f"unvalidated-{name}"
        result.append(
            Pass(
                name=f"{name}-judge" if judgeOnly else name,
                types=tuple(types),
                visits=tuple(sorted(int(visit) for visit in group["pfs_visit_id"])),
                config=config,
                groups={int(visit): groups[int(visit)] for visit in sorted(group["pfs_visit_id"])},
                judgeOnly=bool(judgeOnly),
            )
        )
    return sorted(
        result,
        key=lambda item: (
            item.name.startswith("unvalidated"),
            item.name.removesuffix("-judge"),
            not item.judgeOnly,
        ),
    )


def outputCollection(prefix: str, period: str, version: str, reductions: str = "") -> str:
    """Return the output collection of a period's comparison.

    Parameters
    ----------
    prefix : `str`
        E.g. ``u/someone/comparison``.
    period : `str`
        E.g. ``run30`` or ``run30-pre``.
    version : `str`
        The drp_qa version, e.g. from ``git describe``.
    reductions : `str`, optional
        What made the reductions, for fresh ones: e.g. ``pfs-w.2026.40``.
        Empty for drpActor's.

    Returns
    -------
    `str`
        ``<prefix>/<period>/<version>``, then ``/<reductions>`` if given.

    Raises
    ------
    ValueError
        If the version marks a modified tree (``-dirty``), whose results no
        version could reproduce.
    """
    if version.endswith("-dirty") or reductions.endswith("-dirty"):
        raise ValueError(f"{version} {reductions}: uncommitted changes; commit them first")
    collection = f"{prefix.rstrip('/')}/{period}/{version}"
    return f"{collection}/{reductions}" if reductions else collection


def pipetaskCommand(
    item: Pass,
    *,
    phase: str,
    butler: str,
    inputs: Sequence[str],
    output: str,
    skipExistingIn: Sequence[str],
    reducePipeline: str = REDUCE_PIPELINE,
    measurePipeline: str = MEASURE_PIPELINE,
    cosmicrayConfigFile: str | None = None,
    jobs: int = 8,
    instrument: str = "PFS",
    rebase: bool = False,
    arms: Sequence[str] | None = None,
    spectrographs: Sequence[int] | None = None,
) -> list[str]:
    """Return the ``pipetask run`` command of one phase of a pass, as a list.

    A pass is run in two phases, each its own ``pipetask run``: ``reduce`` runs
    drp_stella's ``reduceExposure`` (`REDUCE_LABELS` of `REDUCE_PIPELINE`, minus
    ``mergeArms``) with ``drpActor``'s per-sequence-type overrides and the
    cosmic-ray grouping, and ``measure`` runs the QA tasks (`MEASURE_LABELS` of
    `MEASURE_PIPELINE`) on the reductions, which it finds in the output chain and
    the input collections. A judge-only pass has only a ``measure`` phase.

    Parameters
    ----------
    item : `Pass`
        The pass.
    phase : `str`
        ``reduce`` or ``measure``.
    butler : `str`
        The Butler repository.
    inputs : sequence of `str`
        Input collections, e.g. ``["drpActor/reductions", "PFS/defaults"]``. The
        ``measure`` phase reads the reductions the ``reduce`` phase wrote from
        the output chain (``-o`` searches it), so they need not be listed here.
    output : `str`
        The output collection, from `outputCollection`.
    skipExistingIn : sequence of `str`
        Collections whose outputs are reused, e.g. ``drpActor/reductions``
        and, once it exists, ``output``.
    reducePipeline, measurePipeline : `str`, optional
        The reduction and QA pipelines; the defaults are `REDUCE_PIPELINE` and
        `MEASURE_PIPELINE`.
    cosmicrayConfigFile : `str`, optional
        Where `Pass.cosmicrayConfig` was written; needed for the ``reduce`` phase.
    jobs : `int`, optional
        Parallel processes.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.
    rebase : `bool`, optional
        Pass ``--rebase``, for an output collection that already exists:
        ``drpActor/reductions`` is a chain that grows with every reduction, so
        without it pipetask refuses an output whose recorded inputs no longer
        match.
    arms, spectrographs : sequence, optional
        Restrict the data query to these arms (``b``, ``r``, ``m``, ``n``) and
        spectrographs; `None` or empty means every one. Used to process a subset
        of the detectors, e.g. to skip the slow ``n`` arm.

    Returns
    -------
    `list` [`str`]
        The command, one argument per element.
    """
    if phase not in ("reduce", "measure"):
        raise ValueError(f"phase must be 'reduce' or 'measure', not {phase!r}")
    reducing = phase == "reduce"
    # The tasks log as pfs.<task>, lowercase, as drpActor sets them (CliLog.setLogLevels): PFS=INFO
    # misses them, and a bare INFO sets only lsst. The reduction is logged at pfs=INFO so the pfs
    # tasks' progress and errors reach the stored log (the QA tasks read their numbers from the
    # task metadata now, not from the log).
    # --register-dataset-types: a QA task new to this Butler (e.g. reductionStats) has unregistered
    # output types; it is a no-op for tasks whose types already exist, and `pipetask qgraph` drops it.
    command = ["pipetask", "--long-log", "--log-level", "pfs=INFO", "run", "-j", str(jobs)]
    command += ["--register-dataset-types"]
    if reducing:
        subset = f"{reducePipeline}#{','.join(REDUCE_LABELS)}"
    else:
        subset = f"{measurePipeline}#{','.join(MEASURE_LABELS)}"
    command += ["-b", butler, "-p", subset, "-i", ",".join(inputs), "-o", output]
    if rebase:
        command += ["--rebase"]
    if skipExistingIn:
        command += ["--skip-existing-in", ",".join(skipExistingIn)]
    if reducing:
        if cosmicrayConfigFile is None:
            raise ValueError(f"Pass {item.name} reduces, so it needs cosmicrayConfigFile")
        for key, value in item.config.items():
            command += ["-c", f"{key}={value}"]
        command += ["-C", f"cosmicray:{cosmicrayConfigFile}"]
    data = f"instrument = '{instrument}' AND {visitExpression(item.visits)}"
    if arms:
        data += " AND arm IN (" + ", ".join(f"'{arm}'" for arm in arms) + ")"
    if spectrographs:
        data += " AND spectrograph IN (" + ", ".join(str(int(s)) for s in spectrographs) + ")"
    command += ["-d", data]
    return command


def _passName(config: dict[str, bool]) -> str:
    """Return the name of the pass with a configuration: one per `drpActorConfig`.

    The name is in the pass's log and cosmic-ray config file names, so two configurations must not
    share one.
    """
    if config["reduceExposure:requireAdjustDetectorMap"]:
        return "sky"
    if not config["cosmicray:doNormalizeChiRms"]:
        return "darks"
    if not config["isr:h4.quickCDS"]:
        return "masterDarks"
    return "calibration"


def _camera(arm: pd.Series) -> pd.Series:
    """Return the camera of each arm: ``m`` and ``r`` are the same red camera."""
    return arm.replace({"m": "r"})


def _configKey(sequenceType: str) -> tuple:
    """Return a hashable key of `drpActorConfig`."""
    return tuple(sorted(drpActorConfig(sequenceType).items()))
