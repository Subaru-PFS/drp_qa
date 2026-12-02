"""What a Butler holds for a period's visits: raw data, reductions and verdicts.

This is the only module in `pfs.drp.qa.comparison` that touches a Butler. It takes the Butler
as an argument and never imports one, so the package stays stack-free; read-only is enough.
"""

import re
import uuid
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "DETECTOR_KEYS",
    "collectionExists",
    "datasetDetectors",
    "datasetVisits",
    "detectorHoldings",
    "detectorMapUsed",
    "earlierReductions",
    "earlierRuns",
    "findFiberProfiles",
    "findHalfMaster",
    "findMaster",
    "freshPipelines",
    "heldDetectorMaps",
    "mastersUsed",
    "readDarkScale",
    "readFrame",
    "readMaster",
    "readProfileQa",
    "readSkyTraces",
    "readSlitOffsets",
    "visitTimespan",
    "visitsWithoutPfsConfig",
]

#: The data ID keys of a detector image.
DETECTOR_KEYS = ("visit", "arm", "spectrograph")


def collectionExists(butler, name: str) -> bool:
    """Return whether a collection exists.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    name : `str`
        The collection.

    Returns
    -------
    `bool`
    """
    # Querying an explicit name that doesn't exist raises rather than returning nothing. The
    # exception is matched by name: this module doesn't import the stack.
    try:
        return bool(butler.collections.query(name))
    except Exception as error:
        if type(error).__name__ == "MissingCollectionError":
            return False
        raise


def earlierReductions(butler, prefix: str, period: str, reductions: str, exclude: str) -> list[str]:
    """Return a period's comparison collections whose reductions a new one reuses.

    Reductions depend on the pipeline, not on drp_qa, so a new drp_qa version reuses those an
    earlier one made, and only runs the QA tasks again: with ``--fresh``, those made with the same pipeline;
    by default, those any earlier version made beside drpActor's, which mix pipelines as
    drpActor's do.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    prefix : `str`
        The comparison prefix, e.g. ``u/someone/comparison``.
    period : `str`
        The period, e.g. ``run30``.
    reductions : `str`
        What made them, e.g. ``pfs-w.2026.40``; ``""`` for the default mode's collections.
    exclude : `str`
        The current output collection.

    Returns
    -------
    `list` [`str`]
        ``<prefix>/<period>/<any version>/<reductions>``, or ``<prefix>/<period>/<any version>``
        for the default mode, newest name first.
    """
    base = f"{prefix.rstrip('/')}/{period}"
    suffix = f"/{re.escape(reductions)}" if reductions else ""
    pattern = re.compile(rf"{re.escape(base)}/[^/]+{suffix}")
    names = butler.collections.query(f"{base}/*")
    return sorted((name for name in names if pattern.fullmatch(name) and name != exclude), reverse=True)


def earlierRuns(butler, prefix: str, period: str, reductions: str, exclude: str) -> list[str]:
    """Return the RUN collections of a period's earlier comparisons, for a new one's inputs.

    `earlierReductions` names the chains; their *own* runs are what hold the reductions to
    reuse. Passing the chains themselves would chain each one's inputs again, among them the
    runs of the collection now being written to, when it is an older version name that a newer
    one has since taken as input: pipetask then refuses the output chain. Runs of ``exclude``
    are left out.

    Parameters
    ----------
    butler, prefix, period, reductions, exclude
        As `earlierReductions`.

    Returns
    -------
    `list` [`str`]
        The earlier chains' own runs (`ownRuns`), newest chain first.
    """
    runs = []
    for chain in earlierReductions(butler, prefix, period, reductions, exclude):
        runs += [run for run in ownRuns(butler, chain) if not run.startswith(exclude.rstrip("/") + "/")]
    return runs


def rebaseOutputChain(butler, output: str, inputs: Sequence[str]) -> list[str]:
    """Redefine an existing output chain as its own runs followed by ``inputs``, flattened.

    pipetask builds a quantum graph by searching an existing output chain as the registry
    holds it, and ``--rebase`` rewrites the chain only when it comes to write. A chain defined
    days ago lacks the reduction RUNs drpActor has made since, so the graph is empty for new
    visits. Redefining the chain first, with the inputs as they are now, makes the graph see
    them and keeps ``--rebase``'s consistency check satisfied.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        A writeable Butler.
    output : `str`
        The output CHAINED collection; must exist.
    inputs : sequence of `str`
        The pass's input collections, in order; chains among them are flattened.

    Returns
    -------
    `list` [`str`]
        The chain's new children.
    """
    own = ownRuns(butler, output)
    flattened = list(butler.collections.query(list(inputs), flatten_chains=True))
    children = own + [name for name in flattened if name not in own]
    butler.collections.redefine_chain(output, children)
    return children


def freshPipelines(butler, prefix: str, period: str) -> dict[str, list[str]]:
    """Return the pipeline labels a period's ``--fresh`` reductions were made with.

    A fresh comparison's collection is ``<prefix>/<period>/<version>/<pipeline>``,
    a chain two levels under the period; a default-mode comparison's RUNs sit
    at the same depth but are not chains.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    prefix : `str`
        The comparison prefix, e.g. ``u/someone/comparison``.
    period : `str`
        The period, e.g. ``run30``.

    Returns
    -------
    `dict` [`str`, `list` [`str`]]
        The collections of each label, newest name first; empty when the
        period has no fresh reductions.
    """
    base = f"{prefix.rstrip('/')}/{period}/"
    found: dict[str, list[str]] = {}
    for info in butler.collections.query_info(f"{base}*"):
        rest = info.name[len(base) :].split("/") if info.name.startswith(base) else []
        if len(rest) == 2 and info.type.name == "CHAINED":
            found.setdefault(rest[1], []).append(info.name)
    return {label: sorted(names, reverse=True) for label, names in sorted(found.items())}


def ownRuns(butler, output: str) -> list[str]:
    """Return the RUN collections a comparison's ``pipetask`` runs wrote, newest first.

    The output collection is a chain that also holds its inputs, earlier
    versions' collections among them, so a search of it finds their verdicts
    too. Its own runs are the RUN collections one level under it
    (``<output>/<timestamp>``); a ``--fresh`` variant beside them
    (``<output>/pfs-<weekly>``) is a chain and its runs are a level deeper.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    output : `str`
        The comparison's output collection.

    Returns
    -------
    `list` [`str`]
        The runs, newest name first; empty if there are none.
    """
    prefix = f"{output}/"
    infos = butler.collections.query_info(f"{prefix}*")
    names = (
        info.name
        for info in infos
        if info.name.startswith(prefix) and "/" not in info.name[len(prefix) :] and info.type.name == "RUN"
    )
    return sorted(names, reverse=True)


def datasetDetectors(
    butler,
    datasetType: str,
    visits: Iterable[int],
    collections: str | Sequence[str],
    instrument: str = "PFS",
) -> pd.DataFrame:
    """Return the detectors of some visits that have a dataset.

    One registry query for every visit, not a ``get`` per data ID.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    datasetType : `str`
        E.g. ``raw``, ``calexp``, ``iqQaMetrics``.
    visits : iterable of `int`
        The visits.
    collections : `str` or sequence of `str`
        Collections to search; none finds nothing.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `pandas.DataFrame`
        ``visit``, ``arm`` and ``spectrograph``, one row per detector, sorted.
    """
    visits = sorted({int(visit) for visit in visits})
    if not visits or not collections:
        return pd.DataFrame(columns=list(DETECTOR_KEYS))
    refs = butler.query_datasets(
        datasetType,
        collections=collections,
        where="instrument = instrumentName AND visit IN (visits)",
        bind={"instrumentName": instrument, "visits": visits},
        find_first=True,
        limit=None,
        explain=False,
    )
    rows = [{key: ref.dataId[key] for key in DETECTOR_KEYS} for ref in refs]
    detectors = pd.DataFrame(rows, columns=list(DETECTOR_KEYS)).drop_duplicates()
    return detectors.sort_values(list(DETECTOR_KEYS), ignore_index=True)


def datasetVisits(
    butler,
    datasetType: str,
    visits: Iterable[int],
    collections: str | Sequence[str],
    instrument: str = "PFS",
) -> set[int]:
    """Return the visits that have a per-visit dataset, such as ``pfsConfig``.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    datasetType : `str`
        The dataset type.
    visits : iterable of `int`
        The visits.
    collections : `str` or sequence of `str`
        Collections to search.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `set` [`int`]
    """
    visits = sorted({int(visit) for visit in visits})
    if not visits:
        return set()
    refs = butler.query_datasets(
        datasetType,
        collections=collections,
        where="instrument = instrumentName AND visit IN (visits)",
        bind={"instrumentName": instrument, "visits": visits},
        find_first=True,
        limit=None,
        explain=False,
    )
    return {int(ref.dataId["visit"]) for ref in refs}


def visitsWithoutPfsConfig(
    butler,
    visits: Iterable[int],
    collections: str | Sequence[str],
    detectors: Iterable[str] | None = None,
    instrument: str = "PFS",
) -> list[int]:
    """Return the visits with a raw image but no ``pfsConfig``.

    ``pfsConfig`` is a prerequisite of ``reduceExposure``: ``pipetask`` refuses a whole graph
    over one such visit instead of skipping its quanta, so they are left out of a pass
    beforehand. A visit with no raw image is not one of them: it makes no quanta.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    visits : iterable of `int`
        The visits.
    collections : `str` or sequence of `str`
        The pipeline's input collections, searched for both.
    detectors : iterable of `str`, optional
        The detectors to be reduced, e.g. ``b1``: a raw image of another
        detector does not count. Default is every detector.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `list` [`int`]
        Sorted.
    """
    raw = datasetDetectors(butler, "raw", visits, collections, instrument)
    if detectors is not None:
        raw = raw[(raw["arm"].astype(str) + raw["spectrograph"].astype(str)).isin(set(detectors))]
    exposed = {int(visit) for visit in raw["visit"]}
    return sorted(exposed - datasetVisits(butler, "pfsConfig", exposed, collections, instrument))


def detectorHoldings(
    butler,
    visits: Iterable[int],
    *,
    raw: str | Sequence[str],
    reductions: str | Sequence[str],
    output: str,
    inputs: str | Sequence[str] | None = None,
    instrument: str = "PFS",
) -> pd.DataFrame:
    """Return, for each detector of some visits, what the Butler holds.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    visits : iterable of `int`
        The visits.
    raw : `str` or sequence of `str`
        Collections holding the raw data, e.g. ``PFS/defaults``.
    reductions : `str` or sequence of `str`
        Collections holding reductions to reuse, e.g. ``drpActor/reductions``.
    output : `str`
        The comparison's output collection; it need not exist yet.
    inputs : `str` or sequence of `str`, optional
        The pipeline's input collections, searched for ``pfsConfig``.
        Defaults to ``reductions`` then ``raw``.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `pandas.DataFrame`
        ``visit``, ``arm``, ``spectrograph`` and four `bool` columns:
        ``raw``, ``reduced`` (a ``calexp`` in ``reductions`` or ``output``),
        ``judged`` (an ``iqQaMetrics`` in ``output``'s own runs, see `ownRuns`:
        not one an earlier version left in its inputs) and ``pfsConfig`` (the
        visit has one in ``inputs``: without it ``reduceExposure`` can't run).
        One row per detector with any of the first three.
    """
    visits = sorted({int(visit) for visit in visits})
    outputExists = collectionExists(butler, output)
    reductions = [reductions] if isinstance(reductions, str) else list(reductions)
    found = {
        "raw": datasetDetectors(butler, "raw", visits, raw, instrument),
        "reduced": datasetDetectors(
            butler, "calexp", visits, [*reductions, *([output] if outputExists else [])], instrument
        ),
        "judged": (
            datasetDetectors(butler, "iqQaMetrics", visits, ownRuns(butler, output), instrument)
            if outputExists
            else pd.DataFrame(columns=list(DETECTOR_KEYS))
        ),
    }
    holdings = pd.DataFrame(columns=list(DETECTOR_KEYS))
    for name, detectors in found.items():
        holdings = holdings.merge(detectors.assign(**{name: True}), on=list(DETECTOR_KEYS), how="outer")
    for name in found:
        holdings[name] = holdings[name].astype("boolean").fillna(False).astype(bool)
    raw = [raw] if isinstance(raw, str) else list(raw)
    inputs = [inputs] if isinstance(inputs, str) else list(inputs or [*reductions, *raw])
    holdings["pfsConfig"] = holdings["visit"].isin(
        datasetVisits(butler, "pfsConfig", visits, inputs, instrument)
    )
    return holdings.sort_values(list(DETECTOR_KEYS), ignore_index=True)


def _mtpGroups(fiberId) -> list[str]:
    """Return the MTP ferrule id per fiber (``pfs_utils``); ``"?"`` where there is no mapping.

    Imported lazily: it reads the grand fiber map, which the stack-free tests do not have.
    """
    import numpy as np

    from pfs.utils.fiberids import FiberIds

    groups = []
    for mtpId, _holes, _cobra in FiberIds().fiberIdToMTP(np.asarray(fiberId, dtype=int)):
        mtpId = str(mtpId)
        groups.append(mtpId if (mtpId and "None" not in mtpId) else "?")
    return groups


def readSlitOffsets(
    butler, collection: "str | Sequence[str]", instrument: str = "PFS", visit: int | None = None
) -> pd.DataFrame:
    """Return each detector's per-fiber slit offsets from ``detectorMap_calib``.

    One ``detectorMap_calib`` per ``(spectrograph, arm)`` is read, and its spatial and spectral slit
    offsets taken with the fibers' MTP ferrule. With a ``visit`` it is the calibration in force when
    the visit was taken, as a reduction of that visit finds it. Without, it is the first found,
    whatever its validity range: right for a collection that holds one calibration (a candidate, a
    rebuild), and wrong for the inputs of a reduction, which hold every run's. The numbers feed
    `pfs.drp.qa.metrics.slitOffsets`; this is the only Butler-touching step.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    collection : `str` or sequence of `str`
        A collection, or collections searched in order, holding ``detectorMap_calib`` (a certified
        calibration or a rebuild, or the input chain of a reduction).
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.
    visit : `int`, optional
        Read the calibration in force for this visit. A visit the Butler does not know finds none.

    Returns
    -------
    `pandas.DataFrame`
        One row per detector fiber: ``arm``, ``spectrograph``, ``fiberId``, ``spatial``,
        ``spectral`` (pixels), ``group`` (the MTP ferrule, ``"?"`` where unmapped) and
        ``collection`` (the RUN the detectorMap_calib came from, its build: provenance). Empty,
        with those columns, when no ``detectorMap_calib`` is found.
    """
    columns = ["arm", "spectrograph", "fiberId", "spatial", "spectral", "group", "collection"]
    collections = [collection] if isinstance(collection, str) else list(collection)
    chosen: dict[tuple, object] = {}
    if visit is not None:
        # A calibration is found through the time it is asked for, not through a visit in the data ID.
        timespan = visitTimespan(butler, visit, instrument)
        for spectrograph in (1, 2, 3, 4) if timespan is not None else ():
            for arm in "brmn":
                dataId = {"instrument": instrument, "arm": arm, "spectrograph": spectrograph}
                ref = butler.find_dataset(
                    "detectorMap_calib", dataId, collections=collections, timespan=timespan
                )
                if ref is not None:
                    chosen[(spectrograph, arm)] = ref
    else:
        for ref in butler.registry.queryDatasets("detectorMap_calib", collections=collections):
            chosen.setdefault((int(ref.dataId["spectrograph"]), str(ref.dataId["arm"])), ref)
    frames = []
    for (spectrograph, arm), ref in sorted(chosen.items()):
        detectorMap = butler.get(ref)
        fiberId = detectorMap.fiberId
        frames.append(
            pd.DataFrame(
                {
                    "arm": arm,
                    "spectrograph": spectrograph,
                    "fiberId": [int(f) for f in fiberId],
                    "spatial": [float(x) for x in detectorMap.getSpatialOffsets()],
                    "spectral": [float(y) for y in detectorMap.getSpectralOffsets()],
                    "group": _mtpGroups(fiberId),
                    "collection": ref.run,
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


def readProfileQa(
    butler,
    collection: "str | Sequence[str]",
    visit: "int | Sequence[int] | None" = None,
    instrument: str = "PFS",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return what ``fiberProfilesQa`` stored in a collection: the per-fiber rows and the detector metrics.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    collection : `str` or sequence of `str`
        A collection, or collections searched in order, the task wrote into.
    visit : `int` or sequence of `int`, optional
        Only the tables stored for these visits; every visit when `None`.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    fibers, metrics : `pandas.DataFrame`
        ``fiberProfilesQaFibers`` and ``fiberProfilesQaMetrics`` of every detector found, each
        concatenated; an empty frame where none is found.
    """
    collections = [collection] if isinstance(collection, str) else list(collection)
    where = {}
    if visit is not None:
        visits = [visit] if isinstance(visit, int) else list(visit)
        chosen = ", ".join(str(int(each)) for each in visits)
        where = {"where": f"instrument = '{instrument}' AND visit IN ({chosen})"}
    tables = []
    for name in ("fiberProfilesQaFibers", "fiberProfilesQaMetrics"):
        refs = butler.registry.queryDatasets(name, collections=collections, findFirst=True, **where)
        refs = sorted(
            refs,
            key=lambda ref: (
                int(ref.dataId["visit"]),
                str(ref.dataId["arm"]),
                int(ref.dataId["spectrograph"]),
            ),
        )
        frames = [butler.get(ref) for ref in refs]
        tables.append(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())
    return tables[0], tables[1]


def findFiberProfiles(
    butler,
    collection: str,
    visits: Sequence[int],
    instrument: str = "PFS",
) -> list[dict]:
    """Return the ``fiberProfiles`` calibration ``fiberProfilesQa`` measured for each detector of a collection.

    The detectors are those the collection holds ``fiberProfilesQaMetrics`` for on the visits. Each
    one's calibration is the dataset in the RUN the task recorded (``calibRun``): a RUN holds one
    calibration of a detector and never another, so this is the calibration that was measured,
    whatever the collection's inputs resolve by now.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    collection : `str`
        The collection the task wrote into, with its inputs after it (a ``pipetask`` output chain).
    visits : sequence of `int`
        The visits the task ran on, in order of preference: a detector measured on several is taken
        from the first of them.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `list` [`dict`]
        ``visit``, ``arm``, ``spectrograph``, ``calibRun`` and ``ref`` (the calibration's
        `lsst.daf.butler.DatasetRef`, to ``butler.get``), one per detector, by arm (b, r, n, m) and
        spectrograph. A detector whose recorded RUN no longer holds its calibration is left out,
        not resolved anew. Only a table that records no RUN is resolved through the collection, at
        the time of the visit, as the task's input was.
    """
    visits = [int(visit) for visit in visits]
    if not visits:
        return []
    refs = butler.query_datasets(
        "fiberProfilesQaMetrics",
        collections=[collection],
        where="instrument = instrumentName AND visit IN (visits)",
        bind={"instrumentName": instrument, "visits": sorted(set(visits))},
        find_first=True,
        limit=None,
        explain=False,
    )
    # One table per detector: that of the first named visit that has it.
    chosen: dict[tuple[str, int], Any] = {}
    for ref in sorted(refs, key=lambda ref: visits.index(int(ref.dataId["visit"]))):
        chosen.setdefault((str(ref.dataId["arm"]), int(ref.dataId["spectrograph"])), ref)
    timespans = {}
    found = []
    for (arm, spectrograph), ref in sorted(
        chosen.items(), key=lambda item: ("brnm".find(item[0][0]), item[0][1])
    ):
        visit = int(ref.dataId["visit"])
        metrics = butler.get(ref)
        recorded = [str(run) for run in metrics.get("calibRun", []) if str(run)]
        if recorded:
            calibration = findMaster(
                butler, "fiberProfiles", arm, spectrograph, recorded[0], instrument=instrument
            )
        else:
            if visit not in timespans:
                timespans[visit] = visitTimespan(butler, visit, instrument)
            dataId = {"instrument": instrument, "arm": arm, "spectrograph": spectrograph}
            calibration = (
                None
                if timespans[visit] is None
                else butler.find_dataset(
                    "fiberProfiles", dataId, collections=[collection], timespan=timespans[visit]
                )
            )
        if calibration is not None:
            found.append(
                {
                    "visit": visit,
                    "arm": arm,
                    "spectrograph": spectrograph,
                    "calibRun": calibration.run,
                    "ref": calibration,
                }
            )
    return found


def visitTimespan(butler, visit: int, instrument: str = "PFS"):
    """Return the time a visit was taken over, or `None` for a visit the Butler does not know."""
    records = butler.query_dimension_records(
        "visit",
        where="instrument = instrumentName AND visit = visitId",
        bind={"instrumentName": instrument, "visitId": int(visit)},
        explain=False,
    )
    return records[0].timespan if records else None


def findMaster(
    butler,
    kind: str,
    arm: str,
    spectrograph: int,
    collections: "str | Sequence[str]",
    visit: int | None = None,
    instrument: str = "PFS",
):
    """Return the reference of a master bias or dark, or `None` when there is none.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    kind : `str`
        ``bias`` or ``dark``.
    arm : `str`
        The arm.
    spectrograph : `int`
        The spectrograph.
    collections : `str` or sequence of `str`
        Where to look, in order.
    visit : `int`, optional
        With a visit, the master in force for it: the one whose validity range holds the time
        the visit was taken. Without, the first master the collections hold whatever its
        validity range: a candidate in the collection it was certified into or the RUN it was
        built in, or a half-master.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `lsst.daf.butler.DatasetRef` or `None`
        `None` as well when a collection named does not exist.
    """
    dataId = {"instrument": instrument, "arm": arm, "spectrograph": int(spectrograph)}
    collections = [collections] if isinstance(collections, str) else list(collections)
    try:
        if visit is not None:
            timespan = visitTimespan(butler, visit, instrument)
            if timespan is None:
                return None
            return butler.find_dataset(kind, dataId, collections=collections, timespan=timespan)
        refs = butler.query_datasets(
            kind,
            collections=collections,
            where="instrument = instrumentName AND arm = armName AND spectrograph = spectrographId",
            bind={"instrumentName": instrument, "armName": arm, "spectrographId": int(spectrograph)},
            find_first=True,
            limit=1,
            explain=False,
        )
    except Exception as error:
        if type(error).__name__ == "MissingCollectionError":
            return None
        raise
    return refs[0] if refs else None


def findHalfMaster(butler, kind: str, arm: str, spectrograph: int, collection: str, instrument: str = "PFS"):
    """Return the reference of a detector's half-master, or `None` when it was not built.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    kind : `str`
        ``bias`` or ``dark``.
    arm, spectrograph
        The detector.
    collection : `str`
        The collection the half-masters of the arm were built under
        (`pfs.drp.qa.comparison.calibMasters.halfCollection`).
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `lsst.daf.butler.DatasetRef` or `None`
        The half-master in the newest RUN under the collection that holds one for the
        detector. Only those RUNs are searched: a collection ``pipetask`` made chains its
        inputs after its own RUNs, and a search of it would give a master of the inputs.
    """
    runs = ownRuns(butler, collection)
    return findMaster(butler, kind, arm, spectrograph, runs, instrument=instrument) if runs else None


def mastersUsed(
    butler,
    visit: int,
    arm: str,
    spectrograph: int,
    collections: "str | Sequence[str]",
    instrument: str = "PFS",
) -> dict[str, tuple[str, str]]:
    """Return the master bias and dark a reduced detector image was reduced with.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    visit, arm, spectrograph
        The detector image.
    collections : `str` or sequence of `str`
        Where its reduction is, in order.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `dict` [`str`, (`str`, `str`)]
        Per kind found (``bias``, ``dark``): the master's dataset identifier and how it was
        found. ``provenance``: the ``postISRCCD`` records it as an input, which is what ISR
        subtracted. ``lookup``: no ``postISRCCD`` is stored, and it is the master in force for
        the visit now, which a later certification can have changed. The m arm is read with
        the r detectors, whose masters are kept under the r arm.
    """
    from pfs.drp.qa.utils.provenance import provenanceInputs

    found = {}
    try:
        metadata = butler.get(
            "postISRCCD.metadata",
            instrument=instrument,
            visit=int(visit),
            arm=arm,
            spectrograph=int(spectrograph),
            collections=collections,
        )
    except LookupError:
        metadata = None
    if metadata is not None:
        inputs = provenanceInputs(metadata.toDict() if hasattr(metadata, "toDict") else metadata)
        for row in inputs.itertuples():
            if row.datasetType in ("bias", "dark"):
                found[row.datasetType] = (row.id, "provenance")
    for kind in ("bias", "dark"):
        if kind not in found:
            ref = findMaster(butler, kind, "r" if arm == "m" else arm, spectrograph, collections, visit=visit)
            if ref is not None:
                found[kind] = (str(ref.id), "lookup")
    return found


def detectorMapUsed(
    butler,
    visit: int,
    arm: str,
    spectrograph: int,
    collections: "str | Sequence[str]",
    instrument: str = "PFS",
) -> tuple[str, str] | None:
    """Return the ``detectorMap_calib`` a reduced detector image was reduced with.

    Read from the ``calexp``'s provenance, which names the inputs of ``reduceExposure``: what the
    reduction read, whatever a lookup by the visit's date would find now.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    visit, arm, spectrograph
        The detector image.
    collections : `str` or sequence of `str`
        Where its reduction is, in order.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    (`str`, `str`) or `None`
        The calibration's dataset identifier and its RUN; `None` when there is no ``calexp``
        there, or its provenance names no ``detectorMap_calib``.
    """
    from pfs.drp.qa.utils.provenance import provenanceInputs

    try:
        metadata = butler.get(
            "calexp.metadata",
            instrument=instrument,
            visit=int(visit),
            arm=arm,
            spectrograph=int(spectrograph),
            collections=collections,
        )
    except LookupError:
        return None
    inputs = provenanceInputs(metadata.toDict() if hasattr(metadata, "toDict") else metadata)
    used = inputs[inputs["datasetType"] == "detectorMap_calib"]
    if used.empty:
        return None
    return str(used.iloc[0]["id"]), str(used.iloc[0]["run"])


def heldDetectorMaps(butler, collection: str) -> set[str]:
    """Return the identifiers of the ``detectorMap_calib`` datasets a candidate's collection holds.

    A candidate built with ``pipetask -o`` is a chain of its own RUNs (``<collection>/<timestamp>``)
    and its inputs, among them every certified calibration: only its own RUNs are searched, or a
    detector the build made no map for would count as held, through the inputs. A RUN, a certified
    calibration, or a chain with no RUNs of its own is searched as it is.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    collection : `str`
        The candidate's collection, of any kind.

    Returns
    -------
    `set` [`str`]
        Dataset identifiers, every validity range included.
    """
    collections = [collection]
    kinds = {info.name: info.type.name for info in butler.collections.query_info(collection)}
    if kinds.get(collection) == "CHAINED":
        prefix = f"{collection.rstrip('/')}/"
        own = [
            info.name
            for info in butler.collections.query_info(f"{prefix}*")
            if info.name.startswith(prefix) and info.type.name == "RUN"
        ]
        collections = sorted(own) or collections
    return {
        str(ref.id) for ref in butler.registry.queryDatasets("detectorMap_calib", collections=collections)
    }


def readMaster(butler, ref, image: bool = True) -> dict:
    """Return a master bias or dark: its pixels, its variance plane's median and its header.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    ref : `lsst.daf.butler.DatasetRef` or `str`
        The master's reference (`findMaster`), or its dataset identifier.
    image : `bool`, optional
        Without, the pixels are not returned.

    Returns
    -------
    `dict`
        ``id`` and ``run`` (where it was read from), ``image`` and ``good`` (the unmasked,
        finite pixels) when asked for, ``variancePlane`` (the median of the variance plane
        over them, in the square of the master's units) and ``metadata`` (the header, flat).
    """
    if isinstance(ref, str):
        identifier, ref = ref, butler.get_dataset(uuid.UUID(ref))
        if ref is None:
            raise LookupError(f"dataset {identifier} is no longer in the repository")
    exposure = butler.get(ref)
    pixels = exposure.image.array
    good = (exposure.mask.array == 0) & np.isfinite(pixels)
    out = {
        "id": str(ref.id),
        "run": ref.run,
        "variancePlane": float(np.nanmedian(exposure.variance.array[good])),
        "metadata": exposure.getMetadata().toDict(),
    }
    if image:
        out.update(image=pixels, good=good)
    return out


def readFrame(
    butler,
    datasetType: str,
    visit: int,
    arm: str,
    spectrograph: int,
    collections: "str | Sequence[str]",
    instrument: str = "PFS",
) -> dict:
    """Return a reduced detector image: its pixels, variance and times.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    datasetType : `str`
        ``postISRCCD`` or ``calexp``.
    visit, arm, spectrograph
        The detector image.
    collections : `str` or sequence of `str`
        Where to look, in order.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `dict`
        ``image``, ``variance``, ``good`` (the unmasked pixels finite in both), ``darkTime``
        and ``exposureTime`` (s).
    """
    exposure = butler.get(
        datasetType,
        instrument=instrument,
        visit=int(visit),
        arm=arm,
        spectrograph=int(spectrograph),
        collections=collections,
    )
    pixels, variance = exposure.image.array, exposure.variance.array
    info = exposure.visitInfo
    return {
        "image": pixels,
        "variance": variance,
        "good": (exposure.mask.array == 0) & np.isfinite(pixels) & np.isfinite(variance),
        "darkTime": float(info.darkTime),
        "exposureTime": float(info.exposureTime),
    }


def readDarkScale(
    butler,
    visit: int,
    arm: str,
    spectrograph: int,
    collections: "str | Sequence[str]",
    instrument: str = "PFS",
) -> float | None:
    """Return the time ISR scaled the dark to in one detector image, or `None`.

    Read from the ``isr_metadata`` stored beside the reduced image, and from its ``isr_log``
    for a reduction made before ISR recorded it there
    (`pfs.drp.qa.comparison.calibMasters.darkScaleFromMetadata`, `darkScaleFromLog`). `None`
    where ISR did not fit the dark's amplitude, and where neither is stored.
    """
    from pfs.drp.qa.comparison.calibMasters import darkScaleFromLog, darkScaleFromMetadata
    from pfs.drp.qa.metrics.reductionStats import asMapping

    readers = {
        "isr_metadata": lambda stored: darkScaleFromMetadata(asMapping(stored)),
        "isr_log": lambda stored: darkScaleFromLog(record.message for record in stored),
    }
    for name, read in readers.items():
        try:
            stored = butler.get(
                name,
                instrument=instrument,
                visit=int(visit),
                arm=arm,
                spectrograph=int(spectrograph),
                collections=collections,
            )
        except LookupError:
            continue
        scale = read(stored)
        if scale is not None:
            return scale
    return None


def readSkyTraces(
    butler,
    visit: int,
    arm: str,
    spectrograph: int,
    collections: "str | Sequence[str]",
    instrument: str = "PFS",
) -> np.ndarray:
    """Return the trace centers of a detector image's sky fibers.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        The Butler.
    visit, arm, spectrograph
        The detector image.
    collections : `str` or sequence of `str`
        Where the visit's ``detectorMap`` and ``pfsConfig`` are, in order.
    instrument : `str`, optional
        Instrument name. Default is ``PFS``.

    Returns
    -------
    `numpy.ndarray` [`float`], shape ``(nFibers, height)``
        The x center of each ``SKY`` fiber of the spectrograph in every row.
    """
    from pfs.datamodel import TargetType

    dataId = {"instrument": instrument, "visit": int(visit)}
    detectorMap = butler.get(
        "detectorMap", arm=arm, spectrograph=int(spectrograph), collections=collections, **dataId
    )
    pfsConfig = butler.get("pfsConfig", collections=collections, **dataId)
    sky = pfsConfig.select(targetType=TargetType.SKY, spectrograph=int(spectrograph)).fiberId
    sky = np.intersect1d(sky, detectorMap.fiberId)
    height = detectorMap.getBBox().getHeight()
    centers = [np.asarray(detectorMap.getXCenter(int(fiberId)), dtype=np.float64) for fiberId in sky]
    return np.array(centers).reshape(len(sky), height)
