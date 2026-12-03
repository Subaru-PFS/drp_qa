r"""Candidate master biases and darks before they are certified: the commands and the report.

A master is subtracted from every exposure it covers, so its noise is the same in each of them
and does not average down in a coadd. ``drpQa.py calib biasDark`` (`calibMastersCli`) answers, for
a candidate bias, a candidate dark, or a dark with the bias it was built with, per detector:

- how much variance it adds to an exposure, from half-masters built from its own input frames,
  and as a share of an exposure's own variance on sky-fiber traces;
- whether dark frames it was not built from, reduced with it, share the variance that predicts
  and are left flat;
- how both compare with the masters in force.

This module is the stack-free part: which frames go into which half-master and the ``pipetask``
commands that build them, the tables the command stores and what is worked out from them, and
the Markdown report. The measurements are `pfs.drp.qa.metrics.masterNoise`.

Units: a bias is in electrons, a dark in electrons per second, and the tables hold them so. The
report quotes a dark for one exposure time.

Where ISR fits the dark's amplitude to each exposure (it does on r3, whose glow changes from
night to night), the time a dark is scaled to is the fitted one, which ISR records: the master's
noise is multiplied by it, and a bias no longer cancels at the dark frames' length. The frames
table holds that time (``scaleTime``), the prediction uses it, and the report gives such a
detector a section of its own.
"""

import re
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from pfs.drp.qa.metrics.masterNoise import (
    BLOCK_SIDES,
    addedVariance,
    sharedAcrossMasters,
    sharedMasterVariance,
)

__all__ = [
    "COMBINE_LABELS",
    "DRIFT_RATIO_LIMIT",
    "HALVES",
    "ISR_PIPELINE",
    "KINDS",
    "PIPELINES",
    "REBUILT_LIMIT",
    "REDUCE_LABELS",
    "addedTable",
    "buildMasterReport",
    "combineCommand",
    "darkScaleFromLog",
    "darkScaleFromMetadata",
    "detectorWhere",
    "groupFrames",
    "halfCollection",
    "halfRun",
    "halfTable",
    "heldOutTable",
    "isrCollection",
    "isrCommand",
    "masterInputs",
    "predictPairs",
    "reduceCommand",
    "referenceVariance",
    "removeCommands",
    "splitHalves",
    "standsOut",
    "tmpCollection",
]

#: The masters the command checks.
KINDS = ("bias", "dark")

#: The four half-masters: alternate input frames in time order, and the first half in time
#: against the second.
HALVES = ("A", "B", "early", "late")

#: The drp_stella pipeline that builds each master, and its labels: those that reduce a frame
#: and the one that combines the reduced frames.
PIPELINES = {"bias": "$DRP_STELLA_DIR/pipelines/bias.yaml", "dark": "$DRP_STELLA_DIR/pipelines/dark.yaml"}
REDUCE_LABELS = {"bias": "isr", "dark": "isr,dark"}
COMBINE_LABELS = {"bias": "cpBiasCombine", "dark": "darkCombine"}

#: The ISR of a held-out dark frame: the one a science exposure gets.
ISR_PIPELINE = "$DRP_STELLA_DIR/pipelines/reduceExposure.yaml#isr"

#: A master is listed when its early and late halves differ over 64-pixel blocks by more than
#: this many times what its alternate-frame halves do. Alternate frames hold noise only, so the
#: ratio is 1 for a level that did not change while the frames were taken. On the 2026-11-24
#: bias and the Run21 and Run31 darks it is 0.9 to 1.5 on every detector but r3, and 7 and 28 on
#: the darks of r3.
DRIFT_RATIO_LIMIT = 2.0

#: The half-masters are listed as not describing the candidate when the mean of two of them,
#: weighted by their frames, differs from it by more than this share of the candidate's own
#: noise. Rebuilt from the candidate's frames in the candidate's way, they reproduce it to 0.002
#: of it for the 2026-11-24 bias and to 0.011 or less for the Run21 and Run31 darks.
REBUILT_LIMIT = 0.1

#: Sides of the blocks the report quotes: per pixel, and the largest.
_PIXEL, _BLOCK = BLOCK_SIDES[0], BLOCK_SIDES[-1]

_INPUT_KEY = re.compile(r"^CPP_INPUT_(?:(?P<field>DATE|EXPT|SCALE)_)?(?P<index>\d+)$")

_DARK_SCALE = re.compile(r"Scaled dark exposure by ([-+\d.eE]+) \(")


def masterInputs(metadata: Mapping) -> pd.DataFrame:
    """Return the frames a master was built from, from its header.

    Parameters
    ----------
    metadata : mapping
        The master's header as a flat mapping. cp_pipe records each input as ``CPP_INPUT_<n>``
        (the visit), ``CPP_INPUT_DATE_<n>`` and ``CPP_INPUT_EXPT_<n>``.

    Returns
    -------
    `pandas.DataFrame`
        One row per input, in time order: ``visit``, ``date`` and ``expTime``. Empty when the
        header names none.
    """
    rows: dict[int, dict] = {}
    for key, value in metadata.items():
        match = _INPUT_KEY.match(str(key))
        if match:
            field = {None: "visit", "DATE": "date", "EXPT": "expTime", "SCALE": "scale"}[match["field"]]
            rows.setdefault(int(match["index"]), {})[field] = value
    table = pd.DataFrame(
        [rows[index] for index in sorted(rows) if "visit" in rows[index]],
        columns=["visit", "date", "expTime"],
    )
    table["visit"] = table["visit"].astype(int)
    table["expTime"] = table["expTime"].astype(float)
    table["date"] = table["date"].astype(str)
    return table.sort_values(["date", "visit"], kind="stable").reset_index(drop=True)


def splitHalves(visits: Sequence[int]) -> dict[str, list[int]]:
    """Return the frames of each half-master.

    Parameters
    ----------
    visits : sequence of `int`
        The master's input frames, in time order.

    Returns
    -------
    `dict` [`str`, `list` [`int`]]
        ``A`` and ``B`` (alternate frames) and ``early`` and ``late`` (the first and second half
        in time).

    Raises
    ------
    ValueError
        With fewer than four frames: a half needs two.
    """
    visits = [int(visit) for visit in visits]
    if len(visits) < 4:
        raise ValueError(f"{len(visits)} input frames: a half-master needs at least two")
    middle = len(visits) // 2
    return {"A": visits[0::2], "B": visits[1::2], "early": visits[:middle], "late": visits[middle:]}


def halfCollection(prefix: str, kind: str, label: str, half: str, arm: str) -> str:
    """Return the collection one arm's half-masters are built under."""
    return f"{prefix}/{kind}.{label}.{half}.{arm}"


def halfRun(collection: str, stamp: str, arm: str, spectrograph: int) -> str:
    """Return the RUN one detector's half-master is built in, under `halfCollection`.

    A RUN of its own for each build: ``pipetask`` refuses to write twice into an output
    collection whose inputs have changed, and the reduced frames a half was combined from are
    removed after each detector. The time stamp goes first, so the newest sorts last, as the
    RUNs ``pipetask`` names do.
    """
    return f"{collection}/{stamp}.{arm}{int(spectrograph)}"


def tmpCollection(prefix: str, label: str, arm: str) -> str:
    """Return the collection one arm's reduced input frames go to, until they are combined."""
    return f"{prefix}/tmp.{label}.{arm}"


def isrCollection(prefix: str, label: str) -> str:
    """Return the collection the held-out frames reduced with one set of masters go to."""
    return f"{prefix}/isr.{label}"


def detectorWhere(visits: Iterable[int], arm: str, spectrographs: Iterable[int] | None = None) -> str:
    """Return the data query for frames of one arm, on every spectrograph or those named."""
    where = f"instrument = 'PFS' AND arm = '{arm}'"
    if spectrographs is not None:
        where += f" AND spectrograph IN ({', '.join(str(int(each)) for each in spectrographs)})"
    return where + f" AND visit IN ({', '.join(str(int(visit)) for visit in visits)})"


def _pipetask(butler: str, jobs: int) -> list[str]:
    return ["pipetask", "--long-log", "run", "-j", str(int(jobs)), "-b", butler]


def reduceCommand(
    butler: str,
    kind: str,
    inputs: Sequence[str],
    output: str,
    visits: Iterable[int],
    arm: str,
    spectrographs: Iterable[int] | None,
    jobs: int,
) -> list[str]:
    """Return the ``pipetask`` command that reduces a master's input frames, as its build did.

    Parameters
    ----------
    butler : `str`
        The Butler repository.
    kind : `str`
        ``bias`` or ``dark``.
    inputs : sequence of `str`
        The input collections: for a dark, the bias it is built with goes first.
    output : `str`
        The collection the reduced frames go to (`tmpCollection`).
    visits : iterable of `int`
        The master's input frames.
    arm : `str`
        The arm.
    spectrographs : iterable of `int`, optional
        Only these spectrographs.
    jobs : `int`
        Processes.
    """
    command = _pipetask(butler, jobs)
    command += ["-i", ",".join(inputs), "-o", output, "-p", f"{PIPELINES[kind]}#{REDUCE_LABELS[kind]}"]
    return [*command, "-d", detectorWhere(visits, arm, spectrographs)]


def combineCommand(
    butler: str,
    kind: str,
    reduced: str,
    output: str,
    visits: Iterable[int],
    arm: str,
    spectrographs: Iterable[int] | None,
    jobs: int = 4,
) -> list[str]:
    """Return the ``pipetask`` command that combines one half's reduced frames into a half-master.

    ``visits`` are the half's frames, of those in ``reduced``; ``output`` is the RUN it is
    written to (`halfRun`).
    """
    command = _pipetask(butler, jobs)
    command += ["-i", reduced, "--output-run", output, "-p", f"{PIPELINES[kind]}#{COMBINE_LABELS[kind]}"]
    return [*command, "-d", detectorWhere(visits, arm, spectrographs)]


def isrCommand(
    butler: str,
    inputs: Sequence[str],
    output: str,
    visits: Iterable[int],
    detectors: Iterable[str] | None,
    jobs: int,
) -> list[str]:
    """Return the ``pipetask`` command that reduces held-out dark frames with a set of masters.

    Parameters
    ----------
    butler : `str`
        The Butler repository.
    inputs : sequence of `str`
        The input collections, the candidates' first: theirs are then the masters resolved.
    output : `str`
        The collection the reduced frames go to (`isrCollection`).
    visits : iterable of `int`
        The held-out frames.
    detectors : iterable of `str`, optional
        Only these detectors (``b1``, ``r3``); every CCD by default.
    jobs : `int`
        Processes.
    """
    where = "instrument = 'PFS' AND arm IN ('b', 'r')"
    if detectors:
        each = [f"(arm = '{name[0]}' AND spectrograph = {int(name[1:])})" for name in detectors]
        where = f"instrument = 'PFS' AND ({' OR '.join(each)})"
    where += f" AND visit IN ({', '.join(str(int(visit)) for visit in visits)})"
    command = _pipetask(butler, jobs)
    return [*command, "-i", ",".join(inputs), "-o", output, "-p", ISR_PIPELINE, "-d", where]


def removeCommands(butler: str, collection: str) -> list[list[str]]:
    """Return the commands that remove an output collection of reduced frames: its RUNs, then itself.

    The collection goes as well as what it holds: ``pipetask`` defines it from its inputs as
    they are when it is first written, and refuses to write to it again once they have changed,
    as they do with every certification.
    """
    return [
        ["butler", "remove-runs", butler, f"{collection}/*", "--no-confirm", "--force"],
        ["butler", "remove-collections", butler, collection, "--no-confirm"],
    ]


def darkScaleFromMetadata(metadata: Mapping | None) -> float | None:
    """Return the time ISR scaled the dark to, from its task metadata; `None` where it holds none.

    Where a detector has a box to fit the dark's amplitude in, ISR subtracts no dark by dark
    time: it fits the master's amplitude in the box and records the time the master, which is
    per second, was scaled to as ``darkScale``, among the task's own scalars: the ``isr``
    section of ``isr_metadata``. A reduction made before ISR recorded it holds none; its log
    has the same number (`darkScaleFromLog`).

    Parameters
    ----------
    metadata : mapping
        ``isr_metadata`` as a plain mapping (`pfs.drp.qa.metrics.reductionStats.asMapping`).
    """
    if not isinstance(metadata, Mapping):
        return None
    for source in (metadata.get("isr"), metadata):
        if isinstance(source, Mapping) and source.get("darkScale") is not None:
            return float(source["darkScale"])
    return None


def darkScaleFromLog(messages: Iterable[str]) -> float | None:
    """Return the time ISR scaled the dark to, from its log; `None` where it did not fit one.

    ISR logs ``Scaled dark exposure by <time> (<time over dark time>/second)`` where it fits
    the dark's amplitude. For a reduction whose metadata does not hold the number
    (`darkScaleFromMetadata`).
    """
    found = None
    for message in messages:
        match = _DARK_SCALE.search(str(message))
        if match:
            found = float(match.group(1))
    return found


def _detector(table: pd.DataFrame) -> pd.Series:
    return table["arm"].astype(str) + table["spectrograph"].astype(int).astype(str)


def _true(values: pd.Series) -> pd.Series:
    """Return a boolean column, with what is missing as `False`."""
    return values.map(lambda value: value is True or (not pd.isna(value) and bool(value))).astype(bool)


def _order(detectors: Iterable[str]) -> list[str]:
    return sorted(set(detectors), key=lambda name: ("brmn".index(name[0]), name[1:]))


def groupFrames(frames: pd.DataFrame) -> pd.DataFrame:
    """Return the held-out frames with the group each belongs to.

    Two frames are compared when they are as long as each other and the masters in force for
    them are the same: reduced with those, frames of different runs share nothing.

    Parameters
    ----------
    frames : `pandas.DataFrame`
        The stored frames: ``visit``, ``darkTime``, ``inForceBias`` and ``inForceDark`` (the
        identifiers of the masters in force), per ``config``, ``arm`` and ``spectrograph``.

    Returns
    -------
    `pandas.DataFrame`
        The frames with ``detector`` and ``group``, a name made of the dark time and the first
        and last visit: ``900 s, 153799-154221``.
    """
    if frames.empty:
        return pd.DataFrame(columns=[*frames.columns, "detector", "group"])
    out = frames.copy()
    out["detector"] = _detector(out)
    out["group"] = ""
    seconds = out["darkTime"].round().astype(int)
    for _, members in out.groupby([seconds, "inForceBias", "inForceDark", "detector"], sort=False):
        visits = sorted(set(members["visit"]))
        span = f"{visits[0]}" if len(visits) == 1 else f"{visits[0]}-{visits[-1]}"
        out.loc[members.index, "group"] = f"{round(members['darkTime'].iloc[0])} s, {span}"
    return out


class _Noise:
    """The variance of each master a frame was reduced with: half-masters first, then variance planes."""

    def __init__(self, halves: pd.DataFrame, masters: pd.DataFrame):
        self.halves = {}
        if len(halves):
            for row in halves.assign(detector=_detector(halves)).itertuples():
                self.halves[row.kind, row.detector] = (getattr(row, f"sigmaAB{_PIXEL}") ** 2, row.frameTime)
        self.planes, self.candidates = {}, {}
        if len(masters):
            for row in masters.assign(detector=_detector(masters)).itertuples():
                self.planes[row.id] = (row.variancePlane, row.frameTime)
                if row.config == "candidate":
                    self.candidates[row.kind, row.detector] = row.id

    def given(self, kind: str) -> bool:
        """Return whether a candidate of this kind is being checked."""
        return any(key[0] == kind for key in [*self.halves, *self.candidates])

    def source(self, kind: str, detector: str) -> str:
        """Return where a candidate's noise is read from."""
        return "half-masters" if (kind, detector) in self.halves else "variance plane"

    def candidate(self, kind: str, detector: str) -> tuple[float, float]:
        """Return a candidate's variance and frame time: from its half-masters where they were built."""
        if (kind, detector) in self.halves:
            return self.halves[kind, detector]
        return self.planes.get(self.candidates.get((kind, detector)), (np.nan, np.nan))

    def inForce(self, identifier) -> tuple[float, float]:
        """Return the variance plane and frame time of a master in force."""
        return self.planes.get(identifier, (np.nan, np.nan))

    def of(
        self, config: str, detector: str, inForceBias, inForceDark
    ) -> tuple[float, float, float, float | None]:
        """Return what `sharedMasterVariance` needs for frames reduced one way.

        The bias's variance, the dark's and its frame time, and the variance of the bias the
        dark was built with where that is not the bias subtracted: a candidate bias checked
        with the dark in force, which was built with the bias in force.
        """
        bias, _ = self.inForce(inForceBias)
        dark, frameTime = self.inForce(inForceDark)
        other = None
        if config == "candidate":
            if self.given("dark"):
                dark, frameTime = self.candidate("dark", detector)
            if self.given("bias"):
                other = None if self.given("dark") else bias
                bias, _ = self.candidate("bias", detector)
        return bias, dark, frameTime, other


def predictPairs(
    pairs: pd.DataFrame, frames: pd.DataFrame, halves: pd.DataFrame, masters: pd.DataFrame
) -> pd.DataFrame:
    """Return the pairs of held-out frames with their group and the variance their masters predict.

    Parameters
    ----------
    pairs : `pandas.DataFrame`
        The stored pairs: ``config`` (``candidate``, ``inForce``, or ``control`` for a frame
        reduced with the candidates against another reduced with the masters in force),
        ``arm``, ``spectrograph``, ``visit1``, ``visit2`` and ``covariance``.
    frames : `pandas.DataFrame`
        The stored frames (`groupFrames`), with ``scaleTime``, the time the dark was scaled to.
    halves : `pandas.DataFrame`
        The half-master noise, per ``kind`` and detector.
    masters : `pandas.DataFrame`
        The variance plane and frame time of each master: the candidates' and those in force.

    Returns
    -------
    `pandas.DataFrame`
        The pairs with ``detector``, ``group`` and ``predicted``: `sharedMasterVariance` for the
        two frames' scaled times. A control pair shares no master when a bias and a dark are
        both candidates; with one kind alone it shares the other, in force
        (`pfs.drp.qa.metrics.masterNoise.sharedAcrossMasters`).
    """
    if pairs.empty:
        columns = dict.fromkeys([*pairs.columns, "config", "detector", "group", "covariance", "predicted"])
        return pd.DataFrame(columns=list(columns))
    out = pairs.copy()
    out["detector"] = _detector(out)
    out["group"] = ""
    out["predicted"] = np.nan
    grouped = groupFrames(frames)
    noise = _Noise(halves, masters)
    byFrame = {(row.config, row.detector, row.visit): row for row in grouped.itertuples()}
    for index, pair in out.iterrows():
        first = byFrame.get(
            ("candidate" if pair.config == "control" else pair.config, pair.detector, pair.visit1)
        )
        second = byFrame.get(
            ("inForce" if pair.config == "control" else pair.config, pair.detector, pair.visit2)
        )
        if first is None or second is None:
            continue
        out.loc[index, "group"] = first.group
        if pair.config == "control":
            # One frame reduced each way: they share the master that is not a candidate, if there is one.
            common = (
                None
                if noise.given("bias") == noise.given("dark")
                else "dark"
                if noise.given("bias")
                else "bias"
            )
            bias, _ = noise.inForce(first.inForceBias)
            dark, frameTime = noise.inForce(first.inForceDark)
            mine = noise.candidate("dark", pair.detector)[1] if noise.given("dark") else frameTime
            out.loc[index, "predicted"] = sharedAcrossMasters(
                common, bias, dark, first.scaleTime, second.scaleTime, mine, frameTime
            )
            continue
        bias, dark, frameTime, other = noise.of(
            pair.config, pair.detector, first.inForceBias, first.inForceDark
        )
        out.loc[index, "predicted"] = sharedMasterVariance(
            bias, dark, first.scaleTime, second.scaleTime, frameTime, other
        )
    return out


def heldOutTable(pairs: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Return the held-out frames summarized per way of reducing them, group and detector.

    Parameters
    ----------
    pairs : `pandas.DataFrame`
        `predictPairs`.
    frames : `pandas.DataFrame`
        `groupFrames`.

    Returns
    -------
    `pandas.DataFrame`
        Per ``config``, ``group`` and ``detector``: ``nFrames``, ``darkTime``, the frames'
        median ``level``, ``blockSigma`` and ``ownVariance``, the range of the time the dark was
        scaled to over the dark time (``scaleLow``, ``scaleHigh``) and whether it was fitted;
        ``blockSigmaLow`` and ``blockSigmaHigh``, the frames with the least and the most block
        scatter; and over the pairs, ``nPairs``, ``shared`` (the mean covariance), ``sharedLow``
        and ``sharedHigh`` (the lowest and highest single pair), ``predicted`` and ``spread``,
        how far the pair furthest from its own prediction is from it.
    """
    keys = ["config", "group", "detector"]
    perFrame = frames.assign(scale=frames["scaleTime"] / frames["darkTime"])
    table = perFrame.groupby(keys, sort=False).agg(
        nFrames=("visit", "size"),
        darkTime=("darkTime", "median"),
        level=("level", "median"),
        blockSigma=("blockSigma", "median"),
        blockSigmaLow=("blockSigma", "min"),
        blockSigmaHigh=("blockSigma", "max"),
        ownVariance=("ownVariance", "median"),
        scaleLow=("scale", "min"),
        scaleHigh=("scale", "max"),
        fitted=("fitted", "any"),
    )
    offset = pairs.assign(offset=(pairs["covariance"] - pairs["predicted"]).abs())
    perPair = offset.groupby(keys, sort=False).agg(
        nPairs=("covariance", "count"),
        shared=("covariance", "mean"),
        sharedLow=("covariance", "min"),
        sharedHigh=("covariance", "max"),
        predicted=("predicted", "mean"),
        spread=("offset", "max"),
    )
    table = table.join(perPair, how="outer").reset_index()
    table["fitted"] = _true(table["fitted"])
    return table


def referenceVariance(reference: pd.DataFrame) -> pd.DataFrame:
    """Return each detector's own variance on sky-fiber traces: the reference.

    ISR adds the variance planes of the masters it subtracts to the exposure's, so a reduced
    exposure's variance already holds them: they are taken off again.

    Parameters
    ----------
    reference : `pandas.DataFrame`
        Per reference exposure and detector: ``var50`` (the median variance on sky-fiber
        traces), ``biasPlane`` and ``darkPlane`` (the median variance planes of the masters it
        was reduced with) and ``scaleTime`` (the time its dark was scaled to).

    Returns
    -------
    `pandas.DataFrame`
        Per ``arm`` and ``spectrograph``: ``own``, the median over the exposures of the variance
        less the masters', ``withMasters``, the median as stored, and ``nVisits``.
    """
    if reference.empty:
        return pd.DataFrame(columns=["arm", "spectrograph", "own", "withMasters", "nVisits"])
    table = reference.copy()
    table["own"] = table["var50"] - table["biasPlane"] - table["scaleTime"] ** 2 * table["darkPlane"]
    table = table[np.isfinite(table["own"])]
    return (
        table.groupby(["arm", "spectrograph"], sort=False)
        .agg(own=("own", "median"), withMasters=("var50", "median"), nVisits=("visit", "nunique"))
        .reset_index()
    )


def halfTable(halves: pd.DataFrame, exposureTime: float) -> pd.DataFrame:
    """Return the half-master noise as the report quotes it.

    Parameters
    ----------
    halves : `pandas.DataFrame`
        Per ``kind`` and detector, `pfs.drp.qa.metrics.masterNoise.halfMasterNoise` with the
        master's ``variancePlane`` and ``frameTime``, in the master's units.
    exposureTime : `float`
        The exposure time a dark is quoted for (s).

    Returns
    -------
    `pandas.DataFrame`
        Per ``kind`` and ``detector``, in electrons: ``plane`` (the noise the variance plane
        states), ``noise`` (from alternate frames) and ``noiseEarlyLate``; ``blocks`` and
        ``blocksEarlyLate``, the scatter of 64-pixel block means over what white noise of the
        per-pixel size gives; ``drift``, the early-late block scatter over the alternate-frame
        one; ``levelEarlyLate``, the median of early less late; and ``rebuilt``, how far the
        mean of two halves is from the candidate, as a share of the candidate's noise.
    """
    columns = ["kind", "detector", "plane", "noise", "noiseEarlyLate", "blocks", "blocksEarlyLate"]
    columns += ["drift", "levelEarlyLate", "rebuilt"]
    if halves.empty:
        return pd.DataFrame(columns=columns)
    table = pd.DataFrame({"kind": halves["kind"], "detector": _detector(halves)})
    scale = np.where(halves["kind"] == "dark", exposureTime, 1.0)
    table["plane"] = np.sqrt(halves["variancePlane"]) * scale
    table["noise"] = halves[f"sigmaAB{_PIXEL}"] * scale
    table["noiseEarlyLate"] = halves[f"sigmaEL{_PIXEL}"] * scale
    table["blocks"] = halves[f"sigmaAB{_BLOCK}"] * _BLOCK / halves[f"sigmaAB{_PIXEL}"]
    table["blocksEarlyLate"] = halves[f"sigmaEL{_BLOCK}"] * _BLOCK / halves[f"sigmaEL{_PIXEL}"]
    table["drift"] = halves[f"sigmaEL{_BLOCK}"] / halves[f"sigmaAB{_BLOCK}"]
    table["levelEarlyLate"] = halves["medianEL"] * scale
    table["rebuilt"] = halves["rebuiltSigma"] / halves[f"sigmaAB{_PIXEL}"]
    return table[columns]


def addedTable(
    halves: pd.DataFrame,
    masters: pd.DataFrame,
    frames: pd.DataFrame,
    pairs: pd.DataFrame,
    reference: pd.DataFrame,
    exposureTime: float,
) -> pd.DataFrame:
    """Return the variance the candidates add to an exposure, and the masters in force, per detector.

    Parameters
    ----------
    halves, masters : `pandas.DataFrame`
        The half-master noise and the masters' variance planes.
    frames, pairs : `pandas.DataFrame`
        The held-out frames (`groupFrames`) and their pairs (`predictPairs`); either may be empty.
    reference : `pandas.DataFrame`
        `referenceVariance`; may be empty.
    exposureTime : `float`
        The exposure time (s).

    Returns
    -------
    `pandas.DataFrame`
        Per ``detector``: ``biasNoise`` and ``darkNoise`` (electrons, the dark for the exposure
        time) with ``biasSource`` and ``darkSource``; ``added``, what the candidates add
        (`addedVariance`, the dark scaled to the exposure time); ``inForcePlanes``, the same for
        the masters in force from their variance planes; ``inForceShared``, the mean covariance
        between held-out frames of the exposure time reduced with the masters in force;
        ``fitted``, whether ISR fits the dark's amplitude there; ``own`` and ``ownMedium``, the
        reference in the r (or b) arm and in the m arm; and the shares ``share``,
        ``shareInForce`` (of ``inForceShared``, or of ``inForcePlanes`` without it) and
        ``shareMedium``. A candidate not given is the master in force for the latest held-out
        frame.
    """
    noise = _Noise(halves, masters)
    detectors = {key[1] for key in [*noise.halves, *noise.candidates]}
    detectors |= set(frames["detector"]) if len(frames) else set()
    own = {(row.arm, int(row.spectrograph)): row.own for row in reference.itertuples()}
    rows = []
    for detector in _order(detectors):
        latest = None
        if len(frames):
            # The frames reduced with the masters in force; without any, every frame still names those
            # in force for it.
            mine = frames[frames["detector"] == detector]
            reduced = mine[mine["config"] == "inForce"]
            mine = reduced if len(reduced) else mine
            latest = mine.sort_values("visit").iloc[-1] if len(mine) else None
        inForce = (None, None) if latest is None else (latest.inForceBias, latest.inForceDark)
        bias, dark, frameTime, other = noise.of("candidate", detector, *inForce)
        row = {
            "detector": detector,
            "biasNoise": np.sqrt(bias),
            "darkNoise": np.sqrt(dark) * exposureTime,
            "biasSource": noise.source("bias", detector) if noise.given("bias") else "in force",
            "darkSource": noise.source("dark", detector) if noise.given("dark") else "in force",
            "added": addedVariance(bias, dark, exposureTime, frameTime, other),
            "inForcePlanes": np.nan,
            "inForceShared": np.nan,
            "fitted": bool(len(frames) and frames.loc[frames["detector"] == detector, "fitted"].any()),
        }
        if latest is not None:
            biasBefore, darkBefore, timeBefore, _ = noise.of("inForce", detector, *inForce)
            row["inForcePlanes"] = addedVariance(biasBefore, darkBefore, exposureTime, timeBefore)
            same = frames[
                (frames["detector"] == detector)
                & (frames["config"] == "inForce")
                & ((frames["darkTime"] - exposureTime).abs() <= 1.0)
            ]
            if len(same) and len(pairs):
                group = same.sort_values("visit")["group"].iloc[-1]
                chosen = pairs[
                    (pairs["detector"] == detector)
                    & (pairs["config"] == "inForce")
                    & (pairs["group"] == group)
                ]
                row["inForceShared"] = chosen["covariance"].mean() if len(chosen) else np.nan
        spectrograph = int(detector[1:])
        row["own"] = own.get((detector[0], spectrograph), np.nan)
        row["ownMedium"] = own.get(("m", spectrograph), np.nan) if detector[0] == "r" else np.nan
        row["share"] = row["added"] / row["own"]
        row["shareMedium"] = row["added"] / row["ownMedium"]
        before = row["inForceShared"] if np.isfinite(row["inForceShared"]) else row["inForcePlanes"]
        row["shareInForce"] = before / row["own"]
        rows.append(row)
    return pd.DataFrame(rows)


def _range(values: Iterable[float], spec: str = ".2f") -> str:
    values = [value for value in values if np.isfinite(value)]
    if not values:
        return ""
    low, high = min(values), max(values)
    return f"{low:{spec}}" if f"{low:{spec}}" == f"{high:{spec}}" else f"{low:{spec}} to {high:{spec}}"


def _number(value: float, spec: str) -> str:
    return "" if value is None or pd.isna(value) else f"{value:{spec}}"


def standsOut(
    added: pd.DataFrame, byHalf: pd.DataFrame, heldOut: pd.DataFrame, exposureTime: float
) -> list[str]:
    """Return what stands against certifying the candidates, one line per finding.

    Parameters
    ----------
    added : `pandas.DataFrame`
        `addedTable`.
    byHalf : `pandas.DataFrame`
        `halfTable`.
    heldOut : `pandas.DataFrame`
        `heldOutTable`.
    exposureTime : `float`
        The exposure time (s).

    Returns
    -------
    `list` [`str`]
        The detectors where the half-masters do not reproduce the candidate (`REBUILT_LIMIT`),
        where the early and late halves differ (`DRIFT_RATIO_LIMIT`), where what the candidates
        add could not be worked out, where they add more than the masters in force, where
        held-out frames share a variance far from the prediction, where every one of them is
        left less flat than any reduced with the masters in force, and where ISR fits the dark's
        amplitude. Empty when nothing does. The shared variance is listed where it is further
        from the prediction than any control pair of the same frames and detector is from its
        own: the control is what the method gives for nothing. Frames with no control are not
        listed for it.
    """
    lines = []
    for kind, table in byHalf.groupby("kind", sort=False):
        off = table[table["rebuilt"] > REBUILT_LIMIT]
        if len(off):
            lines.append(
                f"The half-masters of the {kind} do not reproduce the candidate on "
                f"{' '.join(_order(off['detector']))}: the mean of two halves is {_range(off['rebuilt'])} of the "
                "candidate's noise away from it, so the noise below is not the candidate's there. Check that "
                "the candidate was built from the frames its header names, with the bias given."
            )
        drift = table[table["drift"] > DRIFT_RATIO_LIMIT]
        if len(drift):
            lines.append(
                f"The {kind}'s early and late halves differ on {' '.join(_order(drift['detector']))}: over "
                f"64-pixel blocks by {_range(drift['drift'], '.1f')} times what alternate frames differ by "
                f"(listed above {DRIFT_RATIO_LIMIT:g}). The level changed while the frames were taken."
            )
    if len(added):
        unknown = added[added["added"].isna()]
        if len(unknown):
            lines.append(
                f"What the candidates add could not be worked out on {' '.join(_order(unknown['detector']))}: "
                "with one kind of candidate it takes the other master, in force, which is read for held-out "
                "frames. Run the held-out stage."
            )
        # Against what is measured between held-out frames where it is, and the variance planes otherwise.
        before = added["inForceShared"].where(added["inForceShared"].notna(), added["inForcePlanes"])
        more = added[added["added"] > before]
        if len(more):
            lines.append(
                f"The candidates add more to a {exposureTime:g} s exposure than the masters in force on "
                f"{' '.join(_order(more['detector']))}."
            )
    if len(heldOut):
        mine = heldOut[(heldOut["config"] == "candidate") & (heldOut["nPairs"] > 0)]
        # What the method gives for nothing: how far the control pairs are from their own prediction.
        control = heldOut[heldOut["config"] == "control"].set_index(["group", "detector"])
        floor = control["spread"]
        reach = pd.Series(
            [floor.get((row.group, row.detector), np.nan) for row in mine.itertuples()], index=mine.index
        )
        outside = mine[(mine["shared"] - mine["predicted"]).abs() > reach]
        for group, table in outside.groupby("group", sort=False):
            each = ", ".join(
                f"{row.detector} {row.shared:.2f} against {row.predicted:.2f}" for row in table.itertuples()
            )
            lines.append(
                f"Held-out frames ({group}) reduced with the candidates share a variance further from the "
                f"prediction than any control pair is from its own (e⁻², measured against predicted): {each}."
            )
        wide = heldOut.pivot_table(
            index=["group", "detector"], columns="config", values=["blockSigmaLow", "blockSigmaHigh"]
        )
        if {("blockSigmaLow", "candidate"), ("blockSigmaHigh", "inForce")} <= set(wide.columns):
            # Every frame reduced with the candidates against any reduced with the masters in force.
            rougher = wide[wide["blockSigmaLow", "candidate"] > wide["blockSigmaHigh", "inForce"]]
            for group, table in rougher.groupby(level="group", sort=False):
                each = ", ".join(
                    f"{detector} {row['blockSigmaLow', 'candidate']:.3f} against "
                    f"{row['blockSigmaHigh', 'inForce']:.3f}"
                    for (_, detector), row in table.iterrows()
                )
                lines.append(
                    f"Every held-out frame ({group}) is left less flat with the candidates than any with the "
                    f"masters in force (scatter of 32-pixel block medians, e⁻, the flattest against the least "
                    f"flat): {each}."
                )
        fitted = mine[mine["fitted"]]
        if len(fitted):
            lines.append(
                f"ISR fits the dark's amplitude to each exposure on {' '.join(_order(fitted['detector']))}: on the "
                f"held-out frames it scaled the candidate dark to {_range([*fitted['scaleLow'], *fitted['scaleHigh']])} "
                "of the dark time. The master's noise is multiplied by that factor; see the section on it."
            )
    return lines


def _lines(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(row) + " |" for row in rows]


def _percent(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{100 * value:.1f}%" if abs(value) < 0.1 else f"{100 * value:.0f}%"


def buildMasterReport(
    candidates: Mapping[str, Mapping[str, str]],
    exposureTime: float,
    halves: pd.DataFrame,
    masters: pd.DataFrame,
    frames: pd.DataFrame,
    pairs: pd.DataFrame,
    reference: pd.DataFrame,
    inputs: pd.DataFrame | None = None,
    figures: Mapping[str, str] | None = None,
    title: str = "Master bias and dark before certification",
) -> str:
    """Return the Markdown report on a candidate bias, dark, or both.

    Parameters
    ----------
    candidates : mapping of `str` to mapping
        Per kind given (``bias``, ``dark``): its ``label`` and ``collection``.
    exposureTime : `float`
        The exposure time darks are quoted for (s).
    halves, masters, frames, pairs, reference : `pandas.DataFrame`
        The tables ``drpQa.py calib biasDark measure`` stored; any may be empty, and its part of the
        report is then left out.
    inputs : `pandas.DataFrame`, optional
        The candidates' input frames: ``kind``, ``visit`` and ``expTime``.
    figures : mapping of `str` to `str`, optional
        Figure files by name: ``added``, ``shared``, ``residual-candidate``,
        ``residual-inForce`` and ``regions``.
    title : `str`, optional
        The report's title.

    Returns
    -------
    `str`
        What stands out, the variance added to an exposure, the half-masters, the held-out
        frames, and a section on each detector whose dark ISR fits per exposure.
    """
    figures = figures or {}
    grouped = groupFrames(frames)
    predicted = predictPairs(pairs, frames, halves, masters)
    heldOut = heldOutTable(predicted, grouped) if len(grouped) else pd.DataFrame()
    ownVariance = referenceVariance(reference)
    added = addedTable(halves, masters, grouped, predicted, ownVariance, exposureTime)
    byHalf = halfTable(halves, exposureTime)

    out = [f"# {title}", ""]
    out += [
        f"Electrons per pixel throughout; a dark is quoted for a {exposureTime:g} s exposure.",
        "",
    ]
    rows = []
    for kind in KINDS:
        if kind not in candidates:
            continue
        built = ""
        if inputs is not None and len(inputs):
            mine = inputs[inputs["kind"] == kind]
            times = mine.drop_duplicates("visit")["expTime"]
            built = f"{mine['visit'].nunique()} frames"
            if kind == "dark" and len(times):
                built += f" of {_range(times, '.0f')} s"
        rows.append([f"{kind} ({candidates[kind]['label']})", f"`{candidates[kind]['collection']}`", built])
    out += _lines(["candidate", "collection", "built from"], rows)

    out += ["", "## What stands out", ""]
    found = standsOut(added, byHalf, heldOut, exposureTime)
    out += [f"- {line}" for line in found] if found else ["Nothing does."]

    # ---------------------------------------------------------------- added variance
    out += ["", f"## Noise added to a {exposureTime:g} s exposure", ""]
    out += [
        "A master is subtracted from every exposure it covers, so its noise is the same in each of them and "
        "does not average down in a coadd. The candidates' noise is from the difference of two half-masters "
        "where they were built, and from the variance plane otherwise. A bias enters an exposure only by the "
        "difference between the exposure's length and that of the frames its dark was built from."
    ]
    if "added" in figures:
        out += ["", f"![Variance the masters add to an exposure, per detector]({figures['added']})"]
    withShared = bool(len(added) and added["inForceShared"].notna().any())
    withPlanes = bool(len(added) and added["inForcePlanes"].notna().any())
    withOwn = bool(len(added) and added["own"].notna().any())
    withMedium = bool(len(added) and added["ownMedium"].notna().any())
    header = ["detector", "bias (e⁻)", "dark (e⁻)", "added (e⁻²)"]
    header += ["in force, between held-out frames (e⁻²)"] if withShared else []
    header += ["in force, by variance planes (e⁻²)"] if withPlanes else []
    if withOwn:
        header += ["own sky-trace variance (e⁻²)", "added, share"]
        header += ["in force, share"] if withShared or withPlanes else []
        header += ["exposures to match"]
    header += ["added, share on m"] if withMedium else []
    rows = []
    for row in added.itertuples():
        cells = [row.detector + (" †" if row.fitted else "")]
        cells += [_number(row.biasNoise, ".3f"), _number(row.darkNoise, ".3f"), _number(row.added, ".3f")]
        cells += [_number(row.inForceShared, ".2f")] if withShared else []
        cells += [_number(row.inForcePlanes, ".2f")] if withPlanes else []
        if withOwn:
            cells += [_number(row.own, ".1f"), _percent(row.share)]
            cells += [_percent(row.shareInForce)] if withShared or withPlanes else []
            cells += [_number(1 / row.share if row.share > 0 else np.nan, ".0f")]
        cells += [_percent(row.shareMedium)] if withMedium else []
        rows.append(cells)
    out += ["", *_lines(header, rows)]
    notes = []
    if withOwn:
        notes.append(
            "The share is of the exposure's own median variance on sky-fiber traces, with the variance planes "
            "of the masters it was reduced with taken off "
            f"({int(ownVariance['nVisits'].max())} exposures). Exposures to match: the number of coadded "
            "exposures at which the candidates' noise equals the coadd's own."
        )
        if withShared and withPlanes:
            notes.append(
                "The share in force is of what is measured between held-out frames where that column has a "
                "value, and of the variance planes' otherwise."
            )
    if len(added) and added["fitted"].any():
        notes.append(
            "† ISR fits the dark's amplitude to each exposure here: the candidates' column is for a dark scaled "
            "to the exposure time, and what is measured between held-out frames holds the factors fitted to them."
        )
    if len(added):
        sources = sorted({*added["biasSource"], *added["darkSource"]} - {"half-masters"})
        if sources:
            each = [_sources(added, kind) for kind in KINDS]
            notes.append("Noise read from: " + "; ".join(each) + ".")
    out += [line for note in notes for line in ("", note)]

    # ---------------------------------------------------------------- half-masters
    if len(byHalf):
        out += ["", "## Half-masters", ""]
        out += [
            "Each candidate's input frames were reduced again and combined in halves: alternate frames, which "
            "differ by noise only, and the first half in time against the second, which also differ by any "
            "change with time. The block columns are the scatter of 64-pixel block means over what white noise "
            "of the per-pixel size gives."
        ]
        header = ["master", "detector", "variance plane (e⁻)", "alternate frames (e⁻)", "early-late (e⁻)"]
        header += [
            "blocks, alternate",
            "blocks, early-late",
            "early-late level (e⁻)",
            "rebuilt, share of noise",
        ]
        rows = [
            [
                row.kind,
                row.detector,
                _number(row.plane, ".3f"),
                _number(row.noise, ".3f"),
                _number(row.noiseEarlyLate, ".3f"),
                _number(row.blocks, ".2f"),
                _number(row.blocksEarlyLate, ".2f"),
                _number(row.levelEarlyLate, ".3f"),
                _number(row.rebuilt, ".3f"),
            ]
            for row in byHalf.itertuples()
        ]
        out += ["", *_lines(header, rows)]
        out += [
            "",
            "Rebuilt: how far the mean of the two alternate-frame halves is from the candidate, as a share of "
            "the candidate's noise.",
        ]

    # ---------------------------------------------------------------- held-out frames
    if len(heldOut):
        out += ["", "## Held-out dark frames", ""]
        out += [
            "Two dark frames that are in no master share nothing but the masters subtracted from both, so the "
            "covariance between them is the variance the masters added. It is measured from adjacent-pixel "
            "differences, between every pair of frames of the same length, reduced with the candidates and with "
            "the masters in force. Control: one frame reduced with the candidates against another with the "
            "masters in force. With a bias and a dark as candidates they share no master; with one kind alone "
            "they share the other, in force, by a known amount. How far the control is from that is what the "
            "method gives for nothing. The prediction is from the candidates' noise above, and for the masters "
            "in force from their variance planes. A frame the masters in force were built from is not held out "
            "of them, and is reduced with the candidates only."
        ]
        if "shared" in figures:
            out += ["", f"![Variance shared by pairs of held-out frames, per detector]({figures['shared']})"]
        names = {"candidate": "candidates", "inForce": "in force", "control": "control"}
        for group, table in heldOut.groupby("group", sort=False):
            out += ["", f"### {group}", ""]
            header = ["detector", "reduced with", "frames", "pairs", "shared (e⁻²)", "single pairs (e⁻²)"]
            header += ["predicted (e⁻²)", "level left (e⁻)", "block scatter (e⁻)", "own variance (e⁻²)"]
            rows = []
            order = {name: place for place, name in enumerate(_order(table["detector"]))}
            table = table.assign(
                place=table["detector"].map(order), which=table["config"].map(list(names).index)
            ).sort_values(["place", "which"])
            marked = set(table.loc[table["fitted"], "detector"])
            for row in table.itertuples():
                rows.append(
                    [
                        row.detector + (" †" if row.detector in marked else ""),
                        names[row.config],
                        _number(row.nFrames, ".0f"),
                        _number(row.nPairs, ".0f"),
                        _number(row.shared, ".2f"),
                        _range([row.sharedLow, row.sharedHigh]),
                        _number(row.predicted, ".2f"),
                        _number(row.level, ".2f"),
                        _number(row.blockSigma, ".3f"),
                        _number(row.ownVariance, ".1f"),
                    ]
                )
            out += _lines(header, rows)
        out += [
            "",
            "Level left: the median of a reduced frame. Block scatter: the scatter of its 32-pixel block "
            "medians. Own variance: the frame's own per-pixel variance, from the same differences.",
        ]
        for config, name in (("candidate", "the candidates"), ("inForce", "the masters in force")):
            if f"residual-{config}" in figures:
                out += [
                    "",
                    f"![What is left of the held-out frames reduced with {name}]({figures[f'residual-{config}']})",
                ]

        # ------------------------------------------------------------ fitted detectors
        fitted = heldOut[heldOut["fitted"] & (heldOut["config"] != "control")]
        if len(fitted):
            names = " ".join(_order(fitted["detector"]))
            out += ["", f"## Dark fitted per exposure: {names}", ""]
            out += [
                "ISR subtracts no dark by dark time here. It fits the master's amplitude in a box of the "
                "detector and subtracts the master times that factor, so the master's noise is multiplied by "
                "it and a bias no longer cancels at the dark frames' length. The factor is the time the dark "
                "was scaled to over the frame's dark time. One factor scales the whole master, so where the "
                "detector does not follow the box a level is left: see the maps of what is left above."
            ]
            header = [
                "detector",
                "frames",
                "reduced with",
                "factor fitted",
                "shared (e⁻²)",
                "predicted (e⁻²)",
                "level left (e⁻)",
                "block scatter (e⁻)",
            ]
            rows = [
                [
                    row.detector,
                    row.group,
                    {"candidate": "candidates", "inForce": "in force"}[row.config],
                    _range([row.scaleLow, row.scaleHigh]),
                    _number(row.shared, ".2f"),
                    _number(row.predicted, ".2f"),
                    _number(row.level, ".2f"),
                    _number(row.blockSigma, ".3f"),
                ]
                for row in fitted.sort_values(["detector", "group", "config"]).itertuples()
            ]
            out += ["", *_lines(header, rows)]
            noise = _Noise(halves, masters)
            each = []
            for detector in _order(fitted["detector"]):
                mine = fitted[(fitted["detector"] == detector) & (fitted["config"] == "candidate")]
                latest = grouped[(grouped["detector"] == detector) & (grouped["config"] == "inForce")]
                if mine.empty or latest.empty:
                    continue
                latest = latest.sort_values("visit").iloc[-1]
                bias, dark, frameTime, other = noise.of(
                    "candidate", detector, latest.inForceBias, latest.inForceDark
                )
                low, high = mine["scaleLow"].min(), mine["scaleHigh"].max()
                values = [
                    addedVariance(bias, dark, factor * exposureTime, frameTime, other)
                    for factor in (low, high)
                ]
                each.append(
                    f"{detector} {values[0]:.3f} e⁻² at a factor of {low:.2f} and {values[1]:.3f} at {high:.2f}"
                )
            if each:
                out += [
                    "",
                    f"Over the factors fitted to the held-out frames, the candidates add to a {exposureTime:g} s "
                    "exposure: " + "; ".join(each) + ".",
                ]
            if "regions" in figures:
                out += ["", f"![Shared variance over the detector, by region]({figures['regions']})"]
    return "\n".join(out) + "\n"


def _sources(added: pd.DataFrame, kind: str) -> str:
    """Return where one kind's noise was read from, with the detectors when it is not the same for all."""
    column = f"{kind}Source"
    sources = added.groupby(column, sort=False)["detector"].apply(lambda names: " ".join(_order(names)))
    if len(sources) == 1:
        return f"{kind} from {sources.index[0]}" if sources.index[0] != "in force" else f"{kind} in force"
    return f"{kind} from " + ", ".join(f"{source} ({names})" for source, names in sources.items())
