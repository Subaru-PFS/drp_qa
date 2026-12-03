"""`drpQa.py calib biasDark`: the commands, the tables and the report, on synthetic masters and a stub Butler.

The masters are built here from frames of white noise, as cp_pipe builds them (a bias is the mean of its
frames; a dark is the mean of its frames less the bias, per second), and subtracted from dark frames that
are in none, as ISR does. Detector b1 has its dark subtracted by dark time. On r3 the dark is scaled to a
time fitted to each frame, which the stub ``isr_log`` states as ISR's does; the stub holds no
``isr_metadata`` unless a test stores one, as a reduction made before ISR recorded the scale there.
"""

import itertools
import json
import sys
import types
import uuid
from fnmatch import fnmatch
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from pfs.drp.qa.comparison import butlerQueries, calibMasters, calibMastersCli
from pfs.drp.qa.metrics.masterNoise import addedVariance

SHAPE = (384, 768)
READ_NOISE = 3.0
DARK_RATE = 0.004
BUTLER = "/work/datastore"
PREFIX = "u/me/masters"
BIAS, DARK = "u/me/bias.new", "u/me/dark.new"
DETECTORS = (("b", 1), ("r", 3))
HELD_OUT = (9001, 9002, 9003, 9004)
EXPOSURE_TIME = 900.0
#: The candidates: frames, and the dark frames' length. The masters in force: fewer and shorter.
N_BIAS, N_DARK, FRAME_TIME = 40, 40, 900.0
N_BEFORE, TIME_BEFORE = 10, 300.0
#: A frame the dark in force was built from: not held out of it.
IN_FORCE_INPUT = 205
#: What ISR scales the dark to on r3, over the dark time, for each held-out frame.
FACTORS = dict(zip(HELD_OUT, (0.4, 0.9, 1.3, 1.7), strict=True))


def exposure(image, variance=None, darkTime=0.0, metadata=None):
    """Stand in for an ``lsst.afw.image.Exposure``."""
    variance = np.full(image.shape, 1.0) if variance is None else variance
    return SimpleNamespace(
        image=SimpleNamespace(array=image),
        mask=SimpleNamespace(array=np.zeros(image.shape, dtype=int)),
        variance=SimpleNamespace(array=np.broadcast_to(variance, image.shape)),
        visitInfo=SimpleNamespace(darkTime=darkTime, exposureTime=darkTime),
        getMetadata=lambda: SimpleNamespace(toDict=lambda: metadata or {}),
    )


def header(visits, expTime):
    """Return a master's header naming its inputs, as cp_pipe writes it."""
    out = {}
    for index, visit in enumerate(visits):
        out[f"CPP_INPUT_{index}"] = visit
        out[f"CPP_INPUT_DATE_{index}"] = f"2026-10-{1 + index // 10:02d}T10:{index % 60:02d}:00"
        out[f"CPP_INPUT_EXPT_{index}"] = expTime
        out[f"CPP_INPUT_SCALE_{index}"] = 1.0
    return out


class MissingCollectionError(LookupError):
    """Stands in for ``lsst.daf.butler.MissingCollectionError``."""


class StubButler:
    """A Butler of masters by collection and of reduced frames by collection and visit."""

    def __init__(self):
        self.masters = {}  # (kind, collection, arm, spectrograph) -> exposure
        self.frames = {}  # (collection, visit, arm, spectrograph) -> exposure
        self.logs = {}  # (collection, visit, arm, spectrograph) -> messages
        self.metadata = {}  # (collection, visit, arm, spectrograph) -> ISR's task metadata
        self.provenance = {}  # (visit, arm, spectrograph) -> the postISRCCD's header
        self.byId = {}
        self.collections = SimpleNamespace(query_info=self.runs)

    def runs(self, pattern):
        """Return the RUNs matching a pattern, and a chain beside them that is not one."""
        names = sorted({ref.run for ref, _ in self.masters.values() if fnmatch(ref.run, pattern)})
        infos = [SimpleNamespace(name=name, type=SimpleNamespace(name="RUN")) for name in names]
        chain = SimpleNamespace(name=pattern.replace("*", "chain"), type=SimpleNamespace(name="CHAINED"))
        return [*infos, chain]

    def addMaster(self, kind, collection, arm, spectrograph, master):
        ref = SimpleNamespace(
            id=uuid.uuid5(uuid.NAMESPACE_URL, f"{kind}/{collection}/{arm}{spectrograph}"),
            # A candidate is certified into its collection from the RUN it was built in, elsewhere.
            run=f"{collection}Gen/run" if collection in (BIAS, DARK) else f"{collection}/run",
            key=(kind, collection, arm, spectrograph),
        )
        self.masters[ref.key] = (ref, master)
        self.byId[ref.id] = ref

    def query_dimension_records(self, element, where, bind, explain=True):
        assert element == "visit" and "visit = visitId" in where
        # A visit the Butler does not know has no record.
        return [] if bind["visitId"] >= 99000 else [SimpleNamespace(timespan=("when", bind["visitId"]))]

    def find_dataset(self, kind, dataId, collections=None, timespan=None, **kwargs):
        """Find a certified master: as daf_butler, only through the time it is asked for."""
        assert "visit" not in dataId  # a visit in the data ID does not resolve a calibration
        if timespan is None:
            return None
        for collection in collections:
            found = self.masters.get((kind, collection, dataId["arm"], dataId["spectrograph"]))
            if found is not None and collection == "PFS/defaults":
                return found[0]
        return None

    def query_datasets(self, kind, collections, where, bind, find_first, limit, explain):
        """Find a master whatever its validity range; an output collection chains its inputs after its own RUNs."""
        assert find_first and limit == 1 and not explain
        searched = []
        for collection in collections:
            if collection.startswith("u/nobody"):
                raise MissingCollectionError(collection)
            searched.append(collection)
            if collection.startswith(PREFIX):
                searched.append("PFS/defaults")
        for collection in searched:
            for (aKind, name, arm, spectrograph), (ref, _) in self.masters.items():
                mine = (aKind, arm, spectrograph) == (kind, bind["armName"], bind["spectrographId"])
                if mine and collection in (name, ref.run):
                    return [ref]
        return []

    def get_dataset(self, identifier):
        return self.byId[identifier]

    def get(self, what, collections=None, **dataId):
        if not isinstance(what, str):
            return self.masters[what.key][1]
        collections = [collections] if isinstance(collections, str) else collections
        if what == "postISRCCD.metadata":
            key = (dataId["visit"], dataId["arm"], dataId["spectrograph"])
            if key not in self.provenance:
                raise LookupError(f"no {what} for {dataId}")
            return self.provenance[key]
        if what == "isr_metadata":
            for collection in collections:
                key = (collection, dataId["visit"], dataId["arm"], dataId["spectrograph"])
                if key in self.metadata:
                    return SimpleNamespace(to_dict=lambda key=key: self.metadata[key])
            raise LookupError(f"no {what} for {dataId} in {collections}")
        store = self.logs if what == "isr_log" else self.frames
        for collection in collections:
            key = (collection, dataId["visit"], dataId["arm"], dataId["spectrograph"])
            if key in store:
                if what == "isr_log":
                    return [SimpleNamespace(message=message) for message in store[key]]
                return store[key]
        raise LookupError(f"no {what} for {dataId} in {collections}")


def noise(rng, number, level=0.0):
    return level + READ_NOISE * rng.standard_normal((number, *SHAPE))


@pytest.fixture(scope="module")
def world():
    """Candidate masters with their halves, the masters in force, and held-out frames reduced both ways."""
    rng = np.random.default_rng(20261130)
    butler = StubButler()
    candidateRuns = {
        "candidate": calibMasters.isrCollection(PREFIX, "new"),
        "inForce": calibMasters.isrCollection(PREFIX, "inForce"),
    }
    for arm, spectrograph in DETECTORS:
        biasFrames = noise(rng, N_BIAS)
        bias = biasFrames.mean(axis=0)
        darkFrames = noise(rng, N_DARK, level=DARK_RATE * FRAME_TIME)
        dark = (darkFrames.mean(axis=0) - bias) / FRAME_TIME
        biasVisits, darkVisits = range(1000, 1000 + N_BIAS), range(2000, 2000 + N_DARK)
        butler.addMaster(
            "bias",
            BIAS,
            arm,
            spectrograph,
            exposure(bias, READ_NOISE**2 / N_BIAS, metadata=header(biasVisits, 0.0)),
        )
        butler.addMaster(
            "dark",
            DARK,
            arm,
            spectrograph,
            exposure(dark, READ_NOISE**2 / N_DARK / FRAME_TIME**2, metadata=header(darkVisits, FRAME_TIME)),
        )
        halves = calibMasters.splitHalves(range(N_BIAS))
        for half, members in halves.items():
            butler.addMaster(
                "bias",
                calibMasters.halfCollection(PREFIX, "bias", "new", half, arm),
                arm,
                spectrograph,
                exposure(biasFrames[members].mean(axis=0)),
            )
            butler.addMaster(
                "dark",
                calibMasters.halfCollection(PREFIX, "dark", "new", half, arm),
                arm,
                spectrograph,
                exposure((darkFrames[members].mean(axis=0) - bias) / FRAME_TIME),
            )
        biasBefore = noise(rng, N_BEFORE).mean(axis=0)
        darkBefore = (
            noise(rng, N_BEFORE, level=DARK_RATE * TIME_BEFORE).mean(axis=0) - biasBefore
        ) / TIME_BEFORE
        butler.addMaster(
            "bias",
            "PFS/defaults",
            arm,
            spectrograph,
            exposure(biasBefore, READ_NOISE**2 / N_BEFORE, metadata=header(range(100, 100 + N_BEFORE), 0.0)),
        )
        butler.addMaster(
            "dark",
            "PFS/defaults",
            arm,
            spectrograph,
            exposure(
                darkBefore,
                READ_NOISE**2 / N_BEFORE / TIME_BEFORE**2,
                metadata=header(range(200, 200 + N_BEFORE), TIME_BEFORE),
            ),
        )
        # One of the frames the dark in force was built from, reduced both ways like the held-out ones.
        for collection in candidateRuns.values():
            key = (collection, IN_FORCE_INPUT, arm, spectrograph)
            butler.frames[key] = exposure(noise(rng, 1)[0], READ_NOISE**2, darkTime=EXPOSURE_TIME)
        for visit in HELD_OUT:
            scaled = EXPOSURE_TIME * (FACTORS[visit] if (arm, spectrograph) == ("r", 3) else 1.0)
            (raw,) = noise(rng, 1, level=DARK_RATE * scaled)
            for config, (aBias, aDark) in {
                "candidate": (bias, dark),
                "inForce": (biasBefore, darkBefore),
            }.items():
                key = (candidateRuns[config], visit, arm, spectrograph)
                butler.frames[key] = exposure(
                    raw - aBias - scaled * aDark, READ_NOISE**2, darkTime=EXPOSURE_TIME
                )
                butler.logs[key] = ["Applying dark", "Something else"]
                if (arm, spectrograph) == ("r", 3):
                    message = f"Scaled dark exposure by {scaled:.1f} ({scaled / EXPOSURE_TIME:.3f}/second)"
                    butler.logs[key].append(message)
    return butler


def arguments(tmp_path=None, **overrides):
    values = {
        "bias": f"new={BIAS}",
        "dark": f"new={DARK}",
        "prefix": PREFIX,
        "detectors": ["b1", "r3"],
        "jobs": 12,
        "butler": BUTLER,
        "inputs": ["PFS/defaults"],
        "rebuild": False,
        "dry_run": True,
        "output": str(tmp_path) if tmp_path is not None else "out",
        "heldout": list(HELD_OUT),
        "reference": [],
        "reference_collection": ["drpActor/reductions", "PFS/raw/pfsConfig"],
        "exposure_time": None,
    }
    return SimpleNamespace(**(values | overrides))


@pytest.fixture(scope="module")
def tables(world):
    """Return what ``run`` stores for the world: masters, inputs, halves, frames, pairs and the maps."""
    args = arguments()
    cands = calibMastersCli.candidates(args)
    masters, inputs = calibMastersCli.readCandidates(world, args, cands)
    halves = calibMastersCli.measureHalves(world, args, cands, masters, inputs)
    calibMastersCli._state.clear()
    calibMastersCli._state.update(
        butler=world,
        visits=list(HELD_OUT),
        inputs=["PFS/defaults"],
        collections={
            "candidate": calibMasters.isrCollection(PREFIX, "new"),
            "inForce": calibMasters.isrCollection(PREFIX, "inForce"),
        },
    )
    results = [calibMastersCli._measureHeldOut(job) for job in DETECTORS]
    frames = pd.DataFrame([row for result in results for row in result[0]])
    pairs = pd.DataFrame([row for result in results for row in result[1]])
    maps = {key: value for result in results for key, value in result[2].items()}
    inForce = pd.DataFrame([row for result in results for row in result[3]])
    return SimpleNamespace(
        candidates=masters,
        inputs=inputs,
        halves=halves,
        frames=frames,
        pairs=pairs,
        maps=maps,
        inForce=inForce,
        masters=pd.concat([masters, inForce], ignore_index=True),
        cands=cands,
    )


# ------------------------------------------------------------------ inputs, halves and commands


def testMasterInputsAreReadFromTheHeaderInTimeOrder():
    metadata = header([30, 10, 20], 900.0) | {"CPP_INPUT_DATE_1": "2026-09-30T08:00:00", "OTHER": 1}
    inputs = calibMasters.masterInputs(metadata)
    assert list(inputs["visit"]) == [10, 30, 20]
    assert set(inputs["expTime"]) == {900.0}
    assert calibMasters.masterInputs({"SIMPLE": True}).empty


def testHalvesAreAlternateFramesAndEarlyAgainstLate():
    halves = calibMasters.splitHalves([1, 2, 3, 4, 5, 6, 7])
    assert halves == {"A": [1, 3, 5, 7], "B": [2, 4, 6], "early": [1, 2, 3], "late": [4, 5, 6, 7]}
    # Each pair holds every frame once.
    assert (
        sorted(halves["A"] + halves["B"]) == sorted(halves["early"] + halves["late"]) == [1, 2, 3, 4, 5, 6, 7]
    )
    with pytest.raises(ValueError, match="at least two"):
        calibMasters.splitHalves([1, 2, 3])


def testADarksFramesAreReducedWithTheBiasItWasBuiltWith():
    args = arguments()
    cands = calibMastersCli.candidates(args)
    inputs = calibMastersCli.reduceInputs(args, cands, "dark")
    command = calibMasters.reduceCommand(BUTLER, "dark", inputs, f"{PREFIX}/tmp.new.r", [5, 6], "r", [3], 12)
    assert command[command.index("-i") + 1] == f"{BIAS},PFS/defaults"
    assert command[command.index("-p") + 1] == "$DRP_STELLA_DIR/pipelines/dark.yaml#isr,dark"
    assert command[command.index("-o") + 1] == f"{PREFIX}/tmp.new.r"
    assert command[command.index("-j") + 1] == "12"
    assert command[command.index("-d") + 1] == (
        "instrument = 'PFS' AND arm = 'r' AND spectrograph IN (3) AND visit IN (5, 6)"
    )
    # A bias's frames are reduced with the inputs as they are, and so is a dark given without its bias.
    assert calibMastersCli.reduceInputs(args, cands, "bias") == ["PFS/defaults"]
    alone = calibMastersCli.candidates(arguments(bias=None))
    assert calibMastersCli.reduceInputs(args, alone, "dark") == ["PFS/defaults"]
    # Negative control: the bias after the inputs would resolve the bias in force instead.
    assert not command[command.index("-i") + 1].startswith("PFS/defaults")


def testAHalfIsCombinedFromItsOwnFramesIntoARunOfItsOwn():
    collection = calibMasters.halfCollection(PREFIX, "bias", "new", "early", "b")
    output = calibMasters.halfRun(collection, "20261201T010000Z", "b", 1)
    assert output == f"{PREFIX}/bias.new.early.b/20261201T010000Z.b1"
    command = calibMasters.combineCommand(BUTLER, "bias", f"{PREFIX}/tmp.new.b", output, [1, 2], "b", [1])
    assert command[command.index("-i") + 1] == f"{PREFIX}/tmp.new.b"
    assert command[command.index("--output-run") + 1] == output
    # Negative control: no output collection is defined, which pipetask would refuse to write to twice.
    assert "-o" not in command
    assert command[command.index("-p") + 1] == "$DRP_STELLA_DIR/pipelines/bias.yaml#cpBiasCombine"
    assert command[command.index("-d") + 1].endswith("visit IN (1, 2)")
    dark = calibMasters.combineCommand(BUTLER, "dark", "tmp", "out", [1], "r", None)
    assert dark[dark.index("-p") + 1].endswith("dark.yaml#darkCombine")
    assert "spectrograph" not in dark[dark.index("-d") + 1]


def testHeldOutFramesAreReducedWithTheCandidatesFirst():
    args = arguments()
    cands = calibMastersCli.candidates(args)
    inputs = calibMastersCli.heldOutInputs(args, cands)
    assert inputs == [DARK, BIAS, "PFS/defaults"]
    command = calibMasters.isrCommand(BUTLER, inputs, f"{PREFIX}/isr.new", HELD_OUT, None, 12)
    assert command[command.index("-p") + 1] == "$DRP_STELLA_DIR/pipelines/reduceExposure.yaml#isr"
    assert command[command.index("-d") + 1] == (
        "instrument = 'PFS' AND arm IN ('b', 'r') AND visit IN (9001, 9002, 9003, 9004)"
    )
    narrowed = calibMasters.isrCommand(BUTLER, inputs, "out", [1], ["r3", "b1"], 12)
    assert narrowed[narrowed.index("-d") + 1] == (
        "instrument = 'PFS' AND ((arm = 'r' AND spectrograph = 3) OR (arm = 'b' AND spectrograph = 1)) AND visit IN (1)"
    )
    # A bias alone is checked with the dark in force, and names the collection.
    alone = calibMastersCli.candidates(arguments(dark=None))
    assert calibMastersCli.heldOutInputs(args, alone) == [BIAS, "PFS/defaults"]
    assert calibMastersCli.heldOutLabel(alone) == "new"
    # Negative control: the masters in force are not put before the candidates.
    assert command[command.index("-i") + 1].split(",")[-1] == "PFS/defaults"


def testACollectionOfReducedFramesIsRemovedWithItsRuns():
    """Left behind, the collection would refuse a later write once its inputs had changed."""
    assert calibMasters.removeCommands(BUTLER, f"{PREFIX}/tmp.new.b") == [
        ["butler", "remove-runs", BUTLER, f"{PREFIX}/tmp.new.b/*", "--no-confirm", "--force"],
        ["butler", "remove-collections", BUTLER, f"{PREFIX}/tmp.new.b", "--no-confirm"],
    ]


def testDarkScaleIsReadFromIsrsLog():
    messages = ["Applying dark", "Scaled dark exposure by 1153.4 (1.214/second)"]
    assert calibMasters.darkScaleFromLog(messages) == 1153.4
    assert calibMasters.darkScaleFromLog(["Scaled dark exposure by -12.0 (-0.013/second)"]) == -12.0
    # Where ISR subtracts the dark by dark time it logs no scale.
    assert calibMasters.darkScaleFromLog(["Applying dark"]) is None


def testDarkScaleIsReadFromIsrsMetadataFirst(world):
    """ISR's own scalars are the ``isr`` section of its metadata; its log is for reductions without it."""
    nested = {
        "isr": {"darkScale": 355.4088, "darkScalePerSecond": 1.185},
        "isr:assembleCcd": {"darkScale": 9.9},
    }
    assert calibMasters.darkScaleFromMetadata(nested) == 355.4088
    assert calibMasters.darkScaleFromMetadata({"darkScale": 12.5}) == 12.5
    assert calibMasters.darkScaleFromMetadata({"isr": {"nCR": 3}}) is None
    assert calibMasters.darkScaleFromMetadata(None) is None

    collection = calibMasters.isrCollection(PREFIX, "new")
    key = (collection, HELD_OUT[0], "r", 3)
    logged = butlerQueries.readDarkScale(world, HELD_OUT[0], "r", 3, collection)
    assert logged == pytest.approx(FACTORS[HELD_OUT[0]] * EXPOSURE_TIME)
    try:
        world.metadata[key] = {"isr": {"darkScale": 361.2345}}
        assert butlerQueries.readDarkScale(world, HELD_OUT[0], "r", 3, collection) == 361.2345
        # Metadata from before ISR recorded the scale: the log still gives it.
        world.metadata[key] = {"isr": {"nCR": 3}}
        assert butlerQueries.readDarkScale(world, HELD_OUT[0], "r", 3, collection) == logged
        # Negative control: a detector ISR fits no dark on has neither.
        world.metadata[(collection, HELD_OUT[0], "b", 1)] = {"isr": {"nCR": 3}}
        assert butlerQueries.readDarkScale(world, HELD_OUT[0], "b", 1, collection) is None
    finally:
        world.metadata.clear()


def testACandidateIsLabelEqualsCollection():
    assert calibMastersCli.candidates(arguments()) == {
        "bias": {"label": "new", "collection": BIAS},
        "dark": {"label": "new", "collection": DARK},
    }
    for item in ("u/me/dark.new", "=u/me/dark.new", "new="):
        with pytest.raises(SystemExit, match="LABEL=COLLECTION"):
            calibMastersCli.candidates(arguments(dark=item))
    with pytest.raises(SystemExit, match="give a candidate"):
        calibMastersCli.candidates(arguments(bias=None, dark=None))
    with pytest.raises(SystemExit, match="b1 to b4 or r1 to r4"):
        calibMastersCli.detectorsOf(arguments(detectors=["n1"]))


# ------------------------------------------------------------------ the Butler readers, on the stub


def testAMasterIsFoundInItsCollectionOrByTheVisitsTime(world):
    candidate = butlerQueries.findMaster(world, "bias", "b", 1, BIAS)
    assert candidate.run == f"{BIAS}Gen/run"
    assert butlerQueries.findMaster(world, "bias", "b", 1, "u/nobody/bias") is None
    inForce = butlerQueries.findMaster(world, "bias", "b", 1, "PFS/defaults", visit=9001)
    assert inForce.run == "PFS/defaults/run"
    assert butlerQueries.findMaster(world, "bias", "b", 1, "PFS/defaults", visit=99001) is None
    # With the candidates first in the inputs, theirs are not the masters in force: those are certified.
    assert (
        butlerQueries.findMaster(world, "bias", "b", 1, [BIAS, "PFS/defaults"], visit=9001).id == inForce.id
    )


def testAHalfMasterIsReadFromTheRunsUnderItsCollection(world):
    """An output collection chains its inputs: searched itself, an empty one gives a master in force."""
    built = calibMasters.halfCollection(PREFIX, "dark", "new", "A", "b")
    assert butlerQueries.findHalfMaster(world, "dark", "b", 1, built).run == f"{built}/run"
    missing = calibMasters.halfCollection(PREFIX, "dark", "other", "A", "b")
    assert butlerQueries.findHalfMaster(world, "dark", "b", 1, missing) is None
    # A detector the RUNs under the collection do not hold was not built either.
    assert butlerQueries.findHalfMaster(world, "dark", "b", 2, built) is None
    # Negative control: a search of the collection itself finds the dark in force behind it.
    assert butlerQueries.findMaster(world, "dark", "b", 1, missing).run == "PFS/defaults/run"
    assert not calibMastersCli._halvesBuilt(world, arguments(), "dark", "other", "b", 1)
    assert calibMastersCli._halvesBuilt(world, arguments(), "dark", "new", "b", 1)


def testTheMastersAScienceExposureUsedAreReadFromItsProvenance(world):
    """ISR's output records the bias and dark it read; without it, the masters in force now are looked up."""
    used = {
        kind: butlerQueries.findMaster(world, kind, "r", 3, DARK if kind == "dark" else BIAS)
        for kind in ("bias", "dark")
    }
    world.provenance[7001, "m", 3] = {
        "LSST BUTLER INPUT 0 DATASETTYPE": "dark",
        "LSST BUTLER INPUT 0 ID": str(used["dark"].id),
        "LSST BUTLER INPUT 0 RUN": used["dark"].run,
        "LSST BUTLER INPUT 1 DATASETTYPE": "bias",
        "LSST BUTLER INPUT 1 ID": str(used["bias"].id),
        "LSST BUTLER INPUT 1 RUN": used["bias"].run,
        "LSST BUTLER INPUT 2 DATASETTYPE": "raw",
        "LSST BUTLER INPUT 2 ID": "0",
        "LSST BUTLER INPUT 2 RUN": "PFS/raw/all",
    }
    try:
        recorded = butlerQueries.mastersUsed(world, 7001, "m", 3, ["PFS/defaults"])
        assert recorded == {kind: (str(used[kind].id), "provenance") for kind in ("bias", "dark")}
        # No postISRCCD stored: the m arm's masters are those of the r detector, in force for the visit.
        looked = butlerQueries.mastersUsed(world, 7002, "m", 3, ["PFS/defaults"])
        inForce = butlerQueries.findMaster(world, "dark", "r", 3, "PFS/defaults", visit=7002)
        assert looked["dark"] == (str(inForce.id), "lookup")
        # Negative control: what was recorded is not what is in force.
        assert recorded["dark"][0] != looked["dark"][0]
    finally:
        world.provenance.clear()


def testAReferenceExposureGivesTheVarianceOnItsSkyTraces(world, monkeypatch):
    variance = np.full(SHAPE, 12.0)
    variance[:, 98:103] = 50.0
    key = ("drpActor/reductions", 7003, "b", 1)
    world.frames[key] = exposure(np.zeros(SHAPE), variance, darkTime=EXPOSURE_TIME)
    monkeypatch.setattr(butlerQueries, "readSkyTraces", lambda *args, **kwargs: np.full((1, SHAPE[0]), 100.0))
    calibMastersCli._state.clear()
    calibMastersCli._state.update(butler=world, reference=["drpActor/reductions", "PFS/defaults"])
    try:
        row = calibMastersCli._measureReference((7003, "b", 1))
        assert row["var50"] == 50.0 and row["nSky"] == 1 and row["scaleTime"] == EXPOSURE_TIME
        assert row["source"] == "lookup"
        assert row["biasPlane"] == pytest.approx(READ_NOISE**2 / N_BEFORE)
        assert row["darkPlane"] == pytest.approx(READ_NOISE**2 / N_BEFORE / TIME_BEFORE**2)
        # A detector with no reduction is left out.
        assert calibMastersCli._measureReference((7003, "r", 3)) is None
    finally:
        del world.frames[key]
    master = butlerQueries.readMaster(
        world, butlerQueries.findMaster(world, "dark", "r", 3, DARK), image=False
    )
    assert "image" not in master
    assert master["variancePlane"] == pytest.approx(READ_NOISE**2 / N_DARK / FRAME_TIME**2)
    assert butlerQueries.readMaster(world, master["id"])["image"].shape == SHAPE


def testCandidatesAreReadWithTheirInputs(tables):
    assert set(tables.candidates["config"]) == {"candidate"}
    dark = tables.candidates[tables.candidates["kind"] == "dark"]
    assert set(dark["frameTime"]) == {FRAME_TIME} and set(dark["nInputs"]) == {N_DARK}
    assert len(tables.inputs) == len(DETECTORS) * (N_BIAS + N_DARK)


# ------------------------------------------------------------------ the measurements end to end


def testHalfMastersGiveEachCandidatesNoise(tables):
    byHalf = calibMasters.halfTable(tables.halves, EXPOSURE_TIME)
    assert len(byHalf) == 2 * len(DETECTORS)
    bias, dark = byHalf[byHalf["kind"] == "bias"], byHalf[byHalf["kind"] == "dark"]
    assert bias["noise"].to_numpy() == pytest.approx(READ_NOISE / np.sqrt(N_BIAS), rel=0.04)
    # Both halves of the dark had the same bias subtracted, so the dark's noise is without the bias's.
    assert dark["noise"].to_numpy() == pytest.approx(READ_NOISE / np.sqrt(N_DARK), rel=0.04)
    assert dark["plane"].to_numpy() == pytest.approx(READ_NOISE / np.sqrt(N_DARK))
    assert (byHalf["drift"] < calibMasters.DRIFT_RATIO_LIMIT).all()
    assert (byHalf["rebuilt"] < calibMasters.REBUILT_LIMIT).all()
    # Negative control: the dark as stored is per second, not per exposure.
    assert tables.halves.loc[tables.halves["kind"] == "dark", "sigmaAB1"].max() < 0.01


def testHeldOutFramesAreMeasuredBothWaysAndAsControl(tables):
    frames, pairs = tables.frames, tables.pairs
    assert len(frames) == 2 * len(DETECTORS) * len(HELD_OUT)
    nPairs = len(list(itertools.combinations(HELD_OUT, 2)))
    assert pairs.groupby("config").size().to_dict() == {
        "candidate": nPairs * len(DETECTORS),
        "inForce": nPairs * len(DETECTORS),
        "control": 2 * nPairs * len(DETECTORS),
    }
    r3 = frames[frames["arm"] == "r"]
    assert r3["fitted"].all() and not frames.loc[frames["arm"] == "b", "fitted"].any()
    assert (r3["scaleTime"] / r3["darkTime"]).round(3).tolist() == [0.4, 0.4, 0.9, 0.9, 1.3, 1.3, 1.7, 1.7]
    assert set(tables.inForce["config"]) == {"inForce"} and len(tables.inForce) == 2 * len(DETECTORS)
    assert set(tables.inForce.loc[tables.inForce["kind"] == "dark", "frameTime"]) == {TIME_BEFORE}
    assert f"residual:candidate:b1:{HELD_OUT[0]}" in tables.maps
    assert tables.maps[f"regions:inForce:r3:{HELD_OUT[0]}:{HELD_OUT[1]}"].shape == (8, 8)


def testAFrameTheMastersInForceWereBuiltFromIsReducedWithTheCandidatesOnly(world, stack, tmp_path, capsys):
    """Reduced with a dark it went into, a frame is reduced with itself: no test of that dark."""
    visits = [HELD_OUT[0], HELD_OUT[1], IN_FORCE_INPUT]
    assert calibMastersCli.inputsInForce(world, arguments(), visits) == [IN_FORCE_INPUT]
    calibMastersCli._state.clear()
    calibMastersCli._state.update(
        butler=world,
        visits=visits,
        inputs=["PFS/defaults"],
        collections={
            "candidate": calibMasters.isrCollection(PREFIX, "new"),
            "inForce": calibMasters.isrCollection(PREFIX, "inForce"),
        },
    )
    frames, pairs, _, _ = calibMastersCli._measureHeldOut(("b", 1))
    frames, pairs = pd.DataFrame(frames), pd.DataFrame(pairs)
    mine = frames[frames["visit"] == IN_FORCE_INPUT]
    assert mine["config"].tolist() == ["candidate"] and mine["inForceInput"].all()
    assert not frames.loc[frames["visit"] != IN_FORCE_INPUT, "inForceInput"].any()
    # It is in no pair reduced with the masters in force, nor in a control as the frame reduced with them.
    others = pairs[pairs["config"] != "candidate"]
    assert IN_FORCE_INPUT not in set(
        others.loc[others["config"] == "inForce", ["visit1", "visit2"]].to_numpy().ravel()
    )
    assert IN_FORCE_INPUT not in set(others.loc[others["config"] == "control", "visit2"])
    assert len(pairs[pairs["config"] == "candidate"]) == 3
    # Negative control: the stub holds the frame reduced with the masters in force; it is the rule that leaves it out.
    assert (calibMasters.isrCollection(PREFIX, "inForce"), IN_FORCE_INPUT, "b", 1) in world.frames

    # The command does not reduce it with the masters in force either.
    more = ["--detectors", "b1", "r3", "--stages", "heldout", "--dry-run", "--heldout", *map(str, visits)]
    assert calibMastersCli.main(argv(tmp_path, *more)) == 0
    out = capsys.readouterr().out
    assert "1 of the 3 held-out frames went into the masters in force for them (205)" in out
    assert f"-o {PREFIX}/isr.inForce" in out and "visit IN (9001, 9002)'" in out
    assert "visit IN (205, 9001, 9002)" in out


def testTheVarianceHeldOutFramesShareIsPredicted(tables):
    """Frames reduced with a set of masters share what `sharedMasterVariance` says of those masters."""
    predicted = calibMasters.predictPairs(tables.pairs, tables.frames, tables.halves, tables.masters)
    grouped = calibMasters.groupFrames(tables.frames)
    assert set(grouped["group"]) == {"900 s, 9001-9004"}
    table = calibMasters.heldOutTable(predicted, grouped).set_index(["config", "detector"])

    # b1, dark subtracted by dark time: the candidates' bias cancels at the dark frames' length.
    assert table.loc[("candidate", "b1"), "predicted"] == pytest.approx(READ_NOISE**2 / N_DARK, rel=0.08)
    assert table.loc[("candidate", "b1"), "shared"] == pytest.approx(
        table.loc[("candidate", "b1"), "predicted"], abs=0.05
    )
    # In force: 300 s frames scaled up three times, with a bias that is doubled.
    before = (4 + 9) * READ_NOISE**2 / N_BEFORE
    assert table.loc[("inForce", "b1"), "predicted"] == pytest.approx(before)
    assert table.loc[("inForce", "b1"), "shared"] == pytest.approx(before, rel=0.05)
    # Control: a frame reduced each way shares nothing.
    assert table.loc[("control", "b1"), "predicted"] == 0.0
    assert abs(table.loc[("control", "b1"), "shared"]) < 0.1

    # r3, dark scaled per frame: every pair by its own two factors.
    r3 = predicted[(predicted["detector"] == "r3") & (predicted["config"] != "control")]
    assert np.allclose(r3["covariance"], r3["predicted"], rtol=0.06, atol=0.06)
    assert table.loc[("candidate", "r3"), "fitted"] and not table.loc[("candidate", "b1"), "fitted"]
    assert table.loc[("candidate", "r3"), ["scaleLow", "scaleHigh"]].tolist() == pytest.approx([0.4, 1.7])

    # Negative control: by the frames' dark time, as on b1, the prediction for r3 is wrong.
    unscaled = tables.frames.assign(scaleTime=tables.frames["darkTime"])
    wrong = calibMasters.predictPairs(tables.pairs, unscaled, tables.halves, tables.masters)
    wrong = wrong[(wrong["detector"] == "r3") & (wrong["config"] == "inForce")]
    measured = r3[r3["config"] == "inForce"]
    assert not np.allclose(measured["covariance"], wrong["predicted"], rtol=0.06, atol=0.06)


def testACandidateBiasAloneIsPredictedWithTheDarkInForce(tables):
    """The dark in force was built with the bias in force, so a new bias does not cancel in it."""
    halves = tables.halves[tables.halves["kind"] == "bias"]
    masters = tables.masters[
        ~((tables.masters["config"] == "candidate") & (tables.masters["kind"] == "dark"))
    ]
    frame = (
        calibMasters.groupFrames(tables.frames).query("detector == 'b1' and config == 'candidate'").iloc[0]
    )
    noise = calibMasters._Noise(halves, masters)
    bias, dark, frameTime, other = noise.of("candidate", "b1", frame.inForceBias, frame.inForceDark)
    assert bias == pytest.approx(READ_NOISE**2 / N_BIAS, rel=0.08)
    assert (dark, frameTime) == (pytest.approx(READ_NOISE**2 / N_BEFORE / TIME_BEFORE**2), TIME_BEFORE)
    assert other == pytest.approx(READ_NOISE**2 / N_BEFORE)
    expected = bias + 9 * other + 9 * READ_NOISE**2 / N_BEFORE
    assert addedVariance(bias, dark, EXPOSURE_TIME, frameTime, other) == pytest.approx(expected)
    # Negative control: with the dark built with the candidate bias, the bias would enter four times.
    assert not np.isclose(addedVariance(bias, dark, EXPOSURE_TIME, frameTime), expected, rtol=0.1)


def reference(own=30.0):
    """Return reference exposures whose variance holds ``own`` and the masters' planes."""
    rows = []
    for visit in (7001, 7002, 7003):
        for arm, spectrograph in (("b", 1), ("r", 3), ("m", 3)):
            biasPlane, darkPlane = READ_NOISE**2 / N_BEFORE, READ_NOISE**2 / N_BEFORE / TIME_BEFORE**2
            level = own * (1.0 if arm != "m" else 0.5)
            rows.append(
                {
                    "visit": visit,
                    "arm": arm,
                    "spectrograph": spectrograph,
                    "var50": level + biasPlane + EXPOSURE_TIME**2 * darkPlane,
                    "biasPlane": biasPlane,
                    "darkPlane": darkPlane,
                    "scaleTime": EXPOSURE_TIME,
                }
            )
    return pd.DataFrame(rows)


def testTheReferenceIsTheExposuresOwnVariance():
    own = calibMasters.referenceVariance(reference()).set_index(["arm", "spectrograph"])
    assert own.loc[("b", 1), "own"] == pytest.approx(30.0)
    assert own.loc[("m", 3), "own"] == pytest.approx(15.0)
    assert own.loc[("b", 1), "nVisits"] == 3
    # Negative control: as stored, the variance holds the masters' as well.
    assert own.loc[("b", 1), "withMasters"] > 30.0 + 5
    assert calibMasters.referenceVariance(pd.DataFrame()).empty


def testAddedVarianceIsSetAgainstTheMastersInForceAndTheReference(tables):
    grouped = calibMasters.groupFrames(tables.frames)
    predicted = calibMasters.predictPairs(tables.pairs, tables.frames, tables.halves, tables.masters)
    own = calibMasters.referenceVariance(reference())
    added = calibMasters.addedTable(tables.halves, tables.masters, grouped, predicted, own, EXPOSURE_TIME)
    added = added.set_index("detector")
    assert list(added.index) == ["b1", "r3"]
    assert added.loc["b1", "added"] == pytest.approx(READ_NOISE**2 / N_DARK, rel=0.08)
    assert added.loc["b1", "inForcePlanes"] == pytest.approx(13 * READ_NOISE**2 / N_BEFORE)
    assert added.loc["b1", "inForceShared"] == pytest.approx(13 * READ_NOISE**2 / N_BEFORE, rel=0.05)
    assert added.loc["b1", "share"] == pytest.approx(added.loc["b1", "added"] / 30.0)
    assert added.loc["r3", "shareMedium"] == pytest.approx(2 * added.loc["r3", "share"])
    assert np.isnan(added.loc["b1", "shareMedium"])
    assert added.loc["r3", "fitted"] and not added.loc["b1", "fitted"]
    assert set(added["biasSource"]) == set(added["darkSource"]) == {"half-masters"}

    # At another exposure time no held-out frame is as long: the planes are all there is for the masters in force.
    shorter = calibMasters.addedTable(tables.halves, tables.masters, grouped, predicted, own, 450.0)
    assert shorter["inForceShared"].isna().all() and shorter["inForcePlanes"].notna().all()
    # The candidates' bias no longer cancels: half of it is left.
    expected = 0.25 * READ_NOISE**2 / N_BIAS + 0.25 * READ_NOISE**2 / N_DARK
    assert shorter.set_index("detector").loc["b1", "added"] == pytest.approx(expected, rel=0.08)

    # Without half-masters, the candidates' variance planes are used and named.
    planes = calibMasters.addedTable(pd.DataFrame(), tables.masters, grouped, predicted, own, EXPOSURE_TIME)
    assert set(planes["darkSource"]) == {"variance plane"}
    assert planes.set_index("detector").loc["b1", "added"] == pytest.approx(READ_NOISE**2 / N_DARK)


# ------------------------------------------------------------------ the report


def buildReport(tables, **overrides):
    values = {
        "candidates": tables.cands,
        "exposureTime": EXPOSURE_TIME,
        "halves": tables.halves,
        "masters": tables.masters,
        "frames": tables.frames,
        "pairs": tables.pairs,
        "reference": reference(),
        "inputs": tables.inputs,
    }
    return calibMasters.buildMasterReport(**(values | overrides))


def section(report, title):
    """Return one section of a report: from its heading to the next of the same level."""
    start = report.index(f"## {title}")
    end = report.find("\n## ", start + 1)
    return report[start : end if end > 0 else None]


def testTheReportAnswersEachQuestion(tables):
    report = buildReport(tables)
    for title in (
        "What stands out",
        "Noise added to a 900 s exposure",
        "Half-masters",
        "Held-out dark frames",
    ):
        assert f"## {title}" in report
    assert f"| dark (new) | `{DARK}` | {N_DARK} frames of 900 s |" in report
    added = section(report, "Noise added")
    assert "| r3 † |" in added and "| b1 |" in added
    assert "in force, between held-out frames" in added and "added, share on m" in added
    assert "### 900 s, 9001-9004" in section(report, "Held-out dark frames")
    # The detector whose dark ISR fits has its own section, with the factors fitted.
    fitted = section(report, "Dark fitted per exposure: r3")
    assert "0.40 to 1.70" in fitted
    assert "b1" not in fitted
    # What stands out: the fitted detector is named, and nothing else is against these candidates.
    found = section(report, "What stands out")
    assert "ISR fits the dark's amplitude to each exposure on r3" in found
    assert "do not reproduce" not in found and "early and late halves differ" not in found
    assert "add more" not in found


def testTheReportLeavesOutWhatWasNotMeasured(tables):
    empty = pd.DataFrame()
    report = buildReport(tables, frames=empty, pairs=empty, reference=empty)
    assert "## Half-masters" in report
    assert "Held-out" not in report and "added, share" not in report and "Dark fitted" not in report
    assert "Nothing does." in section(report, "What stands out")
    onlyHeldOut = buildReport(tables, halves=empty)
    assert "## Half-masters" not in onlyHeldOut and "## Held-out dark frames" in onlyHeldOut
    assert "Noise read from: bias from variance plane; dark from variance plane." in onlyHeldOut


def testWhatStandsOutNamesADriftARebuildAndANoisierCandidate(tables):
    halves = tables.halves.copy()
    r3Dark = (halves["kind"] == "dark") & (halves["arm"] == "r")
    halves.loc[r3Dark, "sigmaEL64"] *= 9  # the level changed while the frames were taken
    b1Bias = (halves["kind"] == "bias") & (halves["arm"] == "b")
    halves.loc[b1Bias, "rebuiltSigma"] = 0.5 * halves.loc[b1Bias, "sigmaAB1"]
    found = section(buildReport(tables, halves=halves), "What stands out")
    assert "The dark's early and late halves differ on r3" in found
    assert "The half-masters of the bias do not reproduce the candidate on b1" in found
    assert "early and late halves differ on b1" not in found

    # A candidate noisier than the masters in force is said to add more.
    noisy = tables.halves.copy()
    noisy.loc[noisy["kind"] == "dark", "sigmaAB1"] *= 10
    found = section(buildReport(tables, halves=noisy), "What stands out")
    assert "The candidates add more to a 900 s exposure than the masters in force" in found
    # And the frames then share less than predicted, by more than the control pairs scatter.
    assert "further from the prediction than any control pair is from its own" in found
    assert "b1 0.23 against 22." in found


def testACandidateIsSetAgainstWhatIsMeasuredWhereItIs(tables):
    """The variance planes of the masters in force understate them: they are used only without a measurement."""
    grouped = calibMasters.groupFrames(tables.frames)
    predicted = calibMasters.predictPairs(tables.pairs, tables.frames, tables.halves, tables.masters)
    own = calibMasters.referenceVariance(reference())
    added = calibMasters.addedTable(tables.halves, tables.masters, grouped, predicted, own, EXPOSURE_TIME)
    byHalf = calibMasters.halfTable(tables.halves, EXPOSURE_TIME)
    heldOut = calibMasters.heldOutTable(predicted, grouped)
    # Planes that state less than the candidates add, beside a measurement that says far more.
    added["inForcePlanes"] = 0.5 * added["added"]
    assert not any(
        "add more" in line for line in calibMasters.standsOut(added, byHalf, heldOut, EXPOSURE_TIME)
    )
    # Negative control: without the measurement the planes are all there is, and the candidates are listed.
    added["inForceShared"] = np.nan
    assert any("add more" in line for line in calibMasters.standsOut(added, byHalf, heldOut, EXPOSURE_TIME))


def testFramesAreLessFlatOnlyWhenEveryOneIs(tables):
    """A difference within the frames' own spread is not listed."""
    grouped = calibMasters.groupFrames(tables.frames)
    predicted = calibMasters.predictPairs(tables.pairs, tables.frames, tables.halves, tables.masters)
    heldOut = calibMasters.heldOutTable(predicted, grouped)
    empty = pd.DataFrame()
    b1 = heldOut["detector"] == "b1"
    candidate, inForce = b1 & (heldOut["config"] == "candidate"), b1 & (heldOut["config"] == "inForce")
    # The candidates' median above that in force, but their flattest frame below its least flat one.
    heldOut.loc[candidate, ["blockSigmaLow", "blockSigma", "blockSigmaHigh"]] = [0.119, 0.125, 0.130]
    heldOut.loc[inForce, ["blockSigmaLow", "blockSigma", "blockSigmaHigh"]] = [0.115, 0.120, 0.122]
    found = calibMasters.standsOut(
        empty, calibMasters.halfTable(empty, EXPOSURE_TIME), heldOut, EXPOSURE_TIME
    )
    assert not any("less flat" in line for line in found)
    heldOut.loc[candidate, "blockSigmaLow"] = 0.123
    found = calibMasters.standsOut(
        empty, calibMasters.halfTable(empty, EXPOSURE_TIME), heldOut, EXPOSURE_TIME
    )
    assert any("less flat" in line and "b1 0.123 against 0.122" in line for line in found)


def testTheControlOfACandidateBiasAloneSharesTheDarkInForce(tables):
    """Both reductions then subtract the dark in force: the control is predicted, and is not zero."""
    halves = tables.halves[tables.halves["kind"] == "bias"]
    masters = tables.masters[
        ~((tables.masters["config"] == "candidate") & (tables.masters["kind"] == "dark"))
    ]
    control = tables.pairs[(tables.pairs["config"] == "control") & (tables.pairs["arm"] == "b")]
    predicted = calibMasters.predictPairs(control, tables.frames, halves, masters)
    # 900 s frames with the 300 s dark in force: nine times its frames' noise, and six times its bias's.
    assert predicted["predicted"].to_numpy() == pytest.approx((9 + 6) * READ_NOISE**2 / N_BEFORE)
    # With the dark a candidate as well, nothing is shared.
    both = calibMasters.predictPairs(control, tables.frames, tables.halves, tables.masters)
    assert (both["predicted"] == 0.0).all()
    # A candidate dark alone: the bias in force cancels in its reduction at the dark frames' length.
    darkOnly = tables.masters[
        ~((tables.masters["config"] == "candidate") & (tables.masters["kind"] == "bias"))
    ]
    alone = calibMasters.predictPairs(
        control, tables.frames, tables.halves[tables.halves["kind"] == "dark"], darkOnly
    )
    assert alone["predicted"].to_numpy() == pytest.approx(0.0)


def testWhatACandidateAddsNeedsTheOtherMasterInForce(tables):
    """A dark alone, with no held-out frame to name the bias in force: the report says so, not nothing."""
    halves = tables.halves[tables.halves["kind"] == "dark"]
    masters = tables.candidates[tables.candidates["kind"] == "dark"]
    empty = pd.DataFrame()
    report = buildReport(tables, halves=halves, masters=masters, frames=empty, pairs=empty)
    found = section(report, "What stands out")
    assert "could not be worked out on b1 r3" in found and "Nothing does." not in found
    # With frames reduced with the candidates only, the masters in force are still known.
    onlyCandidates = tables.frames[tables.frames["config"] == "candidate"]
    known = buildReport(
        tables,
        halves=halves,
        masters=pd.concat([masters, tables.inForce]),
        frames=onlyCandidates,
        pairs=empty,
    )
    assert "could not be worked out" not in section(known, "What stands out")


# ------------------------------------------------------------------ the command


@pytest.fixture
def stack(world, monkeypatch):
    """Make ``lsst.daf.butler.Butler`` the stub, and refuse to run a command."""
    module = types.ModuleType("lsst.daf.butler")
    module.Butler = lambda *args, **kwargs: world
    for name in ("lsst", "lsst.daf"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lsst.daf.butler", module)

    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must not run a command")

    monkeypatch.setattr(calibMastersCli.subprocess, "Popen", refuse)


def argv(tmp_path, *more):
    return [
        "measure",
        "-o",
        str(tmp_path),
        "--bias",
        f"new={BIAS}",
        "--dark",
        f"new={DARK}",
        "--prefix",
        PREFIX,
        *more,
    ]


def testADryRunPrintsTheCommandsAndRunsNothing(stack, tmp_path, capsys):
    """Half-masters under the prefix are not built again; ``--rebuild`` builds them, a detector at a time."""
    more = ["--detectors", "b1", "r3", "--heldout", *map(str, HELD_OUT), "--dry-run"]
    assert calibMastersCli.main(argv(tmp_path, *more)) == 0
    out = capsys.readouterr().out
    assert "bias b1: half-masters found under u/me/masters, not built again" in out
    assert "bias.yaml" not in out and "dark.yaml" not in out
    assert "reduceExposure.yaml#isr" in out
    assert f"-i {DARK},{BIAS},PFS/defaults -o {PREFIX}/isr.new" in out
    assert f"-i PFS/defaults -o {PREFIX}/isr.inForce" in out
    assert f"butler remove-runs {BUTLER} '{PREFIX}/isr.new/*' --no-confirm --force" in out
    assert "reference: no --reference visits, skipped" in out
    assert not list(tmp_path.iterdir())  # a dry run writes nothing

    assert calibMastersCli.main(argv(tmp_path, *more, "--rebuild", "--stages", "halves")) == 0
    out = capsys.readouterr().out
    assert (
        f"building half-masters for 4 detectors: {2 * N_BIAS + 2 * 2 * N_DARK} frame reductions at -j 12"
        in out
    )
    lines = [line for line in out.splitlines() if line.startswith(("pipetask", "butler"))]
    assert len(lines) == 4 * 7
    # One detector: its frames reduced, its four halves combined, and the reduced frames removed, in that order.
    first = lines[:7]
    assert "bias.yaml#isr" in first[0] and "spectrograph IN (1)" in first[0] and "-j 12" in first[0]
    runs = [line.split(" --output-run ")[1].split()[0] for line in first[1:5]]
    assert [name.rsplit("/", 1)[0] for name in runs] == [
        f"{PREFIX}/bias.new.{half}.b" for half in ("A", "B", "early", "late")
    ]
    assert all(name.endswith(".b1") for name in runs)
    assert first[5].startswith("butler remove-runs") and f"{PREFIX}/tmp.new.b/*" in first[5]
    assert first[6] == f"butler remove-collections {BUTLER} {PREFIX}/tmp.new.b --no-confirm"
    assert "reduceExposure.yaml" not in out


def testAHeldOutFrameMustBeInNoMaster(stack, tmp_path):
    # Said before anything is built, not after the hours a build takes.
    with pytest.raises(SystemExit, match="2003 went into a candidate"):
        more = ["--detectors", "b1", "r3", "--rebuild", "--dry-run"]
        calibMastersCli.main(argv(tmp_path, "--heldout", "2003", "9001", *more))
    with pytest.raises(SystemExit, match="the label inForce names the masters in force"):
        calibMastersCli.candidates(arguments(dark=f"inForce={DARK}"))
    (tmp_path / "run.json").write_text(
        json.dumps({"candidates": {"dark": {"label": "x", "collection": "y"}}})
    )
    with pytest.raises(SystemExit, match="holds the tables of other candidates"):
        calibMastersCli.main(argv(tmp_path, "--detectors", "b1", "--stages", "halves", "--dry-run"))
    (tmp_path / "run.json").unlink()
    with pytest.raises(SystemExit, match="at least two frames"):
        calibMastersCli.main(argv(tmp_path, "--heldout", "9001", "--dry-run"))
    with pytest.raises(SystemExit, match="measure needs --prefix"):
        calibMastersCli.main(["measure", "-o", str(tmp_path), "--dark", f"new={DARK}"])
    with pytest.raises(SystemExit, match="holds no dark for b1"):
        calibMastersCli.main(
            ["measure", "-o", str(tmp_path), "--dark", "new=u/me/empty", "--prefix", PREFIX, "--dry-run"]
        )


class FakeProcess:
    """Stands in for ``subprocess.Popen``: records when each command starts and when it is waited for."""

    events: ClassVar[list] = []
    fails: ClassVar[str] = ""

    def __init__(self, command, **kwargs):
        self.command = command
        FakeProcess.events.append(("start", self.what()))

    def what(self):
        text = " ".join(self.command)
        for name in ("#isr", "Combine", "remove-runs", "remove-collections"):
            if name in text:
                return name
        return text

    def wait(self):
        FakeProcess.events.append(("wait", self.what()))
        return 1 if FakeProcess.fails and FakeProcess.fails in " ".join(self.command) else 0


@pytest.fixture
def processes(monkeypatch):
    FakeProcess.events, FakeProcess.fails = [], ""
    monkeypatch.setattr(calibMastersCli.subprocess, "Popen", FakeProcess)
    return FakeProcess


def testTheFourHalvesOfADetectorAreCombinedAtOnce(world, tmp_path, processes):
    """Each combine is one quantum reading half the frames: one after another they would take four times as long."""
    args = arguments(tmp_path, dry_run=False, rebuild=True, dark=None, detectors=["b1"])
    cands = calibMastersCli.candidates(args)
    _, inputs = calibMastersCli.readCandidates(world, args, cands)
    assert calibMastersCli.buildHalves(world, args, cands, inputs) == 0
    events = processes.events
    assert events[:2] == [("start", "#isr"), ("wait", "#isr")]
    # All four are started before any is waited for, and all are done before the reduced frames go.
    assert events[2:6] == [("start", "Combine")] * 4 and events[6:10] == [("wait", "Combine")] * 4
    assert [what for _, what in events[10:]] == ["remove-runs"] * 2 + ["remove-collections"] * 2
    # Negative control: the frames are reduced before the first combine starts.
    assert events.index(("wait", "#isr")) < events.index(("start", "Combine"))
    assert len(list((tmp_path / "logs").iterdir())) == 7


def testAFailedBuildStopsAndStillRemovesTheReducedFrames(world, tmp_path, processes, capsys):
    """The reduced frames are 205 MB each: they go even when the detector's build failed."""
    processes.fails = "#isr"
    args = arguments(tmp_path, dry_run=False, rebuild=True, dark=None, detectors=["b1", "r3"])
    cands = calibMastersCli.candidates(args)
    _, inputs = calibMastersCli.readCandidates(world, args, cands)
    assert calibMastersCli.buildHalves(world, args, cands, inputs) == 1
    # Nothing is combined, the reduced frames are removed, and no second detector is started.
    started = [what for event, what in processes.events if event == "start"]
    assert started == ["#isr", "remove-runs", "remove-collections"]
    assert "the build failed; stopping before the next detector" in capsys.readouterr().err
    assert len(list((tmp_path / "logs").iterdir())) == 3

    # A combine that fails stops the build as well, after the other halves and the removal.
    processes.events, processes.fails = [], "early"
    assert calibMastersCli.buildHalves(world, args, cands, inputs) == 1
    started = [what for event, what in processes.events if event == "start"]
    assert started == ["#isr", *["Combine"] * 4, "remove-runs", "remove-collections"]


def testTheReducedFramesGoWhenMeasuringThemFails(world, tmp_path, processes, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("a worker died")

    monkeypatch.setattr(calibMastersCli, "_pooled", broken)
    args = arguments(tmp_path, dry_run=False)
    with pytest.raises(RuntimeError, match="a worker died"):
        calibMastersCli.heldOut(world, args, calibMastersCli.candidates(args), tmp_path)
    started = [what for event, what in processes.events if event == "start"]
    assert started == [
        "#isr",
        "#isr",
        "remove-runs",
        "remove-collections",
        "remove-runs",
        "remove-collections",
    ]


def testARunOfSomeDetectorsKeepsTheOthersTables(tmp_path):
    """``--detectors r3`` after a full run replaces r3's rows and leaves b1's."""
    full = pd.DataFrame({"arm": ["b", "r", "m"], "spectrograph": [1, 3, 3], "value": [1.0, 2.0, 3.0]})
    calibMastersCli._store(tmp_path, "table", full, [("b", 1), ("r", 3)])
    again = pd.DataFrame({"arm": ["r"], "spectrograph": [3], "value": [20.0]})
    calibMastersCli._store(tmp_path, "table", again, [("r", 3)])
    stored = pd.read_parquet(tmp_path / "table.parquet")
    # The m arm is read with the r detector: its row goes with r3's.
    assert sorted(zip(stored["arm"], stored["value"], strict=True)) == [("b", 1.0), ("r", 20.0)]
    calibMastersCli._storeMaps(
        tmp_path, {"residual:candidate:b1:1": np.ones(2), "regions:inForce:r3:1:2": np.ones(2)}, []
    )
    calibMastersCli._storeMaps(tmp_path, {"residual:candidate:r3:1": np.zeros(2)}, [("r", 3)])
    with np.load(tmp_path / "maps.npz") as maps:
        assert sorted(maps.files) == ["residual:candidate:b1:1", "residual:candidate:r3:1"]


def testAFigureIsDrawnWithNothingMeasuredOneWay():
    from pfs.drp.qa.plotting.masterNoise import plotShared

    pairs = pd.DataFrame(
        {
            "config": ["candidate", "inForce"],
            "group": ["900 s, 1-2"] * 2,
            "detector": ["b1"] * 2,
            "covariance": [0.2, np.nan],
            "predicted": [0.21, np.nan],
        }
    )
    assert len(plotShared(pairs).axes) == 2


def testAMasterThatIsGoneIsNotRead(world):
    world.byId[uuid.UUID(int=7)] = None
    with pytest.raises(LookupError, match="no longer in the repository"):
        butlerQueries.readMaster(world, str(uuid.UUID(int=7)))


def testTheReportIsWrittenFromTheStoredTables(tables, tmp_path, capsys):
    with pytest.raises(SystemExit, match="measure first"):
        calibMastersCli.main(["report", "-o", str(tmp_path)])
    tables.candidates.to_parquet(tmp_path / "candidates.parquet")
    tables.inForce.to_parquet(tmp_path / "inForce.parquet")
    for name in ("inputs", "halves", "frames", "pairs"):
        getattr(tables, name).to_parquet(tmp_path / f"{name}.parquet")
    reference().to_parquet(tmp_path / "reference.parquet")
    np.savez_compressed(tmp_path / "maps.npz", **tables.maps)
    (tmp_path / "run.json").write_text(json.dumps({"candidates": tables.cands, "exposureTime": 900.0}))
    assert calibMastersCli.main(["report", "-o", str(tmp_path)]) == 0
    report = (tmp_path / "report.md").read_text()
    for name in ("added", "shared", "residual-candidate", "residual-inForce", "regions"):
        assert (tmp_path / f"{name}.png").stat().st_size > 5000
        assert f"]({name}.png)" in report
    assert "## Dark fitted per exposure: r3" in report
    # Another exposure time is quoted on request, from the same tables.
    assert calibMastersCli.main(["report", "-o", str(tmp_path), "--exposure-time", "450"]) == 0
    assert "## Noise added to a 450 s exposure" in (tmp_path / "report.md").read_text()
