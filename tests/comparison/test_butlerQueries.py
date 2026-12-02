"""Tests for `pfs.drp.qa.comparison.butlerQueries`, with a stub Butler."""

from fnmatch import fnmatch
from types import SimpleNamespace

import pytest

from pfs.drp.qa.comparison.butlerQueries import collectionExists


class MissingCollectionError(Exception):
    """Stands in for ``lsst.daf.butler.MissingCollectionError``."""


def _butler(query):
    return SimpleNamespace(collections=SimpleNamespace(query=query))


def _missing(name):
    raise MissingCollectionError(f"No collection with name '{name}' found.")


def testCollectionExists():
    assert collectionExists(_butler(lambda name: [name]), "u/me/comparison/run25/v1")
    assert not collectionExists(_butler(lambda name: []), "u/me/comparison/run25/v1")
    # A missing explicit name raises in daf_butler rather than returning nothing.
    assert not collectionExists(_butler(_missing), "u/me/comparison/run25/v1")


def testOtherErrorsPropagate():
    def broken(name):
        raise RuntimeError("database gone")

    with pytest.raises(RuntimeError, match="database gone"):
        collectionExists(_butler(broken), "u/me/comparison/run25/v1")


def testNoCollectionsFindNothing():
    from pfs.drp.qa.comparison.butlerQueries import datasetDetectors

    def query(*args, **kwargs):
        raise AssertionError("a query with no collections searches the whole repository")

    butler = SimpleNamespace(query_datasets=query)
    assert datasetDetectors(butler, "calexp", [1, 2], []).empty  # --fresh: no reductions to reuse


def testVisitsWithoutPfsConfig():
    from pfs.drp.qa.comparison.butlerQueries import visitsWithoutPfsConfig

    # 1 has both; 2 a raw image and no pfsConfig; 3 neither; 4 a raw image of n4 alone, and no pfsConfig.
    raw = [(1, "b", 1), (2, "b", 1), (2, "r", 2), (4, "n", 4)]
    held = {
        "raw": [{"visit": v, "arm": a, "spectrograph": s} for v, a, s in raw],
        "pfsConfig": [{"visit": 1}],
    }
    asked = []

    def query(datasetType, collections, bind, **kwargs):
        asked.append((datasetType, collections, bind["visits"]))
        return [SimpleNamespace(dataId=d) for d in held[datasetType] if d["visit"] in bind["visits"]]

    butler = SimpleNamespace(query_datasets=query)
    assert visitsWithoutPfsConfig(butler, [4, 3, 2, 1], ["PFS/defaults"]) == [2, 4]
    # Both are searched in the pipeline's inputs, the pfsConfig for the visits with a raw image only.
    assert asked == [("raw", ["PFS/defaults"], [1, 2, 3, 4]), ("pfsConfig", ["PFS/defaults"], [1, 2, 4])]
    # A raw image of a detector that is not reduced does not count.
    assert visitsWithoutPfsConfig(butler, [1, 2, 3, 4], ["PFS/defaults"], detectors=["b1", "r2"]) == [2]
    assert visitsWithoutPfsConfig(butler, [1, 2, 3, 4], ["PFS/defaults"], detectors=["m3"]) == []
    # Negative control: 3 has no pfsConfig either; what keeps it in is that it has no raw image.
    held["raw"].append({"visit": 3, "arm": "b", "spectrograph": 1})
    assert visitsWithoutPfsConfig(butler, [1, 2, 3, 4], ["PFS/defaults"]) == [2, 3, 4]
    held["raw"].pop()
    # Negative control: with its pfsConfig ingested, 2 is no longer left out.
    held["pfsConfig"].append({"visit": 2})
    assert visitsWithoutPfsConfig(butler, [1, 2, 3, 4], ["PFS/defaults"]) == [4]


def testDetectorMapUsedIsWhatTheReductionRead():
    from pfs.drp.qa.comparison.butlerQueries import detectorMapUsed, heldDetectorMaps

    header = {
        "LSST BUTLER INPUT 0 ID": "p0",
        "LSST BUTLER INPUT 0 RUN": "u/me/validate/candidate/1",
        "LSST BUTLER INPUT 0 DATASETTYPE": "postISRCCD",
        "LSST BUTLER INPUT 1 ID": "d1",
        "LSST BUTLER INPUT 1 RUN": "u/me/pick/1",
        "LSST BUTLER INPUT 1 DATASETTYPE": "detectorMap_calib",
    }
    asked = []

    def get(name, **dataId):
        asked.append((name, dataId))
        if dataId["visit"] == 9:
            raise LookupError("no calexp")
        return (
            header
            if dataId["visit"] == 1
            else {key: value for key, value in header.items() if " 1 " not in key}
        )

    butler = SimpleNamespace(get=get)
    assert detectorMapUsed(butler, 1, "b", 1, "u/me/validate/candidate") == ("d1", "u/me/pick/1")
    assert asked == [
        (
            "calexp.metadata",
            {
                "instrument": "PFS",
                "visit": 1,
                "arm": "b",
                "spectrograph": 1,
                "collections": "u/me/validate/candidate",
            },
        )
    ]
    # No calexp there, or one whose provenance names no detectorMap_calib: not known.
    assert detectorMapUsed(butler, 9, "b", 1, "u/me/validate/candidate") is None
    assert detectorMapUsed(butler, 2, "b", 1, "u/me/validate/candidate") is None

    queried = []

    def queryDatasets(datasetType, collections):
        queried.append((datasetType, collections))
        return [SimpleNamespace(id="d1"), SimpleNamespace(id="d2")]

    # A candidate built with pipetask -o is a chain of its own RUNs and its inputs, where every certified
    # map is: only its own RUNs say what it holds. Any other kind of collection is searched as it is.
    kinds = {
        "u/me/pick": "CHAINED",
        "u/me/pick/20260103T000000Z": "RUN",
        "u/me/pick/20260104T000000Z": "RUN",
        "u/me/pickles": "RUN",
        "PFS/calib/pick": "CALIBRATION",
        "u/me/chosen": "CHAINED",
    }

    def queryInfo(expression):
        names = [name for name in kinds if fnmatch(name, expression)]
        return [SimpleNamespace(name=name, type=SimpleNamespace(name=kinds[name])) for name in names]

    world = SimpleNamespace(
        registry=SimpleNamespace(queryDatasets=queryDatasets),
        collections=SimpleNamespace(query_info=queryInfo),
    )
    assert heldDetectorMaps(world, "u/me/pick") == {"d1", "d2"}
    assert heldDetectorMaps(world, "PFS/calib/pick") == {"d1", "d2"}
    assert heldDetectorMaps(world, "u/me/pickles") == {"d1", "d2"}
    assert heldDetectorMaps(world, "u/me/chosen") == {"d1", "d2"}  # a chain with no RUNs of its own
    assert queried == [
        ("detectorMap_calib", ["u/me/pick/20260103T000000Z", "u/me/pick/20260104T000000Z"]),
        ("detectorMap_calib", ["PFS/calib/pick"]),
        ("detectorMap_calib", ["u/me/pickles"]),
        ("detectorMap_calib", ["u/me/chosen"]),
    ]
    # Negative control: the chain itself is not what is searched, or its inputs' maps would count as held.
    assert ["u/me/pick"] not in [collections for _, collections in queried]


def testEarlierReductions():
    from pfs.drp.qa.comparison.butlerQueries import earlierReductions

    names = [
        "u/me/comparison/run30/v1",  # drpActor's reductions
        "u/me/comparison/run30/v1/pfs-w.2026.40",
        "u/me/comparison/run30/v1/pfs-w.2026.40/20261009T120000Z",  # a run inside the chain
        "u/me/comparison/run30/v2/pfs-w.2026.40",  # the current output
        "u/me/comparison/run30/v2/pfs-w.2026.44",  # another pipeline
    ]
    butler = SimpleNamespace(collections=SimpleNamespace(query=lambda pattern: names))
    found = earlierReductions(
        butler,
        "u/me/comparison",
        "run30",
        "pfs-w.2026.40",
        "u/me/comparison/run30/v2/pfs-w.2026.40",
    )
    assert found == ["u/me/comparison/run30/v1/pfs-w.2026.40"]

    # The default mode: earlier versions' collections beside drpActor's, not fresh ones or runs.
    names.append("u/me/comparison/run30/v2")
    found = earlierReductions(butler, "u/me/comparison", "run30", "", "u/me/comparison/run30/v2")
    assert found == ["u/me/comparison/run30/v1"]


def testOwnRuns():
    """Only the RUN collections pipetask wrote directly under the output."""
    from pfs.drp.qa.comparison.butlerQueries import ownRuns

    def info(name, kind):
        return SimpleNamespace(name=name, type=SimpleNamespace(name=kind))

    infos = [
        info("u/me/comparison/run30/v2/20261013T105556Z", "RUN"),
        info("u/me/comparison/run30/v2/20261013T120326Z", "RUN"),
        info("u/me/comparison/run30/v2/pfs-w.2026.40", "CHAINED"),  # a --fresh variant
        info("u/me/comparison/run30/v2/pfs-w.2026.40/20261014T000000Z", "RUN"),  # its run
        info("u/me/comparison/run30/v20/20261013T000000Z", "RUN"),  # another version
    ]
    butler = SimpleNamespace(
        collections=SimpleNamespace(query_info=lambda pattern: [i for i in infos if fnmatch(i.name, pattern)])
    )
    assert ownRuns(butler, "u/me/comparison/run30/v2") == [
        "u/me/comparison/run30/v2/20261013T120326Z",
        "u/me/comparison/run30/v2/20261013T105556Z",
    ]
    assert ownRuns(butler, "u/me/comparison/run30/v3") == []


def testFreshPipelines():
    """The pipeline labels of a period's fresh collections: chains two levels under the period."""
    from pfs.drp.qa.comparison.butlerQueries import freshPipelines

    def info(name, kind):
        return SimpleNamespace(name=name, type=SimpleNamespace(name=kind))

    infos = [
        info("u/me/comparison/run25/v1/pfs-w.2026.39", "CHAINED"),
        info("u/me/comparison/run25/v1/pfs-w.2026.39/20261017T000000Z", "RUN"),
        info("u/me/comparison/run25/v1/datamodel-w.2026.40+drp_stella-w.2026.41", "CHAINED"),
        info("u/me/comparison/run25/v2/datamodel-w.2026.40+drp_stella-w.2026.41", "CHAINED"),
        info("u/me/comparison/run25/v1", "CHAINED"),  # default mode: one level
        info("u/me/comparison/run25/v1/20261013T000000Z", "RUN"),  # its run, not a label
        info("u/me/comparison/run26/v1/pfs-w.2026.39", "CHAINED"),  # another period
    ]
    butler = SimpleNamespace(
        collections=SimpleNamespace(query_info=lambda pattern: [i for i in infos if fnmatch(i.name, pattern)])
    )
    assert freshPipelines(butler, "u/me/comparison", "run25") == {
        "datamodel-w.2026.40+drp_stella-w.2026.41": [
            "u/me/comparison/run25/v2/datamodel-w.2026.40+drp_stella-w.2026.41",
            "u/me/comparison/run25/v1/datamodel-w.2026.40+drp_stella-w.2026.41",
        ],
        "pfs-w.2026.39": ["u/me/comparison/run25/v1/pfs-w.2026.39"],
    }
    assert freshPipelines(butler, "u/me/comparison", "run27") == {}


def testEarlierRunsAreTheChainsOwnRuns():
    """A new comparison takes the earlier chains' own runs, never a chain, and never its own runs back."""
    from pfs.drp.qa.comparison.butlerQueries import earlierRuns

    def info(name, kind):
        return SimpleNamespace(name=name, type=SimpleNamespace(name=kind))

    infos = [
        info("u/me/comparison/run31/v259", "CHAINED"),
        info("u/me/comparison/run31/v259/20261031T200143Z", "RUN"),
        info("u/me/comparison/run31/v271", "CHAINED"),  # the newer version chained v259's runs as inputs
        info("u/me/comparison/run31/v271/20261102T175232Z", "RUN"),
        info("u/me/comparison/run31/v271/20261102T182929Z", "RUN"),
    ]
    butler = SimpleNamespace(
        collections=SimpleNamespace(
            query=lambda pattern: [i.name for i in infos if fnmatch(i.name, pattern)],
            query_info=lambda pattern: [i for i in infos if fnmatch(i.name, pattern)],
        )
    )
    # Writing to v259 again: v271's own runs are the inputs, not the v271 chain (which holds v259's runs).
    assert earlierRuns(butler, "u/me/comparison", "run31", "", "u/me/comparison/run31/v259") == [
        "u/me/comparison/run31/v271/20261102T182929Z",
        "u/me/comparison/run31/v271/20261102T175232Z",
    ]
    # Negative control: the chain itself is never among the inputs.
    assert "u/me/comparison/run31/v271" not in earlierRuns(
        butler, "u/me/comparison", "run31", "", "u/me/comparison/run31/v259"
    )
    assert earlierRuns(butler, "u/me/comparison", "run31", "", "u/me/comparison/run31/v271") == [
        "u/me/comparison/run31/v259/20261031T200143Z"
    ]


def testRebaseOutputChain():
    """The chain becomes its own runs, then the inputs flattened, without repeating its own runs."""
    from pfs.drp.qa.comparison.butlerQueries import rebaseOutputChain

    def info(name, kind):
        return SimpleNamespace(name=name, type=SimpleNamespace(name=kind))

    infos = [
        info("u/me/comparison/run31/v1/20261031T200143Z", "RUN"),
        info("u/me/comparison/run31/v1/20261031T224529Z", "RUN"),
    ]
    flat = {
        "drpActor/reductions": [
            "drpActor/reductions/20261104T000000Z",
            "drpActor/reductions/20261030T000000Z",
        ],
        "PFS/defaults": ["PFS/raw/sps", "PFS/calib/x"],
        "u/me/comparison/run31/v1/20261031T200143Z": ["u/me/comparison/run31/v1/20261031T200143Z"],
    }
    redefined = {}
    butler = SimpleNamespace(
        collections=SimpleNamespace(
            query_info=lambda pattern: [i for i in infos if fnmatch(i.name, pattern)],
            query=lambda names, flatten_chains=False: [c for n in names for c in flat[n]],
            redefine_chain=lambda parent, children: redefined.setdefault(parent, list(children)),
        )
    )
    children = rebaseOutputChain(
        butler,
        "u/me/comparison/run31/v1",
        ["u/me/comparison/run31/v1/20261031T200143Z", "drpActor/reductions", "PFS/defaults"],
    )
    assert children == [
        "u/me/comparison/run31/v1/20261031T224529Z",
        "u/me/comparison/run31/v1/20261031T200143Z",
        "drpActor/reductions/20261104T000000Z",
        "drpActor/reductions/20261030T000000Z",
        "PFS/raw/sps",
        "PFS/calib/x",
    ]
    assert redefined == {"u/me/comparison/run31/v1": children}
    # Negative control: a chain among the inputs is never a child itself.
    assert "drpActor/reductions" not in children and "PFS/defaults" not in children


def testSlitOffsetsOfTheCalibrationInForce(monkeypatch):
    """A reduction's inputs hold every run's detectorMap_calib: a visit says which one is meant."""
    from pfs.drp.qa.comparison import butlerQueries

    def detectorMap(spatial):
        return SimpleNamespace(
            fiberId=[1, 2],
            getSpatialOffsets=lambda: [spatial, spatial],
            getSpectralOffsets=lambda: [0.0, 0.0],
        )

    def ref(run, arm, spectrograph, spatial):
        dataId = {"arm": arm, "spectrograph": spectrograph}
        return SimpleNamespace(run=run, dataId=dataId, detectorMap=detectorMap(spatial))

    # Two runs' calibrations of b1 and r1 in one CALIBRATION collection, the older first.
    old = [ref("calib/run18", arm, 1, 0.1) for arm in "br"]
    new = [ref("calib/run30", arm, 1, 0.3) for arm in "br"]
    asked = []

    def find_dataset(name, dataId, collections=None, timespan=None, **kwargs):
        assert name == "detectorMap_calib" and "visit" not in dataId
        asked.append((dataId["arm"], dataId["spectrograph"], tuple(collections), timespan))
        if timespan != ("when", 148769):
            return None
        return next((r for r in new if r.dataId == {k: dataId[k] for k in ("arm", "spectrograph")}), None)

    butler = SimpleNamespace(
        registry=SimpleNamespace(queryDatasets=lambda name, collections: [*old, *new]),
        query_dimension_records=lambda element, where, bind, explain=True: (
            [] if bind["visitId"] == 99999 else [SimpleNamespace(timespan=("when", bind["visitId"]))]
        ),
        find_dataset=find_dataset,
        get=lambda found: found.detectorMap,
    )
    monkeypatch.setattr(butlerQueries, "_mtpGroups", lambda fiberId: ["A"] * len(fiberId))

    inForce = butlerQueries.readSlitOffsets(butler, "u/me/redo/run30/v1", visit=148769)
    assert set(inForce["collection"]) == {"calib/run30"} and set(inForce["spatial"]) == {0.3}
    assert sorted(set(zip(inForce["arm"], inForce["spectrograph"], strict=True))) == [("b", 1), ("r", 1)]
    # Every camera is asked for, in the collection given, at the visit's time.
    assert len(asked) == 16 and {a[2:] for a in asked} == {(("u/me/redo/run30/v1",), ("when", 148769))}
    # Negative control: without a visit the first found is read, here another run's.
    first = butlerQueries.readSlitOffsets(butler, "u/me/redo/run30/v1")
    assert set(first["collection"]) == {"calib/run18"} and set(first["spatial"]) == {0.1}
    # A visit the Butler does not know finds no calibration.
    assert butlerQueries.readSlitOffsets(butler, "u/me/redo/run30/v1", visit=99999).empty
