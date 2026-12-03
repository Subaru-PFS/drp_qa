"""Tests for `pfs.drp.qa.comparison.plan`."""

import pandas as pd
import pytest

from pfs.drp.qa.comparison.classify import classifyVisits
from pfs.drp.qa.comparison.plan import (
    STATUS_ORDER,
    Pass,
    coverage,
    drpActorConfig,
    expectedDetectors,
    failedQuanta,
    measureBiasesDarks,
    outputCollection,
    passes,
    pipetaskCommand,
    selectCadences,
    summarize,
    visitExpression,
)


@pytest.mark.parametrize(
    "sequenceType, adjust, quickCds, normalize",
    [
        ("scienceObject", True, False, True),
        ("scienceObject_windowed", False, True, True),
        ("scienceArc", False, True, True),
        ("scienceTrace", False, True, True),
        ("masterDarks", False, False, True),
        ("darks", False, True, False),
    ],
)
def testDrpActorConfig(sequenceType, adjust, quickCds, normalize):
    assert drpActorConfig(sequenceType) == {
        "reduceExposure:requireAdjustDetectorMap": adjust,
        "isr:h4.quickCDS": quickCds,
        "cosmicray:doNormalizeChiRms": normalize,
    }


def testVisitExpressionCollapsesRuns():
    assert visitExpression([5, 1, 2, 3, 3, 9, 10]) == "visit IN (1..3, 5, 9..10)"
    # Negative control: a gap of one visit is not bridged.
    assert visitExpression([1, 3]) == "visit IN (1, 3)"
    assert visitExpression([1, 3]) != "visit IN (1..3)"


def testVisitExpressionCoversTheVisits():
    """Every visit, and only those: expand the ranges back and compare."""
    visits = [133025, 133026, 133027, 133055, 149217, 149218, 121949]
    terms = visitExpression(visits).removeprefix("visit IN (").removesuffix(")").split(", ")
    expanded = set()
    for term in terms:
        first, _, last = term.partition("..")
        expanded.update(range(int(first), int(last or first) + 1))
    assert expanded == set(visits)
    # Negative control: ".." includes both ends, as the Butler's range does; a half-open reading loses visits.
    halfOpen = set()
    for term in terms:
        first, _, last = term.partition("..")
        halfOpen.update(range(int(first), int(last or int(first) + 1)))
    assert halfOpen != set(visits)


def testVisitExpressionWithoutVisitsRaises():
    with pytest.raises(ValueError, match="No visits"):
        visitExpression([])


def testExpectedDetectors():
    visits = pd.DataFrame({"pfs_visit_id": [1, 2], "cameras": ["b1,n1,r1", "m3,bogus"]})
    assert expectedDetectors(visits).values.tolist() == [[1, "b", 1], [1, "n", 1], [1, "r", 1], [2, "m", 3]]


@pytest.fixture
def classified(periods, visit, listing):
    """Classify an arc sequence of two visits, a trace, a sky frame and a dark."""
    return classifyVisits(
        listing(
            visit(1, "2026-01-03 18:00", "scienceArc", sequence=50, cameras="b1,r1"),
            visit(2, "2026-01-03 18:01", "scienceArc", sequence=50, cameras="b1,r1"),
            visit(3, "2026-01-03 18:05", "scienceTrace", sequence=51, cameras="b1,r1"),
            visit(4, "2026-01-03 20:00", "scienceObject", sequence=52, cameras="b1,r1"),
            visit(5, "2026-01-04 15:00", "darks", sequence=53, cameras="b1,r1"),
        ),
        periods.values(),
    )


def _holdings(rows):
    return pd.DataFrame(rows, columns=["visit", "arm", "spectrograph", "raw", "reduced", "judged"])


def testCoverage(classified):
    holdings = _holdings(
        [
            (1, "b", 1, True, True, True),  # judged
            (1, "r", 1, True, True, False),  # reduced by drpActor, not judged yet
            (2, "b", 1, True, False, False),  # raw only
            # 2 r1: listed by opdb, no raw
            (3, "b", 1, True, True, True),
            (3, "r", 1, True, True, True),
            (3, "b", 2, True, False, False),  # raw that opdb didn't list
            (4, "b", 1, True, False, False),
            (4, "r", 1, True, False, False),
            (5, "b", 1, True, False, False),  # a dark: not judged, so not covered
        ]
    )
    detectors = coverage(classified, holdings).set_index(["visit", "arm", "spectrograph"])
    assert detectors["status"].to_dict() == {
        (1, "b", 1): "judged",
        (1, "r", 1): "to judge",
        (2, "b", 1): "to reduce",
        (2, "r", 1): "no raw",
        (3, "b", 1): "judged",
        (3, "b", 2): "raw not in opdb",
        (3, "r", 1): "judged",
        (4, "b", 1): "to reduce",
        (4, "r", 1): "to reduce",
    }
    assert detectors.loc[(4, "b", 1), "sequence_type"] == "scienceObject"

    summary = summarize(classified, detectors.reset_index()).set_index("sequence_type")
    arcs = summary.loc["scienceArc"]
    assert (arcs["visits"], arcs["judged"], arcs["to judge"], arcs["to reduce"], arcs["no raw"]) == (
        2,
        1,
        1,
        1,
        1,
    )
    assert summary.loc["darks", "reason"] == "no method for darks"
    assert summary.loc["darks", "to reduce"] == 0  # not expanded into detectors


def testCoverageAndSummarizeSplitShaka(periods, visit, listing):
    visits = classifyVisits(
        listing(
            visit(1, "2026-01-03 18:00", "scienceArc", sequence=50, cameras="b1", design=20),  # shaka g2
            visit(2, "2026-01-03 18:05", "scienceArc", sequence=51, cameras="b1", design=30),  # fully lit
        ),
        periods.values(),
        designNames=pd.Series({20: "cobraHome-MOD4_group2"}, name="design_name"),
    )
    holdings = _holdings([(1, "b", 1, True, True, True), (2, "b", 1, True, True, True)])
    detectors = coverage(visits, holdings).set_index("visit")
    assert detectors.loc[1, "shaka"] == "shaka MOD4 group2"
    assert detectors.loc[2, "shaka"] == ""  # negative control: the fully lit arc carries no shaka label

    # The shaka arc and the fully lit arc of the same type are separate rows, each one visit.
    summary = summarize(visits, coverage(visits, holdings)).set_index("shaka")
    assert summary.loc["shaka MOD4 group2", "visits"] == 1
    assert summary.loc["", "visits"] == 1


def testSummarizeCountsImagesPerReason(periods, visit, listing):
    """A gated arc and an engineering one, of the same type and cadence, each count their own images."""
    visits = classifyVisits(
        listing(
            visit(1, "2026-01-03 18:00", "scienceArc", sequence=50, cameras="b1,r1"),
            visit(2, "2026-01-03 18:10", "scienceArc", sequence=51, name="LineCheck Ne", cameras="b1"),
        ),
        periods.values(),
    )
    holdings = _holdings([(1, "b", 1, True, False, False), (1, "r", 1, True, False, False)])
    holdings = pd.concat([holdings, _holdings([(2, "b", 1, True, True, False)])], ignore_index=True)
    summary = summarize(visits, coverage(visits, holdings)).set_index("reason")
    assert summary.loc["gated", ["visits", "to reduce", "to judge"]].tolist() == [1, 2, 0]
    assert summary.loc["unvalidated", ["visits", "to reduce", "to judge"]].tolist() == [1, 0, 1]
    # Negative control: neither row holds the three images of both.
    assert summary[list(STATUS_ORDER)].sum(axis=1).tolist() != [3, 3]
    assert int(summary[list(STATUS_ORDER)].to_numpy().sum()) == 3


def testPassesGroupByConfigAndSequence(classified):
    holdings = _holdings([(visit, arm, 1, True, False, False) for visit in (1, 2, 3, 4) for arm in "br"])
    detectors = coverage(classified, holdings)
    result = passes(classified, detectors)

    assert [item.name for item in result] == ["calibration", "unvalidated-sky"]
    assert result[0].types == ("scienceArc", "scienceTrace")
    arcsAndTraces, sky = result
    assert arcsAndTraces.visits == (1, 2, 3)
    assert arcsAndTraces.groups == {1: 1, 2: 1, 3: 3}  # cosmicray combines a sequence, never two
    assert arcsAndTraces.config == drpActorConfig("scienceArc")
    assert sky.config["reduceExposure:requireAdjustDetectorMap"] is True
    assert "config.groups = {1: 1, 2: 1, 3: 3}" in arcsAndTraces.cosmicrayConfig()


def testReducedSequencesAreOnlyJudged(classified):
    holdings = _holdings(
        [
            (1, "b", 1, True, True, False),
            (1, "r", 1, True, True, False),
            (2, "b", 1, True, False, False),  # one image to reduce: its whole sequence is reduced
            (2, "r", 1, True, True, False),
            (3, "b", 1, True, True, False),
            (3, "r", 1, True, True, False),
            (4, "b", 1, True, True, False),
            (4, "r", 1, True, True, True),
        ]
    )
    result = passes(classified, coverage(classified, holdings))
    assert [(item.name, item.visits, item.judgeOnly) for item in result] == [
        ("calibration-judge", (3,), True),
        ("calibration", (1, 2), False),
        ("unvalidated-sky-judge", (4,), True),
    ]
    common = {
        "butler": "/work/datastore",
        "inputs": ["drpActor/reductions", "PFS/defaults"],
        "output": "u/me/comparison/run1/w.2026.41",
        "skipExistingIn": ["drpActor/reductions"],
    }
    from pathlib import Path

    import yaml

    from pfs.drp.qa.comparison.plan import (
        MEASURE_LABELS,
        MEASURE_PIPELINE,
        REDUCE_LABELS,
        REDUCE_PIPELINE,
    )

    judge = pipetaskCommand(result[0], phase="measure", **common)
    assert judge[judge.index("-p") + 1] == f"{MEASURE_PIPELINE}#" + ",".join(MEASURE_LABELS)
    # The measure phase runs exactly the QA tasks the drpQA pipeline registers.
    drpQA = yaml.safe_load((Path(__file__).parents[2] / "pipelines" / "drpQA.yaml").read_text())
    assert set(MEASURE_LABELS) <= set(drpQA["tasks"])
    assert "-c" not in judge and "-C" not in judge  # a measure pass configures no reduction
    reduce = pipetaskCommand(result[1], phase="reduce", cosmicrayConfigFile="/tmp/cr.py", **common)
    assert reduce[reduce.index("-p") + 1] == f"{REDUCE_PIPELINE}#" + ",".join(REDUCE_LABELS)
    assert "-C" in reduce
    with pytest.raises(ValueError, match="cosmicrayConfigFile"):
        pipetaskCommand(result[1], phase="reduce", **common)


def testNothingPendingNoPasses(classified):
    holdings = _holdings([(visit, arm, 1, True, True, True) for visit in (1, 2, 3, 4) for arm in "br"])
    assert passes(classified, coverage(classified, holdings)) == []


def testPipetaskCommand():
    from pfs.drp.qa.comparison.plan import (
        MEASURE_LABELS,
        MEASURE_PIPELINE,
        REDUCE_LABELS,
        REDUCE_PIPELINE,
    )

    item = Pass(
        name="calibration",
        types=("scienceArc",),
        visits=(10, 11, 12, 20),
        config=drpActorConfig("scienceArc"),
        groups={},
    )
    reduce = pipetaskCommand(
        item,
        phase="reduce",
        butler="/work/datastore",
        inputs=["drpActor/reductions", "PFS/defaults"],
        output="u/me/comparison/run30/w.2026.41",
        skipExistingIn=["drpActor/reductions"],
        cosmicrayConfigFile="/tmp/cr.py",
        jobs=4,
    )
    assert reduce[:7] == ["pipetask", "--long-log", "--log-level", "pfs=INFO", "run", "-j", "4"]
    # A QA task new to the Butler (reductionStats) needs its output types registered.
    assert "--register-dataset-types" in reduce
    # Negative control: the tasks' loggers are lowercase pfs.<task>, which PFS=INFO and INFO miss.
    assert "PFS=INFO" not in reduce and "INFO" not in reduce
    assert reduce[reduce.index("-p") + 1] == f"{REDUCE_PIPELINE}#" + ",".join(REDUCE_LABELS)
    joined = " ".join(reduce)
    assert "-i drpActor/reductions,PFS/defaults" in joined
    assert "--skip-existing-in drpActor/reductions" in joined
    assert "-c isr:h4.quickCDS=True" in joined
    assert "-C cosmicray:/tmp/cr.py" in joined
    assert reduce[-2:] == ["-d", "instrument = 'PFS' AND visit IN (10..12, 20)"]
    assert "--rebase" not in reduce
    # The measure phase: the QA tasks, no reduction configuration, and --rebase onto an existing chain.
    measure = pipetaskCommand(
        item,
        phase="measure",
        butler="/work/datastore",
        inputs=["drpActor/reductions", "PFS/defaults"],
        output="u/me/comparison/run30/w.2026.41",
        skipExistingIn=["drpActor/reductions"],
        rebase=True,
    )
    assert measure[measure.index("-p") + 1] == f"{MEASURE_PIPELINE}#" + ",".join(MEASURE_LABELS)
    assert "-c" not in measure and "-C" not in measure
    assert measure[measure.index("-o") + 2] == "--rebase"
    with pytest.raises(ValueError, match="phase"):
        pipetaskCommand(item, phase="judge", butler="b", inputs=[], output="o", skipExistingIn=[])


def testPipetaskCommandDetectorSubset():
    """``--arms`` and ``--spectrographs`` restrict the data query to a subset of the detectors, e.g. to skip n."""
    item = Pass(name="calibration", types=("scienceArc",), visits=(10, 11), config={}, groups={})
    common = {"butler": "/b", "inputs": ["c"], "output": "o", "skipExistingIn": []}
    data = pipetaskCommand(item, phase="measure", arms=["b", "r", "m"], spectrographs=[1, 2], **common)[-1]
    assert data.startswith("instrument = 'PFS' AND visit IN (10..11)")
    assert "AND arm IN ('b', 'r', 'm')" in data
    assert "AND spectrograph IN (1, 2)" in data
    # Negative control: no restriction by default.
    plain = pipetaskCommand(item, phase="measure", **common)[-1]
    assert "arm IN" not in plain and "spectrograph IN" not in plain


def testOutputCollection():
    assert (
        outputCollection("u/me/comparison/", "run30-pre", "w.2026.41")
        == "u/me/comparison/run30-pre/w.2026.41"
    )
    with pytest.raises(ValueError, match="uncommitted"):
        outputCollection("u/me/comparison", "run30", "w.2026.41-2-gabc1234-dirty")
    assert (
        outputCollection("u/me/comparison", "run30", "w.2026.41", "pfs-w.2026.40")
        == "u/me/comparison/run30/w.2026.41/pfs-w.2026.40"
    )
    with pytest.raises(ValueError, match="uncommitted"):
        outputCollection("u/me/comparison", "run30", "w.2026.41", "pfs-w.2026.40-dirty")


def testMediumResolutionIsTheRedCamera(periods, visit, listing):
    visits = classifyVisits(
        listing(
            visit(1, "2026-01-03 20:00", "scienceObject", cameras="b1,r1"),  # opdb says r1...
            visit(2, "2026-01-03 20:10", "scienceObject", cameras="b1,m1"),  # ...or m1
        ),
        periods.values(),
    )
    holdings = _holdings(
        [
            (1, "b", 1, True, False, False),
            (1, "m", 1, True, False, False),  # ...where the Butler has m1
            (2, "b", 1, True, False, False),
            (2, "r", 1, True, False, False),  # ...or r1
        ]
    )
    detectors = coverage(visits, holdings).set_index(["visit", "arm", "spectrograph"])["status"]
    assert detectors.to_dict() == {
        (1, "b", 1): "to reduce",
        (1, "m", 1): "to reduce",
        (2, "b", 1): "to reduce",
        (2, "r", 1): "to reduce",
    }
    # Negative control: a different spectrograph is still a mismatch.
    holdings.loc[holdings["arm"] == "m", "spectrograph"] = 2
    statuses = set(coverage(visits, holdings)["status"])
    assert {"no raw", "raw not in opdb"} <= statuses


def testNoPfsConfigIsNotScheduled(classified):
    holdings = _holdings([(visit, arm, 1, True, visit == 3, False) for visit in (1, 2, 3, 4) for arm in "br"])
    holdings["pfsConfig"] = holdings["visit"] != 3  # the trace has none
    detectors = coverage(classified, holdings)
    assert set(detectors.loc[detectors["visit"] == 3, "status"]) == {"no pfsConfig"}
    assert set(detectors.loc[detectors["visit"] != 3, "status"]) == {"to reduce"}
    assert [item.visits for item in passes(classified, detectors)] == [(1, 2), (4,)]


def testUnvalidatedPassComesLast(periods, visit, listing):
    visits = classifyVisits(
        listing(
            visit(1, "2026-01-03 18:00", "scienceArc", sequence=50, cameras="b1"),
            visit(2, "2026-01-03 18:10", "slitThroughFocus", sequence=51, cameras="b1", expType="arc"),
            visit(3, "2026-01-03 18:20", "dotRoach", sequence=52, cameras="b1", expType="flat"),
            visit(4, "2026-01-03 18:30", "darks", sequence=53, cameras="b1"),
        ),
        periods.values(),
    )
    holdings = _holdings([(v, "b", 1, True, False, False) for v in (1, 2, 3, 4)])
    result = passes(visits, coverage(visits, holdings))
    assert [(item.name, item.types, item.visits) for item in result] == [
        ("calibration", ("scienceArc",), (1,)),
        ("unvalidated-calibration", ("dotRoach", "slitThroughFocus"), (2, 3)),
    ]  # the darks aren't measured


def testBiasesAndDarksAreMeasuredWhenAsked(periods, visit, listing):
    visits = classifyVisits(
        listing(
            visit(1, "2026-01-03 18:00", "scienceArc", sequence=50, cameras="b1"),
            visit(2, "2026-01-03 19:00", "darks", sequence=51, cameras="b1,n1"),
            visit(3, "2026-01-03 19:10", "darks", sequence=51, cameras="b1,n1"),
            visit(4, "2026-01-03 20:00", "masterDarks", sequence=52, cameras="n1", expType="dark"),
            visit(5, "2026-01-03 21:00", "biases", sequence=53, cameras="b1", expType="bias"),
            visit(6, "2026-01-03 21:10", "darks", sequence=54, cameras="b1", expType="test"),
        ),
        periods.values(),
    )
    asked = measureBiasesDarks(visits)
    byVisit = asked.set_index("pfs_visit_id")
    assert byVisit.loc[[2, 3, 4, 5], "judged"].all() and not byVisit.loc[[2, 3, 4, 5], "validated"].any()
    assert set(byVisit.loc[[2, 3, 4, 5], "reason"]) == {"unvalidated"}
    # A test exposure stays unmeasured, whatever its sequence type.
    assert byVisit.loc[6, "reason"] == "test exposure" and not byVisit.loc[6, "judged"]

    rows = [(1, "b", 1), (2, "b", 1), (2, "n", 1), (3, "b", 1), (3, "n", 1), (4, "n", 1), (5, "b", 1)]
    holdings = _holdings([(*row, True, False, False) for row in rows])
    result = {item.name: item for item in passes(asked, coverage(asked, holdings))}
    # drpActor reduces darks and master darks with settings of their own, so each has its own pass: its
    # name is in the cosmic-ray config file's, which two passes must not share. Biases go with the
    # other calibrations.
    assert list(result) == [
        "calibration",
        "unvalidated-calibration",
        "unvalidated-darks",
        "unvalidated-masterDarks",
    ]
    assert result["unvalidated-calibration"].visits == (5,)
    assert result["unvalidated-darks"].visits == (2, 3)
    assert result["unvalidated-darks"].groups == {2: 2, 3: 2}  # one sequence, combined by cosmicray
    assert result["unvalidated-darks"].config == drpActorConfig("darks")
    assert result["unvalidated-masterDarks"].config == drpActorConfig("masterDarks")
    assert result["unvalidated-darks"].config != result["unvalidated-calibration"].config
    # Negative control: unasked, they are listed and not measured.
    assert not visits.set_index("pfs_visit_id").loc[[2, 3, 4, 5], "judged"].any()
    assert [item.name for item in passes(visits, coverage(visits, holdings))] == ["calibration"]


_LOG = "\n".join(
    [
        "INFO 2026-10-07T18:06:00 lsst.ctrl.mpexec ... Executing 40 quanta",
        "ERROR 2026-10-07T18:06:08 lsst.pipe.base.single_quantum_executor (reduceExposure:{instrument: 'PFS',"
        " arm: 'r', spectrograph: 1, visit: 1, dither: 42})(single_quantum_executor.py:286) - Execution of task"
        " 'reduceExposure' on quantum {instrument: 'PFS', arm: 'r', spectrograph: 1, visit: 1, dither: 42,"
        " pfs_design_id: 2834093894857062924} failed. Exception ValueError: No objects to concatenate",
        "ERROR 2026-10-07T18:06:09 ... Execution of task 'isr' on quantum {instrument: 'PFS', visit: 9} failed."
        " Exception ValueError: not a detector",
    ]
)


def testFailedQuanta():
    failed = failedQuanta(_LOG)
    assert failed.to_dict("records") == [
        {
            "visit": 1,
            "arm": "r",
            "spectrograph": 1,
            "task": "reduceExposure",
            "error": "ValueError: No objects to concatenate",
        }
    ]  # the per-visit quantum has no detector, so it's left out
    assert failedQuanta("").empty


def testFailedImagesAreNotRescheduled(classified):
    holdings = _holdings([(visit, arm, 1, True, False, visit == 3) for visit in (1, 2, 3, 4) for arm in "br"])
    failed = failedQuanta(_LOG)
    detectors = coverage(classified, holdings, failed)
    status = detectors.set_index(["visit", "arm", "spectrograph"])["status"]
    assert status[(1, "r", 1)] == "failed"
    assert status[(1, "b", 1)] == "to reduce"  # same visit, other camera
    assert [item.visits for item in passes(classified, detectors)] == [(1, 2), (4,)]  # 1 b1 is still to do

    # An image judged since it failed is judged; without the failures, everything is rescheduled.
    holdings.loc[(holdings["visit"] == 1) & (holdings["arm"] == "r"), "judged"] = True
    assert coverage(classified, holdings, failed).set_index(["visit", "arm"])["status"][(1, "r")] == "judged"
    assert "failed" not in set(coverage(classified, holdings)["status"])


def testReducePassTakesTheWholeSequence(classified):
    # Arc sequence 50 is visits 1 and 2: 1 is judged, 2 still has an image to reduce.
    holdings = _holdings(
        [
            (1, "b", 1, True, True, True),
            (1, "r", 1, True, True, True),
            (2, "b", 1, True, False, False),
            (2, "r", 1, True, True, False),
        ]
    )
    result = passes(classified, coverage(classified, holdings))
    calibration = next(item for item in result if item.name == "calibration")
    assert calibration.visits == (1, 2)  # visit 1 too, so cosmicray combines the sequence
    assert calibration.groups == {1: 1, 2: 1}


def testWholeSequenceLeavesOutVisitsWithoutPfsConfig(classified):
    # Arc sequence 50 is visits 1 and 2: 2 has an image to reduce, 1 has raw but no pfsConfig.
    holdings = _holdings(
        [
            (1, "b", 1, True, False, False),
            (1, "r", 1, True, False, False),
            (2, "b", 1, True, False, False),
            (2, "r", 1, True, False, False),
        ]
    )
    holdings["pfsConfig"] = holdings["visit"] != 1
    detectors = coverage(classified, holdings)
    assert set(detectors.loc[detectors["visit"] == 1, "status"]) == {"no pfsConfig"}
    calibration = next(item for item in passes(classified, detectors) if item.name == "calibration")
    assert calibration.visits == (2,)  # not the whole sequence: pipetask would refuse the pass over visit 1
    assert 1 not in calibration.groups


def testSelectCadences(periods, visit, listing):
    visits = classifyVisits(
        listing(
            *(
                visit(10 + i, f"2026-01-03 18:0{i}", "scienceArc", sequence=52, cameras="b1")
                for i in range(3)
            ),  # set
            visit(
                20, "2026-01-03 17:00", "scienceArc", sequence=60, name="Arc: Neon", cameras="b1"
            ),  # single
            visit(30, "2026-01-03 20:00", "scienceObject", sequence=70, cameras="b1"),  # sky
            visit(40, "2026-01-04 15:00", "darks", sequence=80, cameras="b1"),
        ),
        periods.values(),
    )
    selected = selectCadences(visits, ["set"]).set_index("pfs_visit_id")
    assert selected.loc[[10, 11, 12], "judged"].all()
    assert not selected.loc[[20, 30], "judged"].any()  # the single and the sky frame aren't sets
    assert selected.loc[20, "reason"] == "cadence not selected"
    assert selected.loc[40, "reason"] == "no method for darks"  # untouched, so the darks timeline keeps it
    assert selectCadences(visits, []).equals(visits)
    holdings = _holdings([(v, "b", 1, True, False, False) for v in (10, 11, 12, 20, 30)])
    result = passes(selected.reset_index(), coverage(selected.reset_index(), holdings))
    assert [item.visits for item in result] == [(10, 11, 12)]
