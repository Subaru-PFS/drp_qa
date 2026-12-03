"""The report on candidate ``fiberProfiles`` calibrations, and the command that measures them."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pfs.drp.qa.comparison import calibProfilesCli
from pfs.drp.qa.comparison.butlerQueries import findFiberProfiles, readProfileQa
from pfs.drp.qa.comparison.calibProfiles import (
    DETECTOR_COLUMNS,
    buildProfileReport,
    calibrationSources,
    detectorTable,
    fibersOverLimit,
    negativeProfiles,
    overLimit,
    sampleFibers,
    whatToDo,
)
from pfs.drp.qa.metrics.fiberProfiles import METRICS, PROFILE_MINIMUM_LIMIT, WING_EXCESS_LIMIT
from pfs.drp.qa.metrics.registry import PROFILE_LIMITS


def calibration(
    arm, spectrograph, excess=None, replaced=None, visit0=153013, count=20, first=1, run="u/me/profilesGen/1"
):
    """Return the two tables ``fiberProfilesQa`` stores for one detector.

    ``excess`` gives the wing excess of chosen fibers; ``replaced`` names the copies and their donors.
    """
    excess, replaced = excess or {}, replaced or {}
    fiberId = np.arange(first, first + count)
    wingExcess = np.array([excess.get(int(ff), 0.0005) for ff in fiberId])
    fibers = pd.DataFrame(
        {
            "visit": 156021,
            "arm": arm,
            "spectrograph": spectrograph,
            "calibVisit0": visit0,
            "calibObsDate": "2026-11-02",
            "calibRun": run,
            "fiberId": fiberId,
            "fwhm": 3.04,
            "wingFrac": 0.012 + wingExcess,
            "wingExcess": wingExcess,
            "replaced": [int(ff) in replaced for ff in fiberId],
            "donors": [replaced.get(int(ff), "") for ff in fiberId],
        }
    )
    measured = fibers[~fibers["replaced"]]
    values = dict.fromkeys(METRICS, 0.0) | {
        "nProfiles": count,
        "nReplaced": len(replaced),
        "medProfileFwhm": 3.04,
        "medWingFrac": float(measured["wingFrac"].median()),
        "maxWingExcess": float(measured["wingExcess"].max()),
    }
    metrics = pd.DataFrame(
        {
            "visit": 156021,
            "arm": arm,
            "spectrograph": spectrograph,
            "calibVisit0": visit0,
            "calibRun": run,
            "metric": list(values),
            "value": list(values.values()),
        }
    )
    return fibers, metrics


def joined(*detectors):
    """Return several detectors' tables concatenated, as the report reads them."""
    return tuple(pd.concat(tables, ignore_index=True) for tables in zip(*detectors, strict=True))


#: A candidate with a neighbour's light on r4 (fiber 9, and its copy 8), against a clean calibration in force.
NEW = joined(calibration("r", 4, {9: 0.19, 8: 0.06, 3: 0.004}, {8: "6 7 9"}), calibration("b", 1))
ASIS = joined(calibration("r", 4, visit0=149068), calibration("b", 1, visit0=149068))


def testOverLimitIsOneRowPerFiberAndArm():
    over = overLimit(NEW[0])
    assert list(over["fiberId"]) == [8, 9] and set(over["detector"]) == {"r4"}
    assert list(over["replaced"]) == [True, False] and over["donors"].iloc[0] == "6 7 9"
    # Negative control: fiber 3, at 0.004, is under the limit and comes in only below it.
    assert WING_EXCESS_LIMIT == 0.01
    assert 3 in set(overLimit(NEW[0], limit=0.003)["fiberId"])
    assert overLimit(ASIS[0]).empty


def testFibersOverLimitHaveAnArmPerColumn():
    """One fiber, over the limit in two arms, is one row; a copy is told from a measured profile."""
    both = joined(
        calibration("b", 4, {9: 0.07}),
        calibration("r", 4, {9: 0.19, 8: 0.06}, {8: "6 7 9"}),
        calibration("n", 4, {9: 0.21, 12: 0.03}),
    )
    table = fibersOverLimit(both[0])
    assert list(table.columns) == ["spectrograph", "fiberId", "b", "r", "n", "copy", "donors"]
    assert list(table["fiberId"]) == [8, 9, 12]  # by fiber, not by arm
    nine = table.set_index("fiberId").loc[9]
    assert (nine["b"], nine["r"], nine["n"]) == pytest.approx((0.07, 0.19, 0.21))
    eight = table.set_index("fiberId").loc[8]
    assert pd.isna(eight["b"]) and eight["r"] == pytest.approx(0.06) and bool(eight["copy"])
    assert eight["donors"] == "6 7 9" and not bool(nine["copy"])
    assert fibersOverLimit(ASIS[0]).empty


def testNewIsAgainstTheCalibrationInForce():
    before = joined(calibration("r", 4, {12: 0.03}, visit0=149068), calibration("b", 1, visit0=149068))
    after = joined(calibration("r", 4, {9: 0.19, 12: 0.03}), calibration("b", 1))
    table = fibersOverLimit(after[0], before[0]).set_index("fiberId")
    assert bool(table.loc[9, "new"]) and not bool(table.loc[12, "new"])
    # Negative control: against a clean calibration both are new.
    assert fibersOverLimit(after[0], ASIS[0])["new"].all()


def testDetectorTableCountsMeasuredAndCopiesApart():
    table = detectorTable(*NEW, ASIS[0])
    assert list(table.columns) == list(DETECTOR_COLUMNS)
    assert list(table["detector"]) == ["b1", "r4"]  # blue first, then red
    r4 = table.set_index("detector").loc["r4"]
    assert (r4["nOverMeasured"], r4["nOverCopies"], r4["nReplaced"]) == (1, 1, 1)
    # Candidate minus previous, over the fibers both measured: one of 19 rose, so the median did not move.
    assert r4["wingFracChange"] == pytest.approx(0.0, abs=1e-9)
    assert table.set_index("detector").loc["b1", "nOverMeasured"] == 0
    # Without a calibration to set it against there is no change.
    assert detectorTable(*NEW)["wingFracChange"].isna().all()


def testWhatToDoNamesTheFibersNotToCertify():
    byFiber, detectors = fibersOverLimit(NEW[0], ASIS[0]), detectorTable(*NEW, ASIS[0])
    items = whatToDo(byFiber, detectors, [], "asis")
    assert len(items) == 2
    assert items[0].startswith(
        "**Do not certify as built: 1 measured fiber is over the limit and not in asis.**"
    )
    assert items[0].endswith("Spectrograph 4: 9.")
    assert items[1].startswith("1 copy is over the limit. Nothing to do for them directly")
    # A clean candidate: one item, saying so.
    clean = whatToDo(fibersOverLimit(ASIS[0], ASIS[0]), detectorTable(*ASIS, ASIS[0]), [], "asis")
    assert clean == [next(iter(clean))] and clean[0].startswith("Nothing here stands against certifying")


def testWhatToDoSeparatesWhatWasAlreadyThere():
    before = joined(calibration("r", 4, {12: 0.03}, visit0=149068))
    after = joined(calibration("r", 4, {9: 0.19, 12: 0.03}))
    items = whatToDo(fibersOverLimit(after[0], before[0]), detectorTable(*after, before[0]), [], "asis")
    assert "1 measured fiber is over the limit and not in asis" in items[0] and "4: 9." in items[0]
    assert (
        items[1].startswith("1 measured fiber is over the limit as already in asis") and "4: 12." in items[1]
    )


def moved(wingFrac=0.0, fwhm=0.0):
    """Return what to do for b4 with every fiber's wing fraction and width up by these from the one in force."""
    before = joined(calibration("b", 4, visit0=149068))
    fibers, metrics = calibration("b", 4)
    fibers = fibers.assign(wingFrac=fibers["wingFrac"] + wingFrac, fwhm=fibers["fwhm"] + fwhm)
    shift = {"medWingFrac": wingFrac, "medProfileFwhm": fwhm}
    metrics = metrics.assign(
        value=[v + shift.get(m, 0.0) for m, v in zip(metrics["metric"], metrics["value"], strict=True)]
    )
    return whatToDo(fibersOverLimit(fibers, before[0]), detectorTable(fibers, metrics, before[0]), [], "asis")


def testWhatToDoNamesAWholeDetectorThatMoved():
    """Every fiber of a detector up together: no fiber stands out, so the detector is named, by the registry's limits."""
    assert (PROFILE_LIMITS["wingFractionChange"].warn, PROFILE_LIMITS["wingFractionChange"].fail) == (
        0.008,
        0.015,
    )
    assert (PROFILE_LIMITS["widthChange"].warn, PROFILE_LIMITS["widthChange"].fail) == (2.0, 4.0)
    assert WING_EXCESS_LIMIT == PROFILE_LIMITS["wingExcess"].warn == 0.01
    (item,) = moved(wingFrac=0.010)
    assert item.startswith("**b4: the whole detector's median wing fraction rose by +0.010**")
    (item,) = moved(wingFrac=0.020)
    assert item.startswith(
        "**Do not certify as built: b4: the whole detector's median wing fraction rose by +0.020**"
    )
    # 3.04 px wider by 0.09 px is 3.0 %, by 0.15 px 4.9 %.
    (item,) = moved(fwhm=0.09)
    assert item.startswith("**b4: the detector's median profile width rose by 3.0 %**")
    (item,) = moved(fwhm=0.15)
    assert item.startswith(
        "**Do not certify as built: b4: the detector's median profile width rose by 4.9 %**"
    )
    # Negative control: a rise under the limits is not named, and neither is a fall of any size.
    assert moved(wingFrac=0.005, fwhm=0.03)[0].startswith("Nothing")
    assert moved(wingFrac=-0.012, fwhm=-0.2)[0].startswith("Nothing")


def testWhatToDoStopsAtMissingAndUnmeasuredProfiles():
    fibers, metrics = calibration("r", 4)
    metrics = metrics.assign(
        value=[
            2.0 if m == "nMissing" else 1.0 if m == "nUnmeasured" else v
            for m, v in zip(metrics["metric"], metrics["value"], strict=True)
        ]
    )
    items = whatToDo(fibersOverLimit(fibers), detectorTable(fibers, metrics), [])
    assert items[0] == "**Do not certify: 2 expected fibers have no profile** (r4)."
    assert items[1].startswith("**Do not certify: 1 profile could not be measured** (r4)")


def withMinimum(tables, lowest):
    """Return a detector's tables with the stored ``minimum`` column, ``lowest`` giving chosen fibers' values."""
    fibers, metrics = tables
    fibers = fibers.assign(
        minimum=[lowest.get(int(ff), -0.002) for ff in fibers["fiberId"]], placeholder=False
    )
    return fibers, metrics


def testProfilesFarBelowZeroAreListed():
    """A profile fitted where the detector is masked holds values far below zero; it is named with its detector."""
    fibers, metrics = withMinimum(calibration("n", 2, replaced={7: "5 6 8"}), {5: -1.49, 7: -0.5, 11: -0.05})
    negative = negativeProfiles(fibers)
    assert list(negative["fiberId"]) == [5, 7] and list(negative["detector"]) == ["n2", "n2"]
    assert list(negative["copy"]) == [False, True] and negative["minimum"].iloc[0] == pytest.approx(-1.49)
    # Negative control: a profile at -0.05, within what noise gives, is not listed, and nor is one at the limit.
    assert 11 not in set(negative["fiberId"])
    assert negativeProfiles(fibers.assign(minimum=PROFILE_MINIMUM_LIMIT)).empty
    # A table without the column (an older one) lists nothing.
    assert negativeProfiles(fibers.drop(columns="minimum")).empty
    report = buildProfileReport({"new": (fibers, metrics)}, {"new": "`x`"}, "t")
    sections = [line for line in report.splitlines() if line.startswith("## ")]
    assert "## new: profiles far below zero" in sections
    assert "| n2 | 5 | -1.49 |  |" in report and "| n2 | 7 | -0.50 | 5 6 8 |" in report
    # Negative control: the same detector without them has no such section, and nothing stands against it.
    clean = buildProfileReport({"new": withMinimum(calibration("n", 2), {})}, {"new": "`x`"}, "t")
    assert "profiles far below zero" not in clean


def testReportLeadsWithWhatToDo():
    report = buildProfileReport(
        {"asis": ASIS, "new": NEW},
        {"asis": "the inputs as they are: `PFS/defaults`", "new": "`u/me/profilesGen`"},
        "fiberProfiles before certification",
        previous="asis",
        note="Resolved for visit 156021.",
        figures={"new": "profiles-new.png"},
    )
    assert report.startswith("# fiberProfiles before certification\n\nResolved for visit 156021.")
    assert "| asis (in force) | the inputs as they are: `PFS/defaults` |" in report
    assert "| new (candidate) | `u/me/profilesGen` |" in report
    sections = [line for line in report.splitlines() if line.startswith("## ")]
    assert sections == [
        "## new: what to do",
        "## new: fibers over the limit",
        "## new: detectors",
    ]  # none for asis
    assert "![Wing light above the neighbours, along the slits (new)](profiles-new.png)" in report
    assert "### Spectrograph 4" in report
    assert "| fiber | b | r | copy of | new |" in report
    assert "| 9 |  | 0.190 |  | new |" in report
    assert "| 8 |  | 0.060 | 6 7 9 | new |" in report
    assert report.index("what to do") < report.index("fibers over the limit") < report.index(": detectors")
    # Without a calibration in force there is no change column and no "new".
    alone = buildProfileReport({"new": NEW}, {"new": "`x`"}, "t")
    assert (
        "| fiber | b | r | copy of |\n" in alone
        and "change" not in alone.split("## new: detectors")[1].split("\n")[2]
    )


def testADetectorTheCalibrationInForceLacksIsNotCompared():
    """The collection in force has no b1: what the candidate shows there counts as new, and the report says so."""
    before = joined(
        calibration("r", 4, visit0=149068, run="u/me/old/1"),
        calibration("b", 1, {5: 0.03}, run="PFS/other/2"),
    )
    after = joined(calibration("r", 4), calibration("b", 1, {5: 0.03}))
    collections = {"old": "u/me/old", "new": "u/me/profilesGen"}
    report = buildProfileReport(
        {"old": before, "new": after},
        {"old": "`u/me/old`", "new": "`u/me/profilesGen`"},
        "t",
        previous="old",
        collections=collections,
    )
    assert "**No comparison for b1.**" in report
    assert "| 5 | 0.030 |  |  | new |" in report
    # Negative control: read from its own collection, the same fiber is already there and is not new.
    same = joined(
        calibration("r", 4, visit0=149068, run="u/me/old/1"), calibration("b", 1, {5: 0.03}, run="u/me/old/1")
    )
    report = buildProfileReport(
        {"old": same, "new": after},
        {"old": "`u/me/old`", "new": "`u/me/profilesGen`"},
        "t",
        previous="old",
        collections=collections,
    )
    assert "No comparison" not in report and "| 5 | 0.030 |  |  |  |" in report


def testADetectorTheCandidateDoesNotHoldIsNamed():
    """The candidate's collection has no b1: the inputs after it are measured, under the candidate's name."""
    mixed = joined(calibration("r", 4), calibration("b", 1, run="PFS/calib/inForce/2"))
    sources, elsewhere = calibrationSources(mixed[0], "u/me/profilesGen")
    assert sources == {"PFS/calib/inForce/2": ["b1"], "u/me/profilesGen/1": ["r4"]}
    assert elsewhere == ["b1"]
    # The candidate's RUN is inside its collection, or is it; the inputs as they are name nothing.
    assert calibrationSources(mixed[0], "u/me/profilesGen/1")[1] == ["b1"]
    assert calibrationSources(mixed[0], "")[1] == []
    # Negative control: a collection that only shares a prefix with the RUN is not its parent.
    assert calibrationSources(mixed[0], "u/me/profiles")[1] == ["b1", "r4"]

    collections = {"new": "u/me/profilesGen"}
    report = buildProfileReport({"new": mixed}, {"new": "`u/me/profilesGen`"}, "t", collections=collections)
    assert "- `u/me/profilesGen/1`: r4" in report and "- `PFS/calib/inForce/2`: b1" in report
    assert "**Measure again: b1 are not the candidate's.**" in report
    clean = buildProfileReport({"new": NEW}, {"new": "`u/me/profilesGen`"}, "t", collections=collections)
    assert "Measure again" not in clean


def arguments(**overrides):
    values = {
        "visits": [156021],
        "detectors": None,
        "jobs": 8,
        "butler": "/work/datastore",
        "inputs": ["PFS/defaults"],
        "prefix": "u/me/profiles/run31",
    }
    return SimpleNamespace(**(values | overrides))


def testCandidateCollectionGoesFirstInTheInputs():
    command = calibProfilesCli.candidateCommand(arguments(), "new", "u/me/profilesGen")
    assert command[command.index("-i") + 1] == "u/me/profilesGen,PFS/defaults"
    assert command[command.index("-o") + 1] == "u/me/profiles/run31/new"
    assert command[command.index("-p") + 1].endswith("pipelines/fiberProfilesQa.yaml")
    assert "-c" not in command  # the task measures on a visit of any type: no configuration is passed
    assert command[command.index("-d") + 1] == "instrument = 'PFS' AND visit IN (156021)"
    # The inputs as they are: nothing is put before them.
    inForce = calibProfilesCli.candidateCommand(arguments(), "inForce", "")
    assert inForce[inForce.index("-i") + 1] == "PFS/defaults"
    # Negative control: the candidate after the inputs would resolve the calibration in force instead.
    assert not command[command.index("-i") + 1].startswith("PFS/defaults")


def testSeveralVisitsCoverTheArmsOneVisitDoesNot():
    """A visit exposes the red arm in low or in medium resolution: two visits measure all four arms."""
    command = calibProfilesCli.candidateCommand(arguments(visits=[156021, 155123]), "new", "u/me/gen")
    assert command[command.index("-d") + 1] == "instrument = 'PFS' AND visit IN (156021, 155123)"


def testADetectorMeasuredOnTwoVisitsIsReportedOnce():
    twice = tuple(pd.concat([table, table], ignore_index=True) for table in NEW)
    once = buildProfileReport({"new": NEW}, {"new": "`x`"}, "t")
    assert buildProfileReport({"new": twice}, {"new": "`x`"}, "t") == once


def testDetectorsNarrowTheDataQuery():
    command = calibProfilesCli.candidateCommand(arguments(detectors=["r4", "b1"]), "new", "u/me/gen")
    assert command[command.index("-d") + 1] == (
        "instrument = 'PFS' AND visit IN (156021) AND ((arm = 'r' AND spectrograph = 4) OR (arm = 'b' AND spectrograph = 1))"
    )


def testDryRunPrintsTheCommandsAndRunsNothing(capsys, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must not run pipetask")

    monkeypatch.setattr(calibProfilesCli.subprocess, "run", refuse)
    argv = ["measure", "--visits", "156021", "--prefix", "u/me/p", "--candidate", "u/me/gen", "--dry-run"]
    assert calibProfilesCli.main(argv) == 0
    out = capsys.readouterr().out
    # The calibration in force is measured without being named, with the inputs as they are.
    assert "# inForce (1 of 2)" in out and "# candidate (2 of 2)" in out
    assert (
        "-i PFS/defaults -o u/me/p/inForce" in out and "-i u/me/gen,PFS/defaults -o u/me/p/candidate" in out
    )
    # Negative control: left out, it is not measured.
    assert calibProfilesCli.main([*argv, "--no-in-force"]) == 0
    out = capsys.readouterr().out
    assert "inForce" not in out and "# candidate (1 of 1)" in out


@pytest.fixture
def measured(services, monkeypatch, tmp_path):
    """Stand in for the Butler of a report: every candidate's collection holds its tables.

    Returns ``main``'s arguments for a report on a candidate and the collections read.
    """
    from pfs.drp.qa.comparison import butlerQueries

    read = []

    def readTables(butler, collection, visits):
        read.append(collection)
        return ASIS if collection.endswith("/inForce") else NEW

    monkeypatch.setattr(butlerQueries, "collectionExists", lambda butler, name: True)
    monkeypatch.setattr(butlerQueries, "readProfileQa", readTables)
    argv = ["report", "--visits", "156021", "--prefix", "u/me/p", "--candidate", "u/me/profilesGen"]
    return SimpleNamespace(argv=[*argv, "-o", str(tmp_path / "profiles.md")], read=read, directory=tmp_path)


def sections(directory):
    return [line for line in (directory / "profiles.md").read_text().splitlines() if line.startswith("## ")]


def testReportSetsTheCandidateAgainstTheCalibrationInForce(measured):
    assert calibProfilesCli.main(measured.argv) == 0
    assert measured.read == ["u/me/p/inForce", "u/me/p/candidate"]
    # The calibration in force is what the candidate is set against: it has no section and no figure.
    assert sections(measured.directory) and all(
        line.startswith("## candidate: ") for line in sections(measured.directory)
    )
    assert sorted(path.name for path in measured.directory.glob("*.png")) == ["profiles-candidate.png"]
    for label in ("inForce", "candidate"):
        assert (measured.directory / f"profiles-{label}.fibers.parquet").exists()
    compared = (measured.directory / "profiles.md").read_text()
    # Negative control: left out, nothing is read of it, and the candidate's report differs: no comparison.
    measured.read.clear()
    assert calibProfilesCli.main([*measured.argv, "--no-in-force"]) == 0
    assert measured.read == ["u/me/p/candidate"]
    assert all(line.startswith("## candidate: ") for line in sections(measured.directory))
    assert (measured.directory / "profiles.md").read_text() != compared


def testPreviousNamesACollectionToSetTheOthersAgainst(measured, capsys, monkeypatch):
    assert calibProfilesCli.main([*measured.argv, "--previous", "PFS/calib/old"]) == 0
    # It takes the place of the calibration in force: the report has one reference, and one candidate.
    assert measured.read == ["u/me/p/previous", "u/me/p/candidate"]
    labels = {line.split(":")[0] for line in sections(measured.directory)}
    assert labels == {"## candidate"}  # the reference has no section and no figure of its own
    assert sorted(path.name for path in measured.directory.glob("*.png")) == ["profiles-candidate.png"]
    # The run measures it, its collection first in the inputs, under its fixed name, and not the
    # calibration in force.
    monkeypatch.setattr(calibProfilesCli.subprocess, "run", None)
    capsys.readouterr()
    run = [
        "measure",
        *measured.argv[1 : measured.argv.index("-o")],
        "--previous",
        "PFS/calib/old",
        "--dry-run",
    ]
    assert calibProfilesCli.main(run) == 0
    out = capsys.readouterr().out
    assert "-i PFS/calib/old,PFS/defaults -o u/me/p/previous" in out and "inForce" not in out


def testTheCalibrationInForceAloneIsReportedForItself(measured):
    argv = [word for word in measured.argv if word not in ("--candidate", "u/me/profilesGen")]
    assert calibProfilesCli.main(argv) == 0
    assert measured.read == ["u/me/p/inForce"]
    assert sections(measured.directory) and all(
        line.startswith("## inForce: ") for line in sections(measured.directory)
    )


def testReadProfileQaConcatenatesTheDetectorsOfAVisit():
    stored = {
        ("fiberProfilesQaFibers", "r", 4): NEW[0][NEW[0]["arm"] == "r"],
        ("fiberProfilesQaFibers", "b", 1): NEW[0][NEW[0]["arm"] == "b"],
        ("fiberProfilesQaMetrics", "r", 4): NEW[1][NEW[1]["arm"] == "r"],
        ("fiberProfilesQaMetrics", "b", 1): NEW[1][NEW[1]["arm"] == "b"],
    }
    asked = []

    def queryDatasets(name, collections, findFirst, where=None):
        asked.append((name, tuple(collections), findFirst, where))
        return [
            SimpleNamespace(dataId={"visit": 156021, "arm": arm, "spectrograph": spectrograph}, name=name)
            for (kind, arm, spectrograph) in stored
            if kind == name
        ]

    def get(ref):
        return stored[(ref.name, ref.dataId["arm"], ref.dataId["spectrograph"])]

    butler = SimpleNamespace(registry=SimpleNamespace(queryDatasets=queryDatasets), get=get)
    fibers, metrics = readProfileQa(butler, "u/me/profiles/run31/new", 156021)
    assert len(fibers) == 40 and list(fibers["arm"].unique()) == ["b", "r"]
    assert len(metrics) == 2 * len(METRICS)
    assert asked[0] == (
        "fiberProfilesQaFibers",
        ("u/me/profiles/run31/new",),
        True,
        "instrument = 'PFS' AND visit IN (156021)",
    )
    # Nothing stored: empty frames, for the command to say so.
    empty = SimpleNamespace(registry=SimpleNamespace(queryDatasets=lambda *a, **k: []), get=get)
    assert all(table.empty for table in readProfileQa(empty, "u/me/none"))


class ProfilesButler:
    """A Butler holding ``fiberProfilesQaMetrics`` of some detectors and a ``fiberProfiles`` in some RUNs.

    ``measured`` is ``(visit, arm, spectrograph, calibRun)``: the RUN each table records, empty for a table
    from before the task recorded it. ``held`` names the RUNs that hold a calibration; ``resolves`` is the
    RUN the collection's inputs resolve by now.
    """

    def __init__(self, measured, held=("u/me/gen/1",), resolves="PFS/calib/later/1"):
        self.measured = measured
        self.held = set(held)
        self.resolves = resolves
        self.asked = []

    def query_datasets(self, datasetType, collections=None, bind=None, **kwargs):
        if datasetType == "fiberProfilesQaMetrics":
            return [
                SimpleNamespace(
                    dataId={"visit": visit, "arm": arm, "spectrograph": spectrograph}, calibRun=run
                )
                for visit, arm, spectrograph, run in self.measured
                if visit in bind["visits"]
            ]
        assert datasetType == "fiberProfiles"
        (run,) = collections
        self.asked.append(("run", run, bind["armName"], bind["spectrographId"]))
        return [SimpleNamespace(run=run, arm=bind["armName"])] if run in self.held else []

    def get(self, ref):
        return pd.DataFrame({"metric": ["nProfiles", "nReplaced"], "calibRun": ref.calibRun})

    def query_dimension_records(self, element, where=None, bind=None, explain=True):
        return [SimpleNamespace(timespan=bind["visitId"])]

    def find_dataset(self, datasetType, dataId, collections=None, timespan=None):
        self.asked.append(("timespan", tuple(collections), dataId["arm"], dataId["spectrograph"], timespan))
        return SimpleNamespace(run=self.resolves, arm=dataId["arm"])


def testTheCalibrationFoundIsTheOneInTheRunTheTaskRecorded():
    measured = [
        (156021, "r", 4, "u/me/gen/1"),
        (156021, "b", 1, "u/me/gen/1"),
        (155123, "m", 4, "u/me/gen/1"),
        (155123, "b", 1, "u/me/gen/1"),
    ]
    butler = ProfilesButler(measured)
    found = findFiberProfiles(butler, "u/me/profiles/candidate", [156021, 155123])
    # By arm (b, r, n, m) and spectrograph; b1 was measured on both visits and is taken from the first named.
    assert [(row["arm"], row["spectrograph"], row["visit"]) for row in found] == [
        ("b", 1, 156021),
        ("r", 4, 156021),
        ("m", 4, 155123),
    ]
    # Each comes from the RUN its table records, not from what the collection resolves by now.
    assert {row["calibRun"] for row in found} == {"u/me/gen/1"} == {row["ref"].run for row in found}
    assert butler.asked == [
        ("run", "u/me/gen/1", "b", 1),
        ("run", "u/me/gen/1", "r", 4),
        ("run", "u/me/gen/1", "m", 4),
    ]
    # Negative control: the inputs resolve another calibration by now, and it is not the one returned.
    assert butler.resolves not in {row["calibRun"] for row in found}
    # The visits' order is the preference: named the other way round, b1 is taken from the other visit.
    swapped = findFiberProfiles(ProfilesButler(measured), "u/me/profiles/candidate", [155123, 156021])
    assert (swapped[0]["arm"], swapped[0]["visit"]) == ("b", 155123)
    assert findFiberProfiles(ProfilesButler([]), "u/me/profiles/candidate", [156021]) == []


def testARecordedRunThatNoLongerHoldsTheCalibrationIsNotResolvedAnew():
    measured = [(156021, "r", 4, "u/me/gone/1"), (156021, "b", 1, "u/me/gen/1")]
    butler = ProfilesButler(measured)
    found = findFiberProfiles(butler, "u/me/profiles/candidate", [156021])
    assert [(row["arm"], row["calibRun"]) for row in found] == [("b", "u/me/gen/1")]
    assert not [asked for asked in butler.asked if asked[0] == "timespan"]


def testATableThatRecordsNoRunIsResolvedThroughTheCollection():
    butler = ProfilesButler([(156021, "r", 4, "")])
    (row,) = findFiberProfiles(butler, "u/me/profiles/candidate", [156021])
    # At the time of the visit, as the task's input was.
    assert butler.asked == [("timespan", ("u/me/profiles/candidate",), "r", 4, 156021)]
    assert row["calibRun"] == butler.resolves


def testSampleTakesTheFlaggedFirstAndSpreadsTheRestAlongTheSlit():
    fiberId = range(1, 601)
    sample = sampleFibers(fiberId, flagged=[300, 17, 9999], count=25)
    assert len(sample) == 25 and sample == sorted(sample)
    assert {300, 17} <= set(sample) and 9999 not in sample
    # The rest reach both ends of the slit.
    assert sample[0] == 1 and sample[-1] == 600
    # At most half are flagged ones, the worst first.
    many = sampleFibers(fiberId, flagged=range(100, 140), count=25)
    assert len(many) == 25 and sum(100 <= each < 140 for each in many) >= 12
    assert set(range(100, 112)) <= set(many)
    # A detector with few fibers gives them all, once.
    assert sampleFibers([5, 3, 4], flagged=[4], count=25) == [3, 4, 5]
    # Negative control: without flagged fibers the one at 300 is not sought out.
    assert 300 not in sampleFibers(fiberId, count=25)


def testRunLoadsEachCalibrationItMeasured(tmp_path, monkeypatch, capsys):
    """The candidate and the calibration in force are loaded into qadb, each under its own output collection."""
    exits = {"candidate": 0, "inForce": 0}
    loaded = []

    def pipetask(command, **kwargs):
        label = command[command.index("-o") + 1].rsplit("/", 1)[-1]
        return SimpleNamespace(returncode=exits[label])

    monkeypatch.setattr(calibProfilesCli.subprocess, "run", pipetask)
    monkeypatch.setattr(calibProfilesCli, "loadCandidate", lambda args, label: loaded.append(label))
    argv = ["measure", "--visits", "156021", "--prefix", "u/me/p", "--candidate", "u/me/gen"]
    argv += ["--work-dir", str(tmp_path)]
    assert calibProfilesCli.main(argv) == 0
    assert sorted(loaded) == ["candidate", "inForce"]
    # --no-load measures only.
    loaded.clear()
    assert calibProfilesCli.main([*argv, "--no-load"]) == 0 and loaded == []
    # Negative control: a calibration whose measurement failed is not loaded.
    exits["candidate"] = 1
    assert calibProfilesCli.main(argv) == 1 and loaded == ["inForce"]
    capsys.readouterr()


def testTheReportSaysWhatEachOfTheCommandsCalibrationsIs():
    """Measured under the command's fixed names, a calibration is named for what it is, not for its place."""
    shown = {
        "inForce": "the inputs as they are: `PFS/defaults`",
        "candidate": "`u/me/gen`",
        "previous": "`u/me/before`",
    }
    # The calibration in force measured alone is not a candidate.
    alone = buildProfileReport({"inForce": ASIS}, shown, "t")
    assert "| inForce (in force) | the inputs as they are: `PFS/defaults` |" in alone
    both = buildProfileReport({"inForce": ASIS, "candidate": NEW}, shown, "t", previous="inForce")
    assert "| inForce (in force) |" in both and "| candidate | `u/me/gen` |" in both
    # A collection named to set the candidate against is not in force.
    named = buildProfileReport({"previous": ASIS, "candidate": NEW}, shown, "t", previous="previous")
    assert "| previous (set against) | `u/me/before` |" in named and "(in force)" not in named
    # Negative control: any other label keeps its place's name.
    other = buildProfileReport(
        {"asis": ASIS, "new": NEW}, {"asis": "`a`", "new": "`b`"}, "t", previous="asis"
    )
    assert "| asis (in force) |" in other and "| new (candidate) |" in other


def testAFiberAlreadyOverTheLimitThatIsNowBeyondTheFailLimitStopsCertification():
    """0.02 in force and 0.20 now: over the limit in both, so not new, and it is not what was in force."""
    assert PROFILE_LIMITS["wingExcess"].fail == 0.05
    before = joined(calibration("r", 4, {9: 0.02, 12: 0.03, 15: 0.07}, visit0=149068))
    after = joined(calibration("r", 4, {9: 0.20, 12: 0.03, 15: 0.08}))
    byFiber = fibersOverLimit(after[0], before[0]).set_index("fiberId")
    assert byFiber["new"].tolist() == [False, False, False]
    # Fiber 9 went beyond the FAIL limit; 15 was already beyond it; 12 stayed under it.
    assert byFiber["worse"].to_dict() == {9: True, 12: False, 15: False}
    items = whatToDo(byFiber.reset_index(), detectorTable(*after, before[0]), [], "asis")
    assert items[0].startswith(
        "**Do not certify as built: 1 measured fiber already over the limit in asis is now over 0.05"
    )
    assert "4: 9." in items[0]
    assert (
        items[1].startswith("2 measured fibers are over the limit as already in asis")
        and "4: 12, 15." in items[1]
    )
    # Negative control: with the fiber as it was in force, nothing stops certification.
    same = whatToDo(fibersOverLimit(before[0], before[0]), detectorTable(*before, before[0]), [], "asis")
    assert not any(item.startswith("**Do not certify") for item in same)
    report = buildProfileReport(
        {"asis": before, "new": after}, {"asis": "`a`", "new": "`b`"}, "t", previous="asis"
    )
    assert "| 9 | 0.200 |  | worse |" in report


def testTheWidthChangeIsBetweenTheMediansOfTheSameFibers():
    """Fibers that move apart leave the median where it was: no rise, whatever the median of their changes."""
    before, _ = calibration("b", 4, visit0=149068, count=3)
    after, metrics = calibration("b", 4, count=3)
    before = before.assign(fwhm=[3.0, 3.2, 3.4])
    after = after.assign(fwhm=[3.125, 3.2, 3.525])
    metrics = metrics.assign(
        value=[
            3.2 if m == "medProfileFwhm" else v
            for m, v in zip(metrics["metric"], metrics["value"], strict=True)
        ]
    )
    (row,) = detectorTable(after, metrics, before).itertuples()
    assert row.fwhmChange == pytest.approx(0.0) and row.fwhmPrevious == pytest.approx(3.2)
    assert whatToDo(fibersOverLimit(after, before), detectorTable(after, metrics, before), [], "asis")[
        0
    ].startswith("Nothing")
    # Negative control: the median of the fibers' own changes is 0.125 px, 4 % of what that would leave.
    assert np.median(after["fwhm"].to_numpy() - before["fwhm"].to_numpy()) == pytest.approx(0.125)
