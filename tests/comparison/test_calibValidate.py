"""Tests for `pfs.drp.qa.comparison.calibValidate` on two synthetic candidates."""

import pandas as pd

from pfs.drp.qa.comparison.calibValidate import buildValidationReport, compareCalibrations, validationSummary


def _metrics(offset: float, rms: float, visits=(100, 101, 200)):
    rows = []
    for visit in visits:
        for sp in (1, 2):
            for species in ("NeI", "Trace"):
                for reference, statusType, metric, value in (
                    ("calib", "BOTH", "medianDeltaX", offset if visit >= 200 else 0.0),
                    ("calib", "BOTH", "medianDeltaY", -offset if visit >= 200 else 0.0),
                    ("calib", "BOTH", "robustRmsDeltaX", rms),
                    ("calib", "BOTH", "robustRmsDeltaY", rms),
                    ("calib", "BOTH", "nLines", 1000.0),
                    ("visit", "RESERVED", "robustRmsDeltaX", rms / 2),
                    ("visit", "RESERVED", "robustRmsDeltaY", rms / 2),
                    ("visit", "RESERVED", "nLines", 100.0),
                ):
                    if species == "Trace" and metric.endswith("Y"):
                        continue
                    rows.append((visit, "b", sp, reference, species, statusType, metric, value))
    return pd.DataFrame(
        rows,
        columns=["visit", "arm", "spectrograph", "reference", "description", "statusType", "metric", "value"],
    )


def testCompareAndSummarise():
    table = compareCalibrations(
        {"asis": _metrics(0.5, 0.10), "pick": _metrics(0.1, 0.08)}, setVisits=[100, 101]
    )
    assert set(table["calibration"]) == {"asis", "pick"}
    assert set(table["detector"]) == {"b1", "b2"}
    assert (
        table.loc[table["visit"] == 100, "inSet"].all()
        and not table.loc[table["visit"] == 200, "inSet"].any()
    )
    ne = table[(table["species"] == "NeI") & (table["metric"] == "reserved RMS x")]
    assert (ne["nLines"] == 100.0).all()
    summary = validationSummary(table).set_index(["detector", "metric", "calibration"])
    assert summary.loc[("b1", "offset x vs calib", "asis"), "later"] == 0.5
    assert summary.loc[("b1", "offset x vs calib", "pick"), "later"] == 0.1
    assert (
        summary.loc[("b1", "offset x vs calib", "asis"), "set"] == 0.0
    )  # the set reads zero against its own build
    assert summary.loc[("b1", "reserved RMS x", "pick"), "set"] == 0.04
    # Negative control: an offset's sign must not cancel in the summary (absolute values).
    table2 = compareCalibrations({"asis": _metrics(-0.5, 0.10)}, setVisits=[100, 101])
    assert (
        validationSummary(table2)
        .set_index(["detector", "metric", "calibration"])
        .loc[("b1", "offset y vs calib", "asis"), "later"]
        == 0.5
    )


def testUnfittedCalibrationResidualsAreCompared():
    """A visit whose fit marked no usable lines stores its calibration residuals as UNFITTED."""
    frame = _metrics(0.5, 0.10)
    unfitted = (frame["visit"] == 200) & (frame["reference"] == "calib")
    frame.loc[unfitted, "statusType"] = "UNFITTED"
    table = compareCalibrations({"asis": frame}, setVisits=[100, 101])
    rows = table[(table["visit"] == 200) & (table["metric"] == "offset x vs calib")]
    assert len(rows) == 4 and (rows["value"] == 0.5).all() and (rows["nLines"] == 1000.0).all()
    # Negative control: a line set the comparison does not read stays out.
    frame.loc[unfitted, "statusType"] = "USED"
    table = compareCalibrations({"asis": frame})
    assert table[(table["visit"] == 200) & (table["metric"] == "offset x vs calib")].empty


def testNotTheCandidates():
    from pfs.drp.qa.comparison.calibValidate import notTheCandidates

    used = {"b1": ("a", "u/me/pick/1"), "r2": ("x", "PFS/calib/detectorMap/3"), "n4": None}
    # r2's reduction read a calibration the candidate does not hold; n4's is not known.
    assert notTheCandidates(used, {"a", "b"}) == {"r2": "PFS/calib/detectorMap/3"}
    # Negative control: a candidate that holds it has nothing to report.
    assert notTheCandidates(used, {"a", "x"}) == {}


def testReport():
    table = compareCalibrations(
        {"asis": _metrics(0.5, 0.10), "pick": _metrics(0.1, 0.08)}, setVisits=[100, 101]
    )
    report = buildValidationReport(
        table,
        "Run99 b1, b2",
        {"asis": "PFS/calib/x", "pick": "u/me/pick"},
        figures={"b1": "v-b1.png"},
        visitsNote="Visits: 100–200.",
    )
    assert report.startswith("# Run99 b1, b2")
    assert "| pick | `u/me/pick` |" in report
    assert "## b1" in report and "![b1](v-b1.png)" in report
    assert "| offset x vs calib | 0.000 (n=2) | 0.500 (n=1) | 0.000 (n=2) | 0.100 (n=1) |" in report


# --- slit-offset health and its report section (PIPE2D-1677) ------------------

import numpy as np  # noqa: E402

from pfs.drp.qa.comparison.calibValidate import buildSlitOffsetSection, slitOffsetHealth  # noqa: E402
from pfs.drp.qa.metrics.slitOffsets import CONFIRMED_COLUMNS, crossArmConfirmed  # noqa: E402


def _offsets(arm, spectrograph, bad=None, seed=1):
    """Return a `readSlitOffsets`-shaped frame: 4 MTP blocks of 20 fibers, a trend, maybe one bad fiber."""
    rng = np.random.default_rng(seed)
    nBlocks, per = 4, 20
    n = nBlocks * per
    group = np.repeat([f"MTP{b}" for b in range(nBlocks)], per)
    spatial = np.repeat(np.arange(nBlocks) * 1.0, per) + rng.normal(0.0, 0.01, n)
    spectral = rng.normal(0.0, 0.01, n)
    if bad is not None:
        spatial[bad - 1] += 0.3
    return pd.DataFrame(
        {
            "arm": arm,
            "spectrograph": spectrograph,
            "fiberId": np.arange(1, n + 1),
            "spatial": spatial,
            "spectral": spectral,
            "group": group,
        }
    )


def _run(bad):
    return pd.concat([_offsets("b", 1, bad=bad), _offsets("r", 1, bad=bad)], ignore_index=True)


def testSlitOffsetHealthFlagsPerDetector():
    flagged = slitOffsetHealth(_run(bad=27))
    assert set(flagged["arm"]) == {"b", "r"}
    assert set(flagged.loc[flagged["outlier"], "fiberId"]) == {27}
    confirmed = crossArmConfirmed(flagged)
    assert confirmed["fiberId"].to_list() == [27] and confirmed.iloc[0]["nArms"] == 2


def testSlitOffsetSectionListsConfirmed():
    md = buildSlitOffsetSection(crossArmConfirmed(slitOffsetHealth(_run(bad=27))))
    assert "## Slit offsets" in md and "SM1" in md and "27" in md


def testSlitOffsetSectionEmpty():
    empty = pd.DataFrame({c: pd.Series(dtype=d) for c, d in CONFIRMED_COLUMNS.items()})
    assert "No confirmed slit-offset outliers." in buildSlitOffsetSection(empty)


def testSlitOffsetSectionChangeVsPrevious():
    current = crossArmConfirmed(slitOffsetHealth(_run(bad=27)))
    previous = crossArmConfirmed(slitOffsetHealth(_run(bad=50)))
    md = buildSlitOffsetSection(current, previous, previousLabel="run30")
    assert "1 new" in md and "cleared" in md and "run30" in md
    # The status column is a column of its own, not merged into the last header cell.
    header = next(line for line in md.splitlines() if line.startswith("| detector"))
    cells = [c.strip() for c in header.strip("|").split("|")]
    assert cells[-1] == "status" and len(cells) == 6


# --- the command line (drpQa.py calib detectorMaps) --------------------------------

from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402

from pfs.drp.qa.comparison import butlerQueries, calibValidateCli  # noqa: E402
from pfs.drp.qa.comparison.reduction import REDUCE_LABELS, REDUCE_PIPELINE, drpActorConfig  # noqa: E402
from pfs.drp.qa.metrics import readers  # noqa: E402

SET = [10, 11, 12, 13, 14, 15, 16, 20, 21]
DAILY = [200, 201, 202, 203]


@pytest.fixture
def world(tmp_path, periods, visit, listing, services, monkeypatch):
    """Make a run with a calibration set, nightly arcs and what `calib detectorMaps` must leave out.

    Taken again as a set after it, HgCd (80 to 82, group 10), which is in no calibration set.
    The set is the recipe in one sequence group, on the home design: Neon (10 to 12), Argon, Xenon,
    Krypton and HgCd (13 to 16) and a trace sequence (20, 21). An arc each night (200 to 203) is
    the daily cadence. Left out: the set's engineering-fiber arcs (30 to 32), black-dot arcs taken
    as a set (70 to 72), a bootstrap's arc (40), a one-off trace (2), a science exposure (50) and a
    dark (60).
    Returns ``main``'s common arguments, the pipetask commands run, the exit status to give
    each (by a string of the command, default 0) and ``withoutPfsConfig``: the visits the Butler
    is to hold a raw image but no pfsConfig for (none unless a test names some).
    """
    home = {"design": 1}
    recipe = {"group": 8, **home}
    lamps = {52: "neon=5", 60: "argon=15", 61: "xenon=45", 62: "krypton=70", 63: "hgcd=45", 64: "neon=5"}
    lamps[65] = "hgcd=45"
    rows = [
        *(
            visit(v, f"2026-01-03 18:0{v - 10}", "scienceArc", sequence=52, name="Arc: Neon", **recipe)
            for v in SET[:3]
        ),
        *(visit(v, f"2026-01-03 18:0{v - 10}", "scienceArc", sequence=47 + v, **recipe) for v in SET[3:7]),
        *(
            visit(v, f"2026-01-03 18:1{v - 20}", "scienceTrace", sequence=53, name="Trace", **recipe)
            for v in SET[7:]
        ),
        *(
            visit(
                30 + i,
                f"2026-01-03 18:2{i}",
                "scienceArc",
                sequence=54,
                name="DetectorMap test (Ne)",
                **recipe,
            )
            for i in range(3)
        ),
        *(
            visit(
                70 + i, f"2026-01-04 18:2{i}", "scienceArc", sequence=64, name="Arc: Neon", group=9, design=2
            )
            for i in range(3)
        ),
        *(
            visit(
                80 + i, f"2026-01-04 18:3{i}", "scienceArc", sequence=65, name="Arc: HgCd", group=10, **home
            )
            for i in range(3)
        ),
        *(
            visit(v, f"2026-01-{2 + i:02d} 17:00", "scienceArc", sequence=v, name="Arc: Neon", **home)
            for i, v in enumerate(DAILY)
        ),
        visit(40, "2026-01-02 16:00", "scienceArc", sequence=55, name="Bootstrap (Ne)", **home),
        visit(2, "2026-01-03 17:05", "scienceTrace", sequence=51, name="Trace", **home),
        visit(50, "2026-01-03 21:00", "scienceObject", sequence=56),
        visit(60, "2026-01-03 16:00", "darks", sequence=57),
    ]
    table = listing(*rows)
    byType = {
        "scienceArc": "iic scienceArc neon=5 duplicate=3",
        "scienceTrace": "iic scienceTrace halogen=30",
    }
    table["cmd_str"] = table["sequence_type"].map(byType).fillna("")
    for sequence, lamp in lamps.items():
        table.loc[table["iic_sequence_id"] == sequence, "cmd_str"] = f"iic scienceArc {lamp} duplicate=3"
    table.loc[table["iic_sequence_id"] == 54, "cmd_str"] = (
        "iic scienceArc iisNeon=40 forcePfsConfig duplicate=3"
    )
    services.listing = table

    commands, status = [], {}

    def pipetask(command, stdout=None, stderr=None):
        commands.append(command)
        stdout.write("pipetask ran\n")
        text = " ".join(command)
        return SimpleNamespace(returncode=next((code for key, code in status.items() if key in text), 0))

    monkeypatch.setattr(calibValidateCli.subprocess, "run", pipetask)
    withoutPfsConfig, holdingsAsked = [], []

    def visitsWithoutPfsConfig(butler, visits, collections, detectors=None):
        holdingsAsked.append((sorted(int(v) for v in visits), list(collections), list(detectors)))
        return sorted(set(withoutPfsConfig) & {int(v) for v in visits})

    monkeypatch.setattr(butlerQueries, "visitsWithoutPfsConfig", visitsWithoutPfsConfig)
    # The candidate's reductions read its own detectorMap_calib, unless a test says what a detector read.
    readBy, provenanceAsked = {}, []

    def detectorMapUsed(butler, visit, arm, spectrograph, collections):
        provenanceAsked.append((visit, f"{arm}{spectrograph}", collections))
        return readBy.get(f"{arm}{spectrograph}", ("pick-map", "u/me/pick/20260103T000000Z"))

    monkeypatch.setattr(butlerQueries, "detectorMapUsed", detectorMapUsed)
    monkeypatch.setattr(butlerQueries, "heldDetectorMaps", lambda butler, collection: {"pick-map"})
    monkeypatch.setattr(butlerQueries, "collectionExists", lambda butler, name: name != "u/me/mistyped")
    arguments = ["--period", "run1", "--runs", str(tmp_path / "runs.yaml"), "--prefix", "u/me/validate"]
    arguments += [
        "--candidate",
        "u/me/pick",
        "--work-dir",
        str(tmp_path / "logs"),
    ]
    return SimpleNamespace(
        arguments=arguments,
        commands=commands,
        status=status,
        directory=tmp_path,
        readBy=readBy,
        provenanceAsked=provenanceAsked,
        withoutPfsConfig=withoutPfsConfig,
        holdingsAsked=holdingsAsked,
    )


def chosen(world, *extra):
    parser = SimpleNamespace(
        period="run1",
        runs=str(world.directory / "runs.yaml"),
        visit_range=None,
        opdb_host="pfsa-db",
        opdb_port=5432,
        opdb_dbname="opdb",
        opdb_user="public_user",
    )
    for key, value in extra:
        setattr(parser, key, value)
    return calibValidateCli.chooseVisits(parser)


def testTheVisitsAreTheCalibrationSetAndTheDailyArcsAndTraces(world, services):
    visits = chosen(world)
    assert sorted(visits["pfs_visit_id"]) == SET + DAILY
    assert visits.loc[visits["pfs_visit_id"].isin(SET), "inSet"].all()
    assert not visits.loc[visits["pfs_visit_id"].isin(DAILY), "inSet"].any()
    assert set(visits.loc[visits["pfs_visit_id"].isin(DAILY), "cadence"]) == {"daily"}
    # The listing is read from the opdb named on the command line, over the period.
    assert services.opdbs == [{"host": "pfsa-db", "port": 5432, "dbname": "opdb", "user": "public_user"}]
    # Negative control: the black-dot arcs are a set by their cadence, like the recipe's; the design keeps
    # them out. On the home design they would be recipe exposures, though of a group after the set's.
    listed = services.listing.set_index("pfs_visit_id")
    assert listed.loc[70, "sequence_type"] == "scienceArc" and 70 not in set(visits["pfs_visit_id"])
    services.designs = pd.DataFrame({"pfs_design_id": [1, 2], "design_name": ["cobraHome", "cobraHome"]})
    assert sorted(chosen(world)["pfs_visit_id"]) == SET + DAILY


def testVisitRangesTakeEveryArcAndTraceInThem(world, services):
    # 2 is a one-off trace and 40 a bootstrap's arc: a range takes them, whatever their cadence.
    assert sorted(chosen(world, ("visit_range", [(2, 40)]))["pfs_visit_id"]) == [2, *SET, 40]
    assert sorted(chosen(world, ("visit_range", [(10, 12), (20, 21)]))["pfs_visit_id"]) == [
        10,
        11,
        12,
        20,
        21,
    ]
    # The named visits may be another set than the run's first: the recipe exposures taken as a set are
    # "the set" in the report, the others the nights after it. 80 to 82 are in no calibration set of the run.
    named = chosen(world, ("visit_range", [(70, 82), (200, 201)])).set_index("pfs_visit_id")["inSet"]
    assert named.loc[80:82].all() and not named.loc[200:201].any()
    # Arcs behind the black dots are a set by their cadence and no recipe exposure: reduced, as named,
    # and not counted with the set.
    assert not named.loc[70:72].any()
    # Negative control: unnamed, the set is the run's calibration set, which 80 to 82 are no part of.
    assert 80 not in set(chosen(world)["pfs_visit_id"])
    # Negative control: the engineering-fiber arcs are in the range, and only their lamp keeps them out.
    services.listing.loc[services.listing["iic_sequence_id"] == 54, "cmd_str"] = "iic scienceArc neon=5"
    assert {30, 31, 32} <= set(chosen(world, ("visit_range", [(2, 40)]))["pfs_visit_id"])
    with pytest.raises(SystemExit, match="no arcs or traces"):
        chosen(world, ("visit_range", [(50, 60)]))
    with pytest.raises(SystemExit, match="unknown period"):
        chosen(world, ("period", "run9"))


def commandArguments(**overrides):
    values = {"inputs": ["PFS/defaults"], "prefix": "u/me/validate", "butler": "/work/datastore", "jobs": 8}
    return SimpleNamespace(**(values | overrides))


def testCandidateCollectionGoesFirstInTheInputs():
    visits = pd.DataFrame({"pfs_visit_id": [11, 10]})
    (reduceName, reduce), (measureName, measure) = calibValidateCli.candidateCommands(
        commandArguments(), "candidate", "u/me/pick", visits, ["b1", "r2"]
    )
    assert (reduceName, measureName) == ("reduce", "measure")
    data = (
        "instrument = 'PFS' AND ((arm = 'b' AND spectrograph = 1) OR (arm = 'r' AND spectrograph = 2))"
        " AND visit IN (10, 11)"
    )
    for command in (reduce, measure):
        assert command[command.index("-i") + 1] == "u/me/pick,PFS/defaults"
        assert command[command.index("-o") + 1] == "u/me/validate/candidate"
        assert command[command.index("-d") + 1] == data
    # The reduction is drpActor's, for an arc; the measurement is dmLineResiduals alone, on the chain
    # the reduction made.
    assert reduce[reduce.index("-p") + 1] == f"{REDUCE_PIPELINE}#{','.join(REDUCE_LABELS)}"
    configs = [reduce[i + 1] for i, word in enumerate(reduce) if word == "-c"]
    assert configs == [f"{key}={value}" for key, value in drpActorConfig("scienceArc").items()]
    assert measure[measure.index("-p") + 1].endswith("#dmLineResiduals")
    assert "--rebase" in measure and "--rebase" not in reduce and "-c" not in measure
    # The inputs as they are: nothing is put before them.
    inForce = calibValidateCli.candidateCommands(commandArguments(), "inForce", "", visits, ["b1"])[0][1]
    assert inForce[inForce.index("-i") + 1] == "PFS/defaults"
    # Negative control: the candidate after the inputs would resolve the calibration in force instead.
    assert not reduce[reduce.index("-i") + 1].startswith("PFS/defaults")


def testDryRunPrintsTheCommandsAndRunsNothing(world, capsys):
    assert calibValidateCli.main(["measure", *world.arguments, "--detectors", "b1", "r2", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert world.commands == [] and not (world.directory / "logs").exists()
    for heading in (
        "# inForce (reduce)",
        "# inForce (measure)",
        "# candidate (reduce)",
        "# candidate (measure)",
    ):
        assert heading in out
    assert (
        "u/me/pick,PFS/defaults" in out
        and "visit IN (10, 11, 12, 13, 14, 15, 16, 20, 21, 200, 201, 202, 203)" in out
    )


def testAVisitWithoutPfsConfigIsLeftOutOfEveryPass(world, capsys):
    """Pipetask refuses a whole graph over one visit with a raw image and no pfsConfig."""
    world.withoutPfsConfig += [11, 201]
    assert calibValidateCli.main(["measure", *world.arguments, "--detectors", "b1", "r2"]) == 0
    assert "[11, 201]" in capsys.readouterr().out
    # The Butler is asked about the chosen visits, for the detectors to reduce, in the inputs every candidate shares.
    assert world.holdingsAsked == [(sorted(SET + DAILY), ["PFS/defaults"], ["b1", "r2"])]
    assert len(world.commands) == 4
    for command in world.commands:
        assert command[command.index("-d") + 1].endswith(
            "visit IN (10, 12, 13, 14, 15, 16, 20, 21, 200, 202, 203)"
        )
    # Negative control: with a pfsConfig for every visit, every chosen visit is in the pass.
    world.withoutPfsConfig.clear()
    world.commands.clear()
    assert calibValidateCli.main(["measure", *world.arguments, "--detectors", "b1", "r2"]) == 0
    assert world.commands[0][world.commands[0].index("-d") + 1].endswith(
        "visit IN (10, 11, 12, 13, 14, 15, 16, 20, 21, 200, 201, 202, 203)"
    )
    assert "left out" not in capsys.readouterr().out


def testNoVisitWithAPfsConfigStopsTheCommand(world):
    world.withoutPfsConfig += SET + DAILY
    with pytest.raises(SystemExit, match="no visit with a pfsConfig"):
        calibValidateCli.main(["measure", *world.arguments, "--detectors", "b1"])
    assert world.commands == []


def testTheCalibrationInForceCanBeLeftOut(world):
    """It is reduced by default, with the inputs as they are; a later candidate need not reduce it again."""
    assert calibValidateCli.main(["measure", *world.arguments, "--detectors", "b1", "--no-in-force"]) == 0
    assert {c[c.index("-o") + 1] for c in world.commands} == {"u/me/validate/candidate"}
    # Negative control: the default reduces it too (the test below).
    world.commands.clear()
    alone = [word for word in world.arguments if word not in ("--candidate", "u/me/pick")]
    assert calibValidateCli.main(["measure", *alone, "--detectors", "b1"]) == 0
    assert {c[c.index("-o") + 1] for c in world.commands} == {"u/me/validate/inForce"}
    assert {c[c.index("-i") + 1] for c in world.commands} == {"PFS/defaults"}


def testRunReducesThenMeasuresEachCandidate(world):
    assert calibValidateCli.main(["measure", *world.arguments, "--detectors", "b1"]) == 0
    outputs = [(c[c.index("-o") + 1], "--rebase" in c) for c in world.commands]
    assert outputs == [
        ("u/me/validate/inForce", False),
        ("u/me/validate/inForce", True),
        ("u/me/validate/candidate", False),
        ("u/me/validate/candidate", True),
    ]
    logs = sorted(path.name for path in (world.directory / "logs").iterdir())
    assert len(logs) == 4 and all(name.startswith("detectorMaps-run1-") for name in logs)
    assert sum("-inForce-reduce-" in name for name in logs) == 1


def testACandidateWhoseReductionFailedIsNotMeasured(world, capsys):
    world.status["-o u/me/validate/inForce"] = 1
    assert calibValidateCli.main(["measure", *world.arguments, "--detectors", "b1"]) == 1
    outputs = [(c[c.index("-o") + 1], "--rebase" in c) for c in world.commands]
    # The calibration in force stops at its reduction; the candidate is still reduced and measured.
    assert outputs == [
        ("u/me/validate/inForce", False),
        ("u/me/validate/candidate", False),
        ("u/me/validate/candidate", True),
    ]
    assert "inForce (reduce)" in capsys.readouterr().err
    # Negative control: with every command succeeding both are measured, and the status is 0.
    world.status.clear()
    world.commands.clear()
    assert calibValidateCli.main(["measure", *world.arguments, "--detectors", "b1"]) == 0
    assert len(world.commands) == 4


def testTheOldCandidateSyntaxStopsTheCommandBeforeAnythingIsRead(world, services):
    for item in ("pick=u/me/pick", "asis="):
        argv = [
            "measure",
            "--period",
            "run1",
            "--prefix",
            "u/me/validate",
            "--detectors",
            "b1",
            "--candidate",
            item,
        ]
        with pytest.raises(SystemExit, match="takes no label"):
            calibValidateCli.main(argv)
    assert services.opdbs == [] and services.butlers == [] and world.commands == []


def testReportComparesTheCandidatesOnTheChosenVisits(world, services, monkeypatch):
    read, offsetsRead = [], []

    def readMetrics(butler, visits, datasetType, collections, progress=False):
        read.append((datasetType, tuple(collections), tuple(visits)))
        offset = 0.5 if collections == ["u/me/validate/inForce"] else 0.1
        # 999 is no visit of the period, and b2 was not asked for: neither is compared.
        return _metrics(offset, 0.10, visits=(10, 11, 200, 999))

    def readSlitOffsets(butler, collection, visit=None):
        offsetsRead.append((collection, visit))
        return _run(bad=None if collection == "PFS/previous" else 27)

    monkeypatch.setattr(readers, "readMetrics", readMetrics)
    monkeypatch.setattr(butlerQueries, "readSlitOffsets", readSlitOffsets)
    world.withoutPfsConfig.append(203)  # left out of the run, so not read for the report either
    out = world.directory / "validate.md"
    argv = ["report", *world.arguments, "--detectors", "b1", "--previous", "PFS/previous", "-o", str(out)]
    assert calibValidateCli.main(argv) == 0

    assert [(b.repo, b.writeable) for b in services.butlers] == [("/work/datastore", False)]
    assert read == [
        ("dmLineResidualMetrics", (f"u/me/validate/{label}",), tuple(v for v in SET + DAILY if v != 203))
        for label in ("inForce", "candidate")
    ]
    table = pd.read_csv(out.with_suffix(".csv"))
    assert set(table["calibration"]) == {"inForce", "candidate"} and set(table["detector"]) == {"b1"}
    assert set(table["visit"]) == {10, 11, 200}
    assert (
        table.loc[table["visit"] == 10, "inSet"].all() and not table.loc[table["visit"] == 200, "inSet"].any()
    )
    later = table[(table["visit"] == 200) & (table["metric"] == "offset x vs calib")]
    assert later.groupby("calibration")["value"].first().to_dict() == {"candidate": 0.1, "inForce": 0.5}
    assert (world.directory / "validate-b1.png").exists() and not (
        world.directory / "validate-b2.png"
    ).exists()
    # Each candidate's slit offsets, read from its own collection, against the previous run's.
    # The output collections hold their inputs too: there the calibration is the one in force for the
    # last visit measured (not the last listed, 202, which need not be in the Butler), not the first
    # found. The previous run's collection is read as it is.
    assert offsetsRead == [
        ("PFS/previous", None),
        ("u/me/validate/inForce", 200),
        ("u/me/validate/candidate", 200),
    ]
    for label in ("inForce", "candidate"):
        flagged = pd.read_parquet(world.directory / f"validate-{label}.slitoffsets.parquet")
        assert set(flagged.loc[flagged["outlier"], "fiberId"]) == {27}
    report = out.read_text()
    assert "u/me/pick" in report and "validate-b1.png" in report and "PFS/previous" in report
    # The candidate's reductions were asked which detectorMap_calib they read: one image per detector,
    # and not the calibration in force's, which has no collection to check against.
    assert world.provenanceAsked == [(10, "b1", "u/me/validate/candidate")]


def testReportSaysWhenTheCandidateWasNotWhatWasReduced(world, monkeypatch, capsys):
    """The collection named for the report is not the one first in the inputs when it was reduced."""
    monkeypatch.setattr(readers, "readMetrics", lambda *a, **k: _metrics(0.1, 0.10, visits=(10, 11, 200)))
    monkeypatch.setattr(
        butlerQueries, "readSlitOffsets", lambda butler, collection, visit=None: _run(bad=None)
    )
    out = world.directory / "validate.md"
    argv = ["report", *world.arguments, "--detectors", "b1", "b2", "-o", str(out)]
    world.readBy["b2"] = ("other-map", "PFS/calib/detectorMap/3")
    assert calibValidateCli.main(argv) == 0
    (warning,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARNING")]
    assert "b2" in warning and "b1" not in warning and "PFS/calib/detectorMap/3" in warning
    report = out.read_text()
    assert "PFS/calib/detectorMap/3" in report and "u/me/pick/20260103T000000Z" not in report
    # A detector whose calexp names no detectorMap_calib is not known to be wrong: said, not warned of.
    world.readBy["b2"] = None
    assert calibValidateCli.main(argv) == 0
    printed = capsys.readouterr().out
    assert "WARNING" not in printed and "not checked" in printed
    # A candidate collection that does not exist stops the report before anything is drawn.
    for path in world.directory.glob("validate*"):
        path.unlink()
    mistyped = [word if word != "u/me/pick" else "u/me/mistyped" for word in argv]
    with pytest.raises(SystemExit, match="u/me/mistyped"):
        calibValidateCli.main(mistyped)
    assert not list(world.directory.glob("validate*"))
    # Negative control: reduced with the candidate's, nothing is said.
    world.readBy.clear()
    assert calibValidateCli.main(argv) == 0
    assert "WARNING" not in capsys.readouterr().out and "PFS/calib/detectorMap/3" not in out.read_text()


def testNoSlitOffsetsWhenNoCalibrationIsFound(world, monkeypatch, capsys):
    monkeypatch.setattr(readers, "readMetrics", lambda *a, **k: _metrics(0.1, 0.10, visits=(10, 11, 200)))
    empty = pd.DataFrame(
        columns=["arm", "spectrograph", "fiberId", "spatial", "spectral", "group", "collection"]
    )
    monkeypatch.setattr(butlerQueries, "readSlitOffsets", lambda butler, collection, visit=None: empty)
    out = world.directory / "validate.md"
    assert calibValidateCli.main(["report", *world.arguments, "--detectors", "b1", "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    assert (
        "inForce: no detectorMap_calib found" in printed
        and "candidate: no detectorMap_calib found" in printed
    )
    assert "## Slit offsets" not in out.read_text() and not list(
        world.directory.glob("*.slitoffsets.parquet")
    )


def testReportNeedsAnOutput(world):
    with pytest.raises(SystemExit, match="-o"):
        calibValidateCli.main(["report", *world.arguments, "--detectors", "b1"])
