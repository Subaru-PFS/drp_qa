r"""``drpQa.py calib validate``: validate candidate detectorMap calibrations against each other on the same visits.

``run`` reduces the chosen visits with the candidate's collection (``--candidate``) first in the
inputs, so its ``detectorMap_calib`` is the one used, and once with the inputs as they are, for the
calibration in force (``--no-in-force`` leaves it out), in two ``pipetask`` commands — ``reduceExposure``
with drpActor's arc/trace configuration, then ``dmLineResiduals`` on the reductions — into
``<prefix>/candidate`` and ``<prefix>/inForce``. ``report`` reads each one's ``dmLineResidualMetrics`` from the Butler and
writes the Markdown comparison of `pfs.drp.qa.comparison.calibValidate` with a figure per detector,
and a slit-offset section per candidate -- the fibers whose slit offset is an outlier in two or more
arms -- with the change from the previous run's calibration when ``--previous`` names it.
``report`` also says when a detector of the candidate's reductions did not read a
``detectorMap_calib`` the candidate's collection holds.

    drpQa.py calib validate run --period run31 --opdb-host pfsa-db \\
        --candidate u/wtg/pipe2d-1941/detectorMaps-pick \\
        --detectors b1 r2 --prefix u/wtg/pipe2d-1941/validate
    drpQa.py calib validate report ... -o validate-run31.md

The visits (the run's calibration set, `pfs.drp.qa.comparison.calibInputs.calibrationSet`, plus the
period's daily arcs and traces; or the arcs and traces in the ``--visits FIRST LAST`` ranges) come from
the opdb (``--opdb-host``). A visit the Butler holds a raw image
of the detectors for, but no ``pfsConfig``, is left out and named: ``pipetask`` would refuse a
candidate's whole pass over it.
"""

import argparse
import datetime
import shlex
import subprocess
import sys
from pathlib import Path

import pandas as pd

from pfs.drp.qa.comparison.calibInputs import (
    calibrationSet,
    lampsOf,
    readClassified,
    recipeSequences,
    setVisits,
)
from pfs.drp.qa.comparison.calibValidate import (
    buildSlitOffsetSection,
    buildValidationReport,
    compareCalibrations,
    notTheCandidates,
    slitOffsetHealth,
)
from pfs.drp.qa.comparison.candidates import candidates
from pfs.drp.qa.comparison.reduction import (
    MEASURE_PIPELINE,
    REDUCE_LABELS,
    REDUCE_PIPELINE,
    drpActorConfig,
)
from pfs.drp.qa.comparison.runs import loadPeriods


def chooseVisits(args) -> pd.DataFrame:
    periods = loadPeriods(args.runs)
    if args.period not in periods:
        raise SystemExit(f"unknown period {args.period}; known: {', '.join(periods)}")
    period = periods[args.period]
    from pfs.utils.database.opdb import OpDB

    opdb = OpDB(host=args.opdb_host, port=args.opdb_port, dbname=args.opdb_dbname, user="public_user")
    classified = readClassified(opdb, period, periods)
    if args.visits:
        visit = classified["pfs_visit_id"]
        inRanges = pd.Series(False, index=classified.index)
        for first, last in args.visits:
            inRanges |= (visit >= first) & (visit <= last)
        # The named visits may be another set than the run's first: the recipe exposures among them
        # that were taken as a set are the set, the rest the nights after it.
        recipe = set(recipeSequences(classified)["pfs_visit_id"])
        chosen = classified[inRanges].assign(
            inSet=lambda rows: rows["pfs_visit_id"].isin(recipe) & (rows["cadence"] == "set")
        )
    else:
        inSet = classified["pfs_visit_id"].isin(calibrationSet(classified)["pfs_visit_id"])
        chosen = classified.assign(inSet=inSet)[inSet | (classified["cadence"] == "daily")]
    chosen = chosen[chosen["sequence_type"].isin(["scienceArc", "scienceTrace"])]
    # Not the engineering-fiber lamps: they test nothing the science fibers' calibration is built from.
    chosen = chosen[~chosen["cmd_str"].map(lambda c: "(IIS)" in " ".join(lampsOf(c)))]
    if chosen.empty:
        raise SystemExit("no arcs or traces among the chosen visits")
    return chosen


def dropWithoutPfsConfig(butler, args, visits: pd.DataFrame) -> pd.DataFrame:
    """Return ``visits`` less those with a raw image of the detectors but no ``pfsConfig``, naming them."""
    from pfs.drp.qa.comparison.butlerQueries import visitsWithoutPfsConfig

    unusable = visitsWithoutPfsConfig(butler, visits["pfs_visit_id"], args.inputs, args.detectors)
    if not unusable:
        return visits
    print(f"left out (raw but no pfsConfig in the Butler): {unusable}", flush=True)
    visits = visits[~visits["pfs_visit_id"].isin(unusable)]
    if visits.empty:
        raise SystemExit("no visit with a pfsConfig among the chosen arcs and traces")
    return visits


def notOfCandidate(butler, args, label: str, collection: str, metrics: pd.DataFrame) -> dict[str, str]:
    """Return the detectors of a candidate's reductions that did not read its ``detectorMap_calib``.

    One measured image per detector is asked which calibration its reduction read, from the
    ``calexp``'s provenance: every image of a detector in ``<prefix>/<label>`` was reduced with the
    same inputs. Returns the RUN read instead, by detector.
    """
    from pfs.drp.qa.comparison.butlerQueries import collectionExists, detectorMapUsed, heldDetectorMaps

    if not collectionExists(butler, collection):
        raise SystemExit(f"--candidate {collection}: no such collection in {args.butler}")
    used = {}
    for (arm, spectrograph), rows in metrics.groupby(["arm", "spectrograph"], sort=True):
        visit = int(rows["visit"].min())
        used[f"{arm}{spectrograph}"] = detectorMapUsed(
            butler, visit, str(arm), int(spectrograph), f"{args.prefix}/{label}"
        )
    unknown = [detector for detector, found in used.items() if found is None]
    if unknown:
        print(
            f"{label}: the calexp of {' '.join(unknown)} names no detectorMap_calib; not checked against"
            f" {collection}",
            flush=True,
        )
    return notTheCandidates(used, heldDetectorMaps(butler, collection))


def candidateCommands(
    args, label: str, collection: str, visits: pd.DataFrame, detectors: list[str]
) -> list[tuple[str, list[str]]]:
    """Return the ``reduce`` then ``measure`` ``pipetask`` commands for one candidate.

    The candidate's collection goes first in the inputs so its ``detectorMap_calib`` is the one
    used. The reduce phase runs ``reduceExposure`` with drpActor's arc configuration; the measure
    phase runs ``dmLineResiduals`` alone (its report reads only ``dmLineResidualMetrics``) on the
    reductions, which it finds in the output chain.
    """
    inputs = ([collection] if collection else []) + list(args.inputs)
    where = " OR ".join(f"(arm = '{d[0]}' AND spectrograph = {d[1:]})" for d in detectors)
    visitList = ", ".join(str(int(v)) for v in sorted(visits["pfs_visit_id"]))
    output = f"{args.prefix}/{label}"
    data = f"instrument = 'PFS' AND ({where}) AND visit IN ({visitList})"

    def base(subset: str, rebase: bool) -> list[str]:
        command = ["pipetask", "--long-log", "--log-level", "pfs=INFO", "run", "-j", str(args.jobs)]
        command += ["-b", args.butler, "-p", subset, "-i", ",".join(inputs), "-o", output]
        if rebase:
            command += ["--rebase"]
        return command

    reduce = base(f"{REDUCE_PIPELINE}#{','.join(REDUCE_LABELS)}", rebase=False)
    for key, value in drpActorConfig("scienceArc").items():
        reduce += ["-c", f"{key}={value}"]
    reduce += ["-d", data]
    # The reduce phase makes the output chain; the measure phase rebases onto it to read the reductions.
    measure = [*base(f"{MEASURE_PIPELINE}#dmLineResiduals", rebase=True), "-d", data]
    return [("reduce", reduce), ("measure", measure)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--period", required=True)
    parser.add_argument("--runs", default=None)
    parser.add_argument(
        "--visits",
        type=int,
        nargs=2,
        action="append",
        metavar=("FIRST", "LAST"),
        help="a visit range whose arcs and traces to reduce, in place of the calibration set and the daily"
        " arcs and traces; repeat it for several",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        metavar="COLLECTION",
        help="the candidate calibration's collection: it goes first in the inputs. One per --prefix",
    )
    parser.add_argument(
        "--no-in-force",
        dest="in_force",
        action="store_false",
        help="leave out the calibration in force (the inputs as they are): the candidate is measured alone",
    )
    parser.add_argument("--detectors", nargs="+", required=True, help="e.g. b1 r2")
    parser.add_argument("--butler", default="/work/datastore")
    parser.add_argument("--opdb-host", default="pfsa-db", help="opdb host, for the visit listing")
    parser.add_argument("--opdb-port", type=int, default=5432, help="opdb port")
    parser.add_argument("--opdb-dbname", default="opdb", help="opdb database name")
    parser.add_argument(
        "--inputs", nargs="+", default=["PFS/defaults"], help="the inputs after the candidate"
    )
    parser.add_argument(
        "--prefix", required=True, help="output collections go to <prefix>/candidate and <prefix>/inForce"
    )
    parser.add_argument(
        "--work-dir", default="~/.cache/drp_qa/validate", help="run: where the pipetask logs go"
    )
    parser.add_argument("-j", "--jobs", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("-o", "--output", default=None, help="report: the Markdown file")
    parser.add_argument(
        "--previous",
        default=None,
        help="report: a collection with the previous run's detectorMap_calib, for the slit-offset change",
    )
    args = parser.parse_args(argv)

    from lsst.daf.butler import Butler

    cands = candidates(args.candidate, args.in_force)  # before anything is read: a mistake stops here
    butler = Butler(args.butler, writeable=False)
    visits = dropWithoutPfsConfig(butler, args, chooseVisits(args))
    shown = {
        label: f"`{coll}`" if coll else "the inputs as they are: " + ", ".join(f"`{i}`" for i in args.inputs)
        for label, coll in cands.items()
    }
    print(
        f"{len(visits)} visits {int(visits['pfs_visit_id'].min())}–{int(visits['pfs_visit_id'].max())}, "
        f"detectors {', '.join(args.detectors)}, candidates {', '.join(cands)}",
        flush=True,
    )
    if args.command == "run":
        failed = []
        for label, collection in cands.items():
            for phase, command in candidateCommands(args, label, collection, visits, args.detectors):
                print(f"\n# {label} ({phase})\n{shlex.join(command)}", flush=True)
                if args.dry_run:
                    continue
                workDir = Path(args.work_dir).expanduser()
                workDir.mkdir(parents=True, exist_ok=True)
                log = (
                    workDir
                    / f"validate-{args.period}-{label}-{phase}-{datetime.datetime.now():%Y%m%dT%H%M%S}.log"
                )
                print(f"running {label} ({phase}); log: {log}", flush=True)
                with log.open("w") as stream:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                print(f"{label} ({phase}): exit {result.returncode}", flush=True)
                if result.returncode:
                    failed.append(f"{label} ({phase})")
                    break  # a candidate whose reduction failed is not measured
        if failed:
            print(f"failed: {', '.join(failed)}", file=sys.stderr, flush=True)
            return 1
        return 0

    if not args.output:
        raise SystemExit("report needs -o")
    from pfs.drp.qa.metrics.readers import readMetrics

    metrics = {}
    for label in cands:
        metrics[label] = readMetrics(
            butler,
            [int(v) for v in visits["pfs_visit_id"]],
            datasetType="dmLineResidualMetrics",
            collections=[f"{args.prefix}/{label}"],
            progress=True,
        )
    detectors = set(args.detectors)
    chosenVisits = {int(v) for v in visits["pfs_visit_id"]}
    for label in metrics:
        m = metrics[label]
        m = m[(m["arm"].astype(str) + m["spectrograph"].astype(str)).isin(detectors)]
        metrics[label] = m[m["visit"].astype(int).isin(chosenVisits)]
    theSet = setVisits(visits[visits["inSet"]])
    table = compareCalibrations(metrics, theSet["visit"])
    out = Path(args.output)
    warnings = ""
    for label, collection in cands.items():
        elsewhere = notOfCandidate(butler, args, label, collection, metrics[label]) if collection else {}
        if elsewhere:
            listed = ", ".join(f"{detector} (`{run}`)" for detector, run in elsewhere.items())
            print(
                f"WARNING: {label}: not reduced with the detectorMap_calib of {collection}: {listed}",
                flush=True,
            )
            warnings += (
                f"\n\n**Reduce again: {' '.join(elsewhere)} of {label} were not reduced with the"
                f" `detectorMap_calib` of `{collection}`**; they read {listed}."
            )
    figures = {}
    import matplotlib

    matplotlib.use("Agg")
    from pfs.drp.qa.plotting.calibInputs import plotCalibrationComparison

    for det in args.detectors:
        sub = table[table["detector"] == det]
        if sub.empty:
            continue
        path = out.with_name(f"{out.stem}-{det}.png")
        plotCalibrationComparison(sub, det).savefig(path, dpi=130, bbox_inches="tight")
        figures[det] = path.name
    note = (
        f"Visits: {int(visits['pfs_visit_id'].min())}–{int(visits['pfs_visit_id'].max())}, "
        f"{len(theSet)} in the set and {len(visits) - len(theSet)} nightly arcs and traces after it."
    )
    note += warnings
    report = buildValidationReport(
        table, f"{args.period} {', '.join(args.detectors)}: candidate calibrations", shown, figures, note
    )

    # Slit-offset health of each candidate's detectorMap_calib, and the change from the previous run.
    from pfs.drp.qa.comparison.butlerQueries import readSlitOffsets
    from pfs.drp.qa.metrics.slitOffsets import crossArmConfirmed

    previousConfirmed = None
    if args.previous:
        previousConfirmed = crossArmConfirmed(slitOffsetHealth(readSlitOffsets(butler, args.previous)))
    # A candidate's output collection holds its inputs too, with every run's calibrations: the one its
    # reductions read is the one in force for a visit of theirs, the candidate's own where it holds one.
    # The last visit measured, which the Butler knows: the last one listed may not be ingested.
    for label in cands:
        measured = metrics[label]["visit"]
        offsets = (
            readSlitOffsets(butler, f"{args.prefix}/{label}", visit=int(measured.max()))
            if len(measured)
            else pd.DataFrame()
        )
        flagged = slitOffsetHealth(offsets) if not offsets.empty else offsets
        if flagged.empty:
            print(
                f"{label}: no detectorMap_calib found for its last measured visit; no slit offsets",
                flush=True,
            )
            continue
        flagged.to_parquet(out.with_name(f"{out.stem}-{label}.slitoffsets.parquet"))
        heading = f" ({label})" if len(cands) > 1 else ""
        section = buildSlitOffsetSection(
            crossArmConfirmed(flagged), previousConfirmed, previousLabel=f"`{args.previous}`"
        )
        report += "\n" + section.replace("## Slit offsets", f"## Slit offsets{heading}", 1)

    out.write_text(report)
    table.to_csv(out.with_suffix(".csv"), index=False)
    print(f"wrote {out}", flush=True)
    return 0
