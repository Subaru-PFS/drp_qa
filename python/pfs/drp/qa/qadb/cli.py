"""The ``drpQa.py`` subcommands that work on qadb: ``load``, ``normalValues``, ``judge`` and ``markFailed``.

``load`` reads a Butler, so it needs the LSST stack; it is imported only when
``load`` runs. ``normalValues`` and ``judge`` read and write qadb alone.
"""

import argparse
import getpass
from collections.abc import Sequence

from pfs.drp.qa.utils.cliOptions import addArms, addButler, addOpdb, addQadb, addVisitRange

__all__ = ["EXIT_REFUSED", "judgeMain", "loadMain", "markReduceFailedMain", "valuesMain"]

#: ``normalValues``: exit status when a candidate was refused, so the values in force stayed for it.
EXIT_REFUSED = 1


def say(line: str) -> None:
    """Print a line, flushed: the caller may be streaming the output into a log."""
    print(line, flush=True)


def _qadb(args: argparse.Namespace):
    from pfs.utils.database.qadb import QaDB

    return QaDB(host=args.qadb_host, port=args.qadb_port, user=args.qadb_user, dbname=args.qadb_dbname)


def _opdb(args: argparse.Namespace):
    from pfs.utils.database.opdb import OpDB

    return OpDB(host=args.opdb_host, port=args.opdb_port, dbname=args.opdb_dbname, user=args.opdb_user)


def loadMain(argv: Sequence[str] | None = None) -> int:
    """Copy a collection's QA numbers from the Butler to qadb, and judge them.

    The tables ``imageQualityQa`` and ``dmLineResiduals`` wrote for the visits go
    to ``image_quality_qa``, ``image_quality_qa_species``, ``dm_line_residual_qa``
    and ``dm_line_residual_qa_metric``, keyed by the collection and Butler RUN
    (``data_processing_pipe2d``), the visit and the camera; a twilight sequence
    that is complete is measured into ``twilight_qa``; and each image's verdict
    goes to ``qa_gate``. Loading is idempotent: run it again after a load that
    stopped, or when more of a sequence has been reduced.
    """
    from pfs.drp.qa.qadb.loader import MODES

    parser = argparse.ArgumentParser(
        allow_abbrev=False, description="Load QA numbers from a Butler collection into qadb and judge them."
    )
    addButler(parser)
    parser.add_argument("-c", "--collection", required=True, help="collection the QA tasks wrote to")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--visits", type=int, nargs="+", metavar="VISIT", help="the visits to load")
    addVisitRange(which, "a visit range to load")
    addQadb(parser)
    addOpdb(
        parser,
        host=None,
        use="the opdb's host: visit descriptions are copied from it, and a twilight visit's sequence is "
        "found in it; without it no twilight is judged",
    )
    parser.add_argument(
        "--mode", choices=MODES, default="backfill", help="recorded in qa_gate.mode (default backfill)"
    )
    parser.add_argument(
        "--no-pipeline-versions",
        action="store_true",
        help="don't read the reducing pipeline's versions from the pfsArm headers (one read per image)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="write parquet files to -o instead: no database is written to"
    )
    parser.add_argument("-o", "--output", metavar="DIR", default=None, help="--dry-run: the directory")
    parser.add_argument(
        "--ag-conditions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="log the AG seeing/transparency that would be written (shadow of obsCondition); needs --opdb-host",
    )
    args = parser.parse_args(argv)
    if args.dry_run != (args.output is not None):
        parser.error("--dry-run and -o/--output go together: a dry run writes its parquet files there")

    from lsst.daf.butler import Butler

    from pfs.drp.qa.qadb.loader import collectionExists, loadCollection

    butler = Butler(args.butler, writeable=False)
    if not collectionExists(butler, args.collection):
        raise SystemExit(f"No collection {args.collection!r} in {args.butler}")
    qadb = opdb = None
    if not args.dry_run:
        qadb = _qadb(args)
    if args.opdb_host:
        opdb = _opdb(args)
    counts = loadCollection(
        butler,
        qadb,
        args.collection,
        visits=args.visits,
        visitRange=args.visit_range,
        opdb=opdb,
        mode=args.mode,
        pipelineVersions=not args.no_pipeline_versions,
        agConditions=args.ag_conditions,
        dryRun=args.output,
        log=say,
    )
    for table, count in counts.items():
        say(f"{table}: {count}")
    return 0


def valuesMain(argv: Sequence[str] | None = None) -> int:
    """Make a run's normal values from its calibration frames, compare them, and store those accepted.

    Without ``--accept`` it only prints each candidate beside the value in force,
    with its shift. With ``--accept NAME`` the values are stored, valid from the
    visit after the calibration frames, and every frame from there on is judged
    again. A value shifted beyond its check's FAIL is refused, and the value in
    force stays, unless ``--reason`` says why it is accepted.
    """
    parser = argparse.ArgumentParser(
        allow_abbrev=False, description="Make, compare and accept a collection's normal values, from qadb."
    )
    parser.add_argument(
        "-c", "--collection", required=True, help="collection the QA tasks wrote to, as loaded"
    )
    addVisitRange(
        parser,
        "the calibration frames: the visits the run's calibrations are built from",
        repeat=True,
        required=True,
    )
    parser.add_argument(
        "--valid-from", type=int, help="first visit the values judge (default: after the calibration frames)"
    )
    addArms(parser, "only these arms, e.g. b r n or m, for one camera group's calibration set")
    parser.add_argument(
        "--accept",
        nargs="?",
        const=getpass.getuser(),
        metavar="NAME",
        help="store the values, accepted by NAME (default: the user running this)",
    )
    parser.add_argument("--reason", default="", help="why values shifted beyond FAIL are accepted")
    parser.add_argument("--all", action="store_true", help="list every value, not only those that moved")
    addQadb(parser)
    args = parser.parse_args(argv)

    from pfs.drp.qa.metrics.normalValues import formatComparison
    from pfs.drp.qa.qadb.judge import makeValues

    compared, stored, refused = makeValues(
        _qadb(args),
        args.collection,
        args.visit_range,
        validFrom=args.valid_from,
        arms=args.arms,
        store=args.accept is not None,
        acceptedBy=args.accept or "",
        reason=args.reason,
        log=say,
    )
    say(formatComparison(compared, onlyShifted=not args.all))
    failed = refused[refused["status"] == "FAIL"]
    tooFew = refused[refused["status"] == "TOO_FEW"]
    if len(tooFew):
        say(
            f"{len(tooFew)} values rest on too few frames and are left out; the values in force stay for them"
        )
    if len(failed):
        say(f"{len(failed)} values are shifted beyond FAIL and refused; give --reason to accept them")
    if args.accept is None:
        say(f"nothing stored: {len(stored)} values would be, with --accept")
    else:
        say(f"{len(stored)} values stored, accepted by {args.accept}")
    return EXIT_REFUSED if len(failed) else 0


def judgeMain(argv: Sequence[str] | None = None) -> int:
    """Judge again the numbers qadb holds for a visit range, with the limits and normal values as they are now."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False, description="Judge stored QA numbers again, from qadb."
    )
    parser.add_argument(
        "-c", "--collection", required=True, help="collection the QA tasks wrote to, as loaded"
    )
    addVisitRange(parser, "the visit range to judge", required=True)
    parser.add_argument("--dry-run", action="store_true", help="judge and count, and write nothing")
    addQadb(parser)
    args = parser.parse_args(argv)

    from pfs.drp.qa.qadb.judge import judgeStored

    judgeStored(_qadb(args), args.collection, *args.visit_range, dryRun=args.dry_run, log=say)
    return 0


def markReduceFailedMain(argv: Sequence[str] | None = None) -> int:
    """Record a visit's reduceExposure failure in qadb, so the dashboard shows REDUCE FAILED, not Awaiting.

    When reduceExposure fails, the detectors it did not reduce get no verdict and read as
    AWAITING / NO RESULT on the dashboard. This writes a ``REDUCE FAILED`` ``qa_gate`` verdict for
    each detector the visit exposed (read from the opdb), under the actor's collection and a RUN of
    its own, so the dashboard reads the failure as a verdict. The qaActor runs it ahead of the visit's
    QA, whose verdicts then replace it on the detectors they judge. Idempotent; no schema change.
    """
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Mark a visit's reduceExposure failure in qadb as a REDUCE FAILED verdict.",
    )
    parser.add_argument(
        "-c", "--collection", required=True, help="the actor's output collection, as the dashboard reads it"
    )
    parser.add_argument(
        "--run", required=True, help="the Butler RUN for the failed attempt (data_processing_pipe2d.run_name)"
    )
    parser.add_argument("--visit", type=int, required=True, help="the visit whose reduceExposure failed")
    parser.add_argument("--return-code", type=int, default=None, help="the reduceExposure returnCode")
    parser.add_argument("--status", default="", help="the reduceExposure status string (e.g. FAILED)")
    addQadb(parser)
    addOpdb(parser, use="the opdb's host: the visit's exposed cameras are read from it", required=True)
    args = parser.parse_args(argv)

    from pfs.drp.qa.qadb.reduceFailed import markReduceFailed

    written = markReduceFailed(
        _qadb(args),
        _opdb(args),
        args.collection,
        args.run,
        args.visit,
        returnCode=args.return_code,
        status=args.status,
        log=say,
    )
    if written == 0:
        say(f"visit {args.visit}: nothing marked")
    return 0
