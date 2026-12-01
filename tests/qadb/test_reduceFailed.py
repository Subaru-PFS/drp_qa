"""``markReduceFailed`` writes a REDUCE FAILED ``qa_gate`` verdict per exposed detector, no schema change."""

from datetime import datetime

import pandas as pd

from pfs.drp.qa.qadb.reader import readGate
from pfs.drp.qa.qadb.reduceFailed import REDUCE_FAILED_STATUS, markReduceFailed
from pfs.drp.qa.qadb.tables import QA_GATE, gateRows
from pfs.drp.qa.qadb.writer import processingId, upsert


class FakeOpDB:
    """Answer ``readVisitCameras`` from a cameras table and ``ensureVisits`` from a visits table."""

    def __init__(self, cameras: pd.DataFrame, visits: pd.DataFrame | None = None):
        self.cameras = cameras
        self.visits = visits

    def query_dataframe(self, sql, /, *, params=None, conn=None):
        if "sps_exposure" in sql:  # readVisitCameras
            inRange = (self.cameras["visit"] >= params["first"]) & (self.cameras["visit"] <= params["last"])
            return self.cameras[inRange].reset_index(drop=True)
        assert "FROM pfs_visit" in sql, sql  # ensureVisits
        if self.visits is None:
            return pd.DataFrame(
                columns=["pfs_visit_id", "pfs_visit_description", "pfs_design_id", "issued_at"]
            )
        return self.visits[self.visits["pfs_visit_id"].isin(params["visits"])].reset_index(drop=True)


def _cameras(visit: int, names) -> pd.DataFrame:
    return pd.DataFrame({"visit": [visit] * len(names), "camera": list(names)})


def testMarksEachExposedDetector(qadb):
    opdb = FakeOpDB(_cameras(1000, ["b1", "n1", "r1"]))
    written = markReduceFailed(qadb, opdb, "u/test/qa", "run/1000", 1000, returnCode=1, status="FAILED")
    assert written == 3
    rows = qadb.query_dataframe(
        "SELECT camera_name, qa_status, qa_decided_by, qa_reason, mode FROM qa_gate ORDER BY camera_name"
    )
    assert rows["camera_name"].tolist() == ["b1", "n1", "r1"]
    assert set(rows["qa_status"]) == {REDUCE_FAILED_STATUS}
    assert set(rows["qa_decided_by"]) == {"reduceExposure"}
    assert rows["qa_reason"].iloc[0] == "reduceExposure failed (returnCode 1: FAILED)"
    assert set(rows["mode"]) == {"realtime"}
    # The data_processing_pipe2d row (for the FK) and the pfs_visit row were made.
    assert qadb.query_scalar("SELECT count(*) FROM data_processing_pipe2d WHERE run_name = 'run/1000'") == 1
    assert qadb.query_scalar("SELECT count(*) FROM pfs_visit WHERE pfs_visit_id = 1000") == 1
    # Negative control: the marker is its own status, NOT a QA FAIL, so the dashboard tells them apart.
    assert REDUCE_FAILED_STATUS != "FAIL"
    assert qadb.query_scalar("SELECT count(*) FROM qa_gate WHERE qa_status = 'FAIL'") == 0


def testIdempotentReplacesNotDuplicates(qadb):
    opdb = FakeOpDB(_cameras(1000, ["b1", "r1"]))
    assert markReduceFailed(qadb, opdb, "u/test/qa", "run/1000", 1000, returnCode=1, status="FAILED") == 2
    assert markReduceFailed(qadb, opdb, "u/test/qa", "run/1000", 1000, returnCode=1, status="FAILED") == 2
    assert qadb.query_scalar("SELECT count(*) FROM qa_gate") == 2  # replaced, not doubled


def testNoExposedCameraMarksNothing(qadb):
    opdb = FakeOpDB(_cameras(1000, []))
    assert markReduceFailed(qadb, opdb, "u/test/qa", "run/1000", 1000, returnCode=1, status="FAILED") == 0
    assert qadb.query_scalar("SELECT count(*) FROM qa_gate") == 0


def testReasonWithoutAReturnCode(qadb):
    markReduceFailed(qadb, FakeOpDB(_cameras(5, ["b1"])), "u/test/qa", "run/5", 5)
    assert qadb.query_scalar("SELECT qa_reason FROM qa_gate") == "reduceExposure failed"


def testReasonKeepsTheStatusWithoutAReturnCode(qadb):
    # A status given without a returnCode (the CLI permits it) must not be dropped.
    markReduceFailed(qadb, FakeOpDB(_cameras(6, ["b1"])), "u/test/qa", "run/6", 6, status="FAILED")
    assert qadb.query_scalar("SELECT qa_reason FROM qa_gate") == "reduceExposure failed (FAILED)"


def testVisitDescriptionCopiedFromOpdbWhenKnown(qadb):
    visits = pd.DataFrame(
        {
            "pfs_visit_id": [7],
            "pfs_visit_description": ["Science"],
            "pfs_design_id": [0x1234],
            "issued_at": pd.to_datetime(["2026-11-24 04:26"]),
        }
    )
    markReduceFailed(qadb, FakeOpDB(_cameras(7, ["b1"]), visits), "u/test/qa", "run/7", 7, returnCode=1)
    assert (
        qadb.query_scalar("SELECT pfs_visit_description FROM pfs_visit WHERE pfs_visit_id = 7") == "Science"
    )


def _judge(qadb, run: str, visit: int, camera: str, status: str) -> None:
    """Write one detector's gate verdict under ``run``, as a load of the visit's QA does."""
    verdicts = pd.DataFrame(
        {
            "visit": [visit],
            "arm": [camera[0]],
            "spectrograph": [int(camera[1:])],
            "frameType": [None],
            "qaStatus": [status],
            "qaDecidedBy": ["lineResiduals"],
            "qaReason": [""],
        }
    )
    pid = processingId(qadb, "u/test/qa", run, None)
    rows = gateRows(verdicts, pid, mode="realtime", decidedAt=datetime(2026, 11, 25, 2, 15))
    upsert(qadb, "qa_gate", rows, list(QA_GATE[:3]))


def testVerdictLoadedAfterTheMarkerReplacesItPerDetector(qadb):
    # The qaActor marks a failed visit, then runs its QA and loads it: the load's processing is the later
    # one, so the detectors it judges read as judged and the rest keep the marker.
    opdb = FakeOpDB(_cameras(1000, ["b1", "n1", "r1"]))
    markReduceFailed(qadb, opdb, "u/test/qa", "run/marker", 1000, returnCode=1, status="FAILED")
    _judge(qadb, "run/qa", 1000, "b1", "PASS")
    gate = readGate(qadb, "u/test/qa", 1000, 1000).set_index("arm")["qaStatus"]
    assert gate.to_dict() == {"b": "PASS", "n": REDUCE_FAILED_STATUS, "r": REDUCE_FAILED_STATUS}
    # Negative control: the order decides, not the status. A marker written after the load hides the
    # verdict, which is why the actor marks first.
    markReduceFailed(qadb, opdb, "u/test/qa", "run/marker-after", 1000, returnCode=1, status="FAILED")
    after = readGate(qadb, "u/test/qa", 1000, 1000).set_index("arm")["qaStatus"]
    assert after["b"] == REDUCE_FAILED_STATUS
    assert not (after == gate).all()


def testMarkerAndLoadUnderOneRunNameShareAProcessing(qadb):
    # The actor names both RUNs by the second: when they coincide the load replaces the marker's row.
    opdb = FakeOpDB(_cameras(1000, ["b1", "r1"]))
    markReduceFailed(qadb, opdb, "u/test/qa", "run/same", 1000, returnCode=1, status="FAILED")
    _judge(qadb, "run/same", 1000, "b1", "PASS")
    # Counted in the test's collection: a scratch copy of qadb holds the real processings too.
    processings = "SELECT count(*) FROM data_processing_pipe2d WHERE collection_name = 'u/test/qa'"
    assert qadb.query_scalar(processings) == 1
    gate = readGate(qadb, "u/test/qa", 1000, 1000).set_index("arm")["qaStatus"]
    assert gate.to_dict() == {"b": "PASS", "r": REDUCE_FAILED_STATUS}
    # Negative control: the marked row was replaced, not kept beside the verdict.
    assert qadb.query_scalar("SELECT count(*) FROM qa_gate") == 2
