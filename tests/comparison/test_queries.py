"""Tests for `pfs.drp.qa.comparison.queries`, against a fake opdb."""

import datetime

import pandas as pd
import pytest

from pfs.drp.qa.comparison import queries
from pfs.drp.qa.comparison.queries import LISTING_COLUMNS, proposalCategory


@pytest.mark.parametrize(
    "proposalId, category",
    [
        ("S25B-EN16", "EN"),
        ("S25A-123QF", "QF"),
        ("S25B-045QN", "QN"),
        ("S26A-OT02", "OT"),
        ("S25A-UH018-A", "UH"),
        ("S25B-TE007", "TE"),
        ("N/A", "none"),
        ("", "none"),
        (None, "none"),
        ("S25A-123", "uncoded"),  # semester and number only: a science program (S26B-047 in Run31)
        ("engineering", "other"),
    ],
)
def testProposalCategory(proposalId, category):
    assert proposalCategory(proposalId) == category


def testListingBindsTheInterval(FakeOpDB):
    answer = pd.DataFrame(
        {
            "pfs_visit_id": [141578, 141577],
            "time_exp_start": ["2026-05-04 22:10:47", "2026-05-04 22:08:25"],
            "iic_sequence_id": [61288, None],
            "pfs_design_id": [1, 1],
        }
    )
    opdb = FakeOpDB({"FROM pfs_visit": answer})
    start, end = datetime.datetime(2026, 5, 4, 12), datetime.datetime(2026, 5, 5, 12)
    result = queries.readVisitListing(opdb, start, end)

    call = opdb.calls[0]
    assert call.params == {"start": start, "end": end}
    assert ":start" in call.sql and ":end" in call.sql
    assert str(start) not in call.sql  # bound, not formatted in
    assert list(result.columns) == list(LISTING_COLUMNS)
    assert list(result["pfs_visit_id"]) == [141577, 141578]
    assert result["iic_sequence_id"].isna().tolist() == [True, False]  # a visit outside any sequence is kept
    assert pd.api.types.is_datetime64_any_dtype(result["time_exp_start"])


def testNotesFromVisitsAndSequences(FakeOpDB):
    visitNotes = pd.DataFrame(
        {
            "pfs_visit_id": [141581, 141590],
            "camera": [None, "b2"],
            "data_flag": [None, 1],
            "note": ["SM4 is missing", "ghost"],
            "source": ["obslog", "sps_annotation"],
        }
    )
    sequenceNotes = pd.DataFrame({"iic_sequence_id": [61294], "note": ["Dont use"]})
    opdb = FakeOpDB({"obslog_visit_set_note": sequenceNotes, "obslog_visit_note": visitNotes})
    notes = queries.readNotes(opdb, [141590, 141581, 141581], [61294])

    assert opdb.calls[0].params == {"visits": [141581, 141590]}
    assert opdb.calls[1].params == {"sequences": [61294]}
    assert list(notes["source"]) == ["obslog", "sps_annotation", "obslog_sequence"]
    assert notes["iic_sequence_id"].isna().tolist() == [True, True, False]


def testVisitTimesByVisit(FakeOpDB):
    answer = pd.DataFrame(
        {
            "pfs_visit_id": [141578, 141577],
            "time_exp_start": ["2026-05-04 22:10:47", "2026-05-04 22:08:25"],
            "iic_sequence_id": [61288, None],
        }
    )
    opdb = FakeOpDB({"FROM sps_exposure": answer})
    times = queries.readVisitTimes(opdb, [141578, 141577, 141578])

    assert opdb.calls[0].params == {"visits": [141577, 141578]}
    assert ":visits" in opdb.calls[0].sql and "141577" not in opdb.calls[0].sql
    assert list(times["pfs_visit_id"]) == [141577, 141578]
    assert times["iic_sequence_id"].tolist()[1] == 61288 and times["iic_sequence_id"].isna().tolist()[0]
    assert pd.api.types.is_datetime64_any_dtype(times["time_exp_start"])


def testNothingToReadMakesNoQuery(FakeOpDB):
    opdb = FakeOpDB({})
    assert queries.readVisitTimes(opdb, []).empty
    assert queries.readNotes(opdb, [], []).empty
    assert queries.readTelStatus(opdb, []).empty
    assert queries.readDesignCategories(opdb, []).empty
    assert queries.readDesignNames(opdb, []).empty
    assert opdb.calls == []


def testDesignCategoriesDropProposalIds(FakeOpDB):
    proposals = pd.DataFrame(
        {
            "pfs_design_id": [7, 7, 7, 8],
            "proposal_id": ["S25B-EN16", "S25B-EN17", "N/A", "S25A-123QF"],
            "n_fibers": [100, 20, 5, 400],
        }
    )
    opdb = FakeOpDB({"pfs_design_fiber": proposals})
    categories = queries.readDesignCategories(opdb, [8, 7])

    assert "target_type = 1" in opdb.calls[0].sql  # science fibers only
    assert opdb.calls[0].params == {"designs": [7, 8]}
    assert list(categories.columns) == ["pfs_design_id", "category", "n_fibers"]
    assert categories.to_dict("records") == [
        {"pfs_design_id": 7, "category": "EN", "n_fibers": 120},
        {"pfs_design_id": 7, "category": "none", "n_fibers": 5},
        {"pfs_design_id": 8, "category": "QF", "n_fibers": 400},
    ]


def testDesignNamesKeepsOnlyHomeAndShaka(FakeOpDB):
    names = pd.DataFrame(
        {
            "pfs_design_id": [20, 21, 22],
            "design_name": ["cobraHome-MOD4_group2", "cobraHome-MOD32_group1", "cobraHome"],
        }
    )
    opdb = FakeOpDB({"design_name": names})
    # 30 is a science field; the opdb filters it out, so its name never reaches the package.
    result = queries.readDesignNames(opdb, [30, 20, 21, 22])
    sql = opdb.calls[0].sql
    assert "~*" in sql and "group" in sql and "= 'cobraHome'" in sql  # the proprietary guard runs in the opdb
    assert opdb.calls[0].params == {"designs": [20, 21, 22, 30]}
    assert list(result.columns) == ["pfs_design_id", "design_name"]
    assert result["pfs_design_id"].tolist() == [20, 21, 22]
    assert result["design_name"].tolist() == ["cobraHome-MOD4_group2", "cobraHome-MOD32_group1", "cobraHome"]


def testSequenceOfVisitBindsTheVisit(FakeOpDB):
    answer = pd.DataFrame(
        {
            "pfs_visit_id": [150842, 150840, 150841],
            "iic_sequence_id": 69251,
            "sequence_type": "scienceObject",
            "sequence_name": "Twilight sky",
            "finished_at": ["2026-09-16 05:40:51"] * 3,
            "sequence_status": "complete",
        }
    )
    opdb = FakeOpDB({r"FROM visit_set AS given": answer})
    sequence = queries.readSequenceOfVisit(opdb, 150841)
    assert opdb.calls[0].params == {"visit": 150841}
    assert list(sequence.columns) == list(queries.SEQUENCE_COLUMNS)
    assert sequence["pfs_visit_id"].tolist() == [150840, 150841, 150842]
    assert pd.api.types.is_datetime64_any_dtype(sequence["finished_at"])


def testSequenceStillRunningHasNoFinish(FakeOpDB):
    answer = pd.DataFrame(
        {
            "pfs_visit_id": [150840],
            "iic_sequence_id": 69251,
            "sequence_type": "scienceObject",
            "sequence_name": "Twilight sky",
            "finished_at": [None],
            "sequence_status": [None],
        }
    )
    sequence = queries.readSequenceOfVisit(FakeOpDB({r"FROM visit_set AS given": answer}), 150840)
    assert sequence["finished_at"].isna().all()


def testVisitCamerasByRange(FakeOpDB):
    answer = pd.DataFrame({"visit": [141578, 141577, 141577], "camera": ["b1", "r1", "b1"]})
    opdb = FakeOpDB({r"SELECT DISTINCT sps_exposure.pfs_visit_id": answer})
    cameras = queries.readVisitCameras(opdb, 141577, 141578)

    assert opdb.calls[0].params == {"first": 141577, "last": 141578}
    assert ":first" in opdb.calls[0].sql and "141577" not in opdb.calls[0].sql
    assert cameras.to_dict("records") == [
        {"visit": 141577, "camera": "b1"},
        {"visit": 141577, "camera": "r1"},
        {"visit": 141578, "camera": "b1"},
    ]
