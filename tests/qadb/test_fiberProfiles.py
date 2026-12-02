"""Tests for the ``fiberProfiles`` calibration's numbers in qadb: shaped, loaded and read back.

``fiberProfilesQa`` stores, on each quartz, the detector metrics of the calibration in force and one row per
fiber of it. The metrics are loaded per image; the fibers once per calibration, whatever the number of
quartzes that measured it.
"""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from pfs.drp.qa.metrics.fiberProfiles import FIBER_TABLE_COLUMNS, METRIC_COLUMNS
from pfs.drp.qa.qadb.judge import judgeStored, makeValues, storedNumbers
from pfs.drp.qa.qadb.loader import PROFILE_FIBER_TABLE, PROFILE_FIBERS, calibrationFibers, loadCollection
from pfs.drp.qa.qadb.reader import PROCESSING_ID, readFiberProfiles, readProfileFibers
from pfs.drp.qa.qadb.tables import (
    FIBER_PROFILES,
    KEYS,
    PROFILE_FIBER,
    PROFILE_FIBER_COLUMNS,
    PROFILE_FIBER_KEYS,
    profileFiberFrame,
    profileFiberRows,
)

COLLECTION = "u/test/qa"
OTHER = "u/test/redo"
RUN = "u/test/qa/20261026T000000Z"
NEWER_RUN = "u/test/qa/20261027T000000Z"
NOW = datetime(2026, 10, 26, 12, 0, 0)
VISITS = [133025, 133040]
IMAGE = ["visit", "arm", "spectrograph"]
PACKAGES = {"packages": {"drp_qa": "w.2026.44", "drp_stella": "w.2026.41"}}

#: The calibration every image of the fixtures measured, and another built later.
CALIB_RUN = "PFS/calib/run30/fiberProfiles"
REBUILT_RUN = "PFS/calib/run31/fiberProfiles"
VISIT0, REBUILT_VISIT0 = 149068, 153013

#: Fibers per detector in the tests' calibrations, and the one that is a copy of its neighbors.
FIBERS = (2206, 2207, 2208, 2209, 2210)
COPY = 2208

#: The detector metrics the tests' tables hold.
METRICS = {
    "nProfiles": 5.0,
    "nReplaced": 1.0,
    "medProfileFwhm": 3.05,
    "medWingFrac": 0.012,
    "maxWingExcess": 0.004,
}


def metricRows(
    images: pd.DataFrame, calibVisit0: int = VISIT0, calibRun: str = CALIB_RUN, **values
) -> pd.DataFrame:
    """Return ``fiberProfilesQaMetrics`` for some images, all of one calibration."""
    rows = [
        {
            **image._asdict(),
            "calibVisit0": calibVisit0,
            "calibRun": calibRun,
            "metric": metric,
            "value": value,
        }
        for image in images[IMAGE].drop_duplicates().itertuples(index=False)
        for metric, value in {**METRICS, **values}.items()
    ]
    return pd.DataFrame(rows).astype(METRIC_COLUMNS)


def fiberRows(
    images: pd.DataFrame, calibVisit0: int = VISIT0, calibRun: str = CALIB_RUN, excess: float = 0.004
) -> pd.DataFrame:
    """Return ``fiberProfilesQaFibers`` for some images: five fibers each, one of them a copy."""
    rows = []
    for image in images[IMAGE].drop_duplicates().itertuples(index=False):
        for fiberId in FIBERS:
            rows.append(
                {
                    **image._asdict(),
                    "calibVisit0": calibVisit0,
                    "calibObsDate": "2026-09-14T14:47:22.686432",
                    "calibRun": calibRun,
                    "fiberId": fiberId,
                    "nSwath": 26,
                    "nMeasured": 26,
                    "fwhm": 3.05,
                    "fwhmRange": 0.4,
                    "centroid": -0.01,
                    "wingFrac": 0.012,
                    "wingMax": 0.05,
                    "minimum": -0.009,
                    "variation": 0.1,
                    "maskedFrac": 0.0,
                    "placeholder": False,
                    "wingExcess": excess if fiberId == 2209 else 0.0,
                    "fwhmExcess": 0.01,
                    "replaced": fiberId == COPY,
                    "donors": "2206 2207 2209" if fiberId == COPY else "",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def tables(fixtures):
    """Return the four-image fixtures (b1 and r1 of two visits) with the calibration's tables for each image."""
    images = fixtures["iqQaMetrics"]
    return {**fixtures, "fiberProfilesQaMetrics": metricRows(images), PROFILE_FIBERS: fiberRows(images)}


def load(butler, qadb, **kwargs):
    kwargs.setdefault("pipelineVersions", False)
    kwargs.setdefault("now", lambda: NOW)
    kwargs.setdefault("visits", VISITS)
    kwargs.setdefault("log", lambda _: None)
    return loadCollection(butler, qadb, COLLECTION, **kwargs)


class TestShapes:
    def testTheSpecsMatchTheSchema(self, ddlColumns):
        assert list(FIBER_PROFILES.qadbColumns) == ddlColumns[FIBER_PROFILES.name]
        assert FIBER_PROFILES.keys == (*KEYS, "metric")
        assert list(PROFILE_FIBER_COLUMNS) == ddlColumns[PROFILE_FIBER_TABLE]
        # Negative control: the per-fiber table is keyed by the collection and the calibration, not by the image.
        assert not set(KEYS[:2]) & set(PROFILE_FIBER_KEYS) and PROFILE_FIBER_KEYS[0] == "collection_name"

    def testEveryColumnTheTaskStoresIsLoaded(self):
        """A column added to the task's per-fiber table must reach the schema, or be left out here by name."""
        assert set(PROFILE_FIBER) == {*FIBER_TABLE_COLUMNS, "calibObsDate"}

    def testFiberRows(self, fixtures):
        fibers = fiberRows(fixtures["iqQaMetrics"].head(1)).assign(run=RUN)
        rows = profileFiberRows(fibers, {RUN: 7}, COLLECTION)
        assert list(rows.columns) == list(PROFILE_FIBER_COLUMNS)
        copy = rows[rows["fiber_id"] == COPY].iloc[0]
        assert copy["collection_name"] == COLLECTION
        assert (copy["camera_name"], copy["calib_visit0"], copy["calib_run"]) == ("b1", VISIT0, CALIB_RUN)
        assert (copy["processing_id"], copy["pfs_visit_id"]) == (7, 133025)
        assert copy["replaced"] is True and copy["donors"] == "2206 2207 2209"
        assert copy["calib_obs_date"] == datetime(2026, 9, 14, 14, 47, 22, 686432)
        assert type(copy["wing_frac"]) is float and type(copy["n_swath"]) is int
        # Negative control: a measured profile is not a copy.
        assert rows.loc[rows["fiber_id"] == 2209, "replaced"].item() is False

    def testAnUnknownCalibrationStillHasAKey(self, fixtures):
        """A calibration read without its first visit or RUN is -1 and empty: neither part of the key is null."""
        fibers = fiberRows(fixtures["iqQaMetrics"].head(1), calibRun="").drop(columns=["calibVisit0"])
        rows = profileFiberRows(fibers, 3, COLLECTION)
        assert set(rows["calib_visit0"]) == {-1} and set(rows["calib_run"]) == {""}
        assert rows[list(PROFILE_FIBER_KEYS)].notna().all().all()

    def testAFiberWithNoMeasurableSwathKeepsItsRow(self, fixtures):
        fibers = fiberRows(fixtures["iqQaMetrics"].head(1))
        fibers.loc[fibers["fiberId"] == 2210, ["fwhm", "wingFrac", "wingExcess"]] = np.nan
        rows = profileFiberRows(fibers, 3, COLLECTION)
        dead = rows[rows["fiber_id"] == 2210].iloc[0]
        assert dead["fwhm"] is None and dead["wing_excess"] is None
        back = profileFiberFrame(rows)
        assert np.isnan(back.loc[back["fiberId"] == 2210, "wingExcess"].item())

    def testACountTheTableLacksStaysMissing(self, fixtures):
        """A null count or flag read back from qadb does not stop the read: the count is missing, the flag false."""
        rows = profileFiberRows(fiberRows(fixtures["iqQaMetrics"].head(1)), 3, COLLECTION)
        rows.loc[rows["fiber_id"] == 2207, ["n_measured", "replaced", "placeholder"]] = None
        back = profileFiberFrame(rows).set_index("fiberId")
        assert pd.isna(back.loc[2207, "nMeasured"]) and back.loc[2206, "nMeasured"] == 26
        assert not back.loc[2207, "replaced"] and not back.loc[2207, "placeholder"]
        # Negative control: the copy is still one.
        assert back.loc[COPY, "replaced"]

    def testRoundTrip(self, fixtures):
        fibers = fiberRows(fixtures["iqQaMetrics"].head(1))
        back = profileFiberFrame(profileFiberRows(fibers, 3, COLLECTION))
        for column in ("arm", "spectrograph", "calibVisit0", "calibRun", "visit", "fiberId", "donors"):
            assert back[column].tolist() == fibers[column].tolist(), column
        for column in ("wingExcess", "fwhm", "wingFrac"):
            assert back[column].dtype == "float64"
            assert back[column].tolist() == fibers[column].tolist(), column
        assert back["replaced"].dtype == bool and back["replaced"].tolist() == fibers["replaced"].tolist()


class TestLoad:
    def testMetricsPerImageAndFibersOncePerCalibration(self, StubButler, tables, qadb):
        counts = load(StubButler(tables, datasets=PACKAGES), qadb)
        # Four images (b1 and r1 of two visits), five metrics each.
        assert counts[FIBER_PROFILES.name] == qadb.count(FIBER_PROFILES.name) == 20
        # Two detectors, one calibration each, five fibers: stored once, though two visits measured them.
        assert counts[PROFILE_FIBER_TABLE] == qadb.count(PROFILE_FIBER_TABLE) == 10
        stored = qadb.query_dataframe(f"SELECT * FROM {PROFILE_FIBER_TABLE} ORDER BY camera_name, fiber_id")
        assert sorted(set(stored["camera_name"])) == ["b1", "r1"]
        assert set(stored["calib_visit0"]) == {VISIT0} and set(stored["calib_run"]) == {CALIB_RUN}
        # The rows are those of the first image of the calibration.
        assert set(stored["pfs_visit_id"]) == {133025}
        # Negative control: per image there would be twice as many.
        assert len(tables[PROFILE_FIBERS]) == 20

    def testTheFibersAreReadForOneImagePerCalibration(self, StubButler, tables, qadb):
        butler = StubButler(tables, datasets=PACKAGES)
        read = []
        get = butler.get

        def counting(ref, collections=None):
            if getattr(ref, "datasetType", None) == PROFILE_FIBERS:
                read.append((ref.dataId["visit"], ref.dataId["arm"]))
            return get(ref, collections=collections)

        butler.get = counting
        load(butler, qadb)
        # The first visit's two detectors; the second visit measured the same calibrations.
        assert sorted(read) == [(133025, "b"), (133025, "r")]

    def testAMetricIsStoredWithItsCalibration(self, StubButler, tables, qadb):
        load(StubButler(tables, datasets=PACKAGES), qadb)
        row = qadb.query_dataframe(
            f"SELECT * FROM {FIBER_PROFILES.name} WHERE pfs_visit_id = :v AND camera_name = 'r1'"
            " AND metric = 'maxWingExcess'",
            params={"v": 133040},
        ).iloc[0]
        assert row["value"] == 0.004
        assert (row["calib_visit0"], row["calib_run"]) == (VISIT0, CALIB_RUN)

    def testLoadingTwiceChangesNothing(self, StubButler, tables, qadb):
        butler = StubButler(tables, datasets=PACKAGES)
        load(butler, qadb)
        before = qadb.query_dataframe(f"SELECT * FROM {PROFILE_FIBER_TABLE} ORDER BY camera_name, fiber_id")
        load(butler, qadb)
        after = qadb.query_dataframe(f"SELECT * FROM {PROFILE_FIBER_TABLE} ORDER BY camera_name, fiber_id")
        pd.testing.assert_frame_equal(before, after)
        assert qadb.count(FIBER_PROFILES.name) == 20

    def testALaterQuartzOfTheSameCalibrationReplacesItsFibers(self, StubButler, tables, qadb):
        """A second quartz, loaded on its own as the QA actor does, adds its metrics and no fiber rows.

        It writes the calibration's rows again, over the first quartz's: they name the image last loaded.
        """
        butler = StubButler(tables, datasets=PACKAGES)
        load(butler, qadb, visits=[133025])
        assert (qadb.count(FIBER_PROFILES.name), qadb.count(PROFILE_FIBER_TABLE)) == (10, 10)
        assert set(qadb.query_scalars(f"SELECT pfs_visit_id FROM {PROFILE_FIBER_TABLE}")) == {133025}
        load(butler, qadb, visits=[133040])
        assert (qadb.count(FIBER_PROFILES.name), qadb.count(PROFILE_FIBER_TABLE)) == (20, 10)
        assert set(qadb.query_scalars(f"SELECT pfs_visit_id FROM {PROFILE_FIBER_TABLE}")) == {133040}

    def testARebuiltCalibrationIsStoredBesideTheOld(self, StubButler, tables, qadb):
        images = tables["iqQaMetrics"]
        later = images[images["visit"] == 133040]
        earlier = images[images["visit"] == 133025]
        tables["fiberProfilesQaMetrics"] = pd.concat(
            [metricRows(earlier), metricRows(later, REBUILT_VISIT0, REBUILT_RUN, maxWingExcess=0.197)],
            ignore_index=True,
        )
        tables[PROFILE_FIBERS] = pd.concat(
            [fiberRows(earlier), fiberRows(later, REBUILT_VISIT0, REBUILT_RUN, excess=0.197)],
            ignore_index=True,
        )
        load(StubButler(tables, datasets=PACKAGES), qadb)
        assert qadb.count(PROFILE_FIBER_TABLE) == 20
        worst = qadb.query_dataframe(
            f"SELECT calib_run, MAX(wing_excess) AS worst FROM {PROFILE_FIBER_TABLE} GROUP BY calib_run"
        ).set_index("calib_run")["worst"]
        assert worst[REBUILT_RUN] == 0.197
        # Negative control: the calibration in force before keeps its own rows.
        assert worst[CALIB_RUN] == 0.004

    def testAReloadReplacesAnImagesMetricsAndDropsWhatIsGone(self, StubButler, tables, qadb):
        butler = StubButler(tables, datasets=PACKAGES)
        load(butler, qadb)
        metrics = tables["fiberProfilesQaMetrics"]
        metrics.loc[metrics["metric"] == "maxWingExcess", "value"] = 0.03
        tables["fiberProfilesQaMetrics"] = metrics[metrics["metric"] != "nReplaced"]
        load(butler, qadb)
        assert qadb.count(FIBER_PROFILES.name) == 16
        assert set(
            qadb.query_scalars(f"SELECT value FROM {FIBER_PROFILES.name} WHERE metric = 'maxWingExcess'")
        ) == {0.03}
        # Negative control: the metric the new measurement lacks is gone, not left at its old value.
        assert qadb.count(FIBER_PROFILES.name, "metric = 'nReplaced'") == 0

    def testWithoutThePerFiberTableTheMetricsStillLoad(self, StubButler, tables, qadb):
        del tables[PROFILE_FIBERS]
        messages = []
        counts = load(StubButler(tables, datasets=PACKAGES), qadb, log=messages.append)
        assert counts[FIBER_PROFILES.name] == 20 and counts[PROFILE_FIBER_TABLE] == 0
        assert any(PROFILE_FIBERS in message and "none" in message for message in messages)

    def testACollectionWithoutTheTaskLoadsAsBefore(self, StubButler, fixtures, qadb):
        counts = load(StubButler(dict(fixtures), datasets=PACKAGES), qadb)
        assert FIBER_PROFILES.name not in counts and PROFILE_FIBER_TABLE not in counts
        assert qadb.count(FIBER_PROFILES.name) == qadb.count(PROFILE_FIBER_TABLE) == 0

    def testAQuartzWithNothingElseMeasuredStillLoads(self, StubButler, tables, qadb):
        """The task is anchored on the raw header: its rows do not need an image-quality row."""
        extra = pd.DataFrame({"visit": [133099], "arm": ["n"], "spectrograph": [3]})
        tables["fiberProfilesQaMetrics"] = pd.concat(
            [tables["fiberProfilesQaMetrics"], metricRows(extra)], ignore_index=True
        )
        tables[PROFILE_FIBERS] = pd.concat([tables[PROFILE_FIBERS], fiberRows(extra)], ignore_index=True)
        load(StubButler(tables, datasets=PACKAGES), qadb, visits=[*VISITS, 133099])
        assert qadb.count(FIBER_PROFILES.name, "pfs_visit_id = 133099") == 5
        assert qadb.count(PROFILE_FIBER_TABLE, "camera_name = 'n3'") == 5
        assert qadb.count("pfs_visit", "pfs_visit_id = 133099") == 1
        # Negative control: it has no image-quality row.
        assert qadb.count("image_quality_qa", "pfs_visit_id = 133099") == 0

    def testDeletingAProcessingKeepsTheCalibrationsFibers(self, StubButler, tables, qadb):
        """The metrics go with their processing; the calibration's fibers stay, without it."""
        load(StubButler(tables, datasets=PACKAGES), qadb)
        qadb.commit("DELETE FROM data_processing_pipe2d WHERE collection_name = :c", params={"c": COLLECTION})
        assert qadb.count(FIBER_PROFILES.name) == 0
        assert qadb.count(PROFILE_FIBER_TABLE) == 10
        assert qadb.count(PROFILE_FIBER_TABLE, "processing_id IS NOT NULL") == 0

    def testDryRun(self, StubButler, tables, tmp_path):
        counts = load(StubButler(tables, datasets=PACKAGES), None, dryRun=tmp_path)
        assert counts[FIBER_PROFILES.name] == 20 and counts[PROFILE_FIBER_TABLE] == 10
        written = pd.read_parquet(tmp_path / f"{PROFILE_FIBER_TABLE}.parquet")
        assert list(written.columns) == list(PROFILE_FIBER_COLUMNS)
        assert (written["processing_id"] < 0).all()  # placeholders: no database was asked


class TestCalibrationFibers:
    def testNoImagesNoRead(self, StubButler, tables):
        butler = StubButler(tables)
        empty = tables["fiberProfilesQaMetrics"].head(0).assign(run=RUN)
        assert calibrationFibers(butler, COLLECTION, empty, log=lambda _: None).empty
        assert not butler.queries

    def testEachRowTakesItsImagesRun(self, StubButler, tables):
        profiles = tables["fiberProfilesQaMetrics"].assign(run=RUN)
        fibers = calibrationFibers(StubButler(tables), COLLECTION, profiles, log=lambda _: None)
        assert len(fibers) == 10 and set(fibers["run"]) == {RUN} and set(fibers["visit"]) == {133025}
        assert set(fibers["calibRun"]) == {CALIB_RUN}


class TestRead:
    def testMetricsComeBackAsTheTaskStoredThem(self, StubButler, tables, qadb):
        load(StubButler(tables, datasets=PACKAGES), qadb)
        read = readFiberProfiles(qadb, COLLECTION)
        stored = tables["fiberProfilesQaMetrics"]
        keys = [*IMAGE, "metric"]
        merged = read.merge(stored, on=keys, suffixes=("", "Stored"))
        assert len(read) == len(merged) == len(stored) == 20
        assert merged["value"].tolist() == merged["valueStored"].tolist()
        assert merged["calibVisit0"].tolist() == merged["calibVisit0Stored"].tolist()
        assert merged["calibRun"].tolist() == merged["calibRunStored"].tolist()
        assert read["value"].dtype == "float64" and PROCESSING_ID in read

    def testTheVisitRangeAndTheCollectionSelect(self, StubButler, tables, qadb):
        load(StubButler(tables, datasets=PACKAGES), qadb)
        assert set(readFiberProfiles(qadb, COLLECTION, 133030, 133050)["visit"]) == {133040}
        # Negative control: another collection's images are not read.
        assert readFiberProfiles(qadb, "u/test/other").empty

    def testAnImageMeasuredAgainIsReadFromItsNewestProcessing(self, StubButler, tables, qadb):
        load(StubButler(tables, datasets=PACKAGES), qadb)
        again = dict(tables)
        again["fiberProfilesQaMetrics"] = metricRows(tables["iqQaMetrics"], maxWingExcess=0.05)
        runs = {(name, 133025, arm, 1): NEWER_RUN for name in again for arm in ("b", "r")}
        load(StubButler(again, runs=runs, datasets=PACKAGES), qadb, visits=[133025])
        read = readFiberProfiles(qadb, COLLECTION)
        worst = read[read["metric"] == "maxWingExcess"].set_index("visit")["value"]
        assert set(worst[133025]) == {0.05}
        # Negative control: the visit not measured again keeps its value, and no image is read twice.
        assert set(worst[133040]) == {0.004}
        assert len(read) == 20

    def testTheFibersOfTheCalibrationsAskedFor(self, StubButler, tables, qadb):
        load(StubButler(tables, datasets=PACKAGES), qadb)
        calibrations = readFiberProfiles(qadb, COLLECTION)
        fibers = readProfileFibers(qadb, COLLECTION, calibrations)
        assert len(fibers) == 10 and sorted(set(fibers["arm"])) == ["b", "r"]
        assert fibers.loc[fibers["replaced"], "fiberId"].tolist() == [COPY, COPY]
        assert fibers["wingExcess"].dtype == "float64" and fibers["wingExcess"].max() == 0.004
        # One detector's calibration alone.
        onlyR = readProfileFibers(qadb, COLLECTION, calibrations[calibrations["arm"] == "r"])
        assert len(onlyR) == 5 and set(onlyR["arm"]) == {"r"}
        # Negative control: a calibration that was never loaded has no fibers.
        other = calibrations.assign(calibRun=REBUILT_RUN)
        assert readProfileFibers(qadb, COLLECTION, other).empty
        assert readProfileFibers(qadb, COLLECTION, calibrations.head(0)).empty

    def testAnotherCollectionKeepsItsOwnRowsOfTheSameCalibration(self, StubButler, tables, qadb):
        """A redo measures the calibration the QA actor's collection did: its load leaves that one's fibers."""
        load(StubButler(tables, datasets=PACKAGES), qadb)
        redo = dict(tables)
        redo[PROFILE_FIBERS] = fiberRows(tables["iqQaMetrics"], excess=0.03)
        redo["fiberProfilesQaMetrics"] = metricRows(tables["iqQaMetrics"], maxWingExcess=0.03)
        loadCollection(
            StubButler(redo, datasets=PACKAGES),
            qadb,
            OTHER,
            visits=VISITS,
            pipelineVersions=False,
            now=lambda: NOW,
            log=lambda _: None,
        )
        assert qadb.count(PROFILE_FIBER_TABLE) == 20
        mine = readProfileFibers(qadb, COLLECTION, readFiberProfiles(qadb, COLLECTION))
        theirs = readProfileFibers(qadb, OTHER, readFiberProfiles(qadb, OTHER))
        assert len(mine) == len(theirs) == 10
        # Each collection's fibers agree with the detector metrics it stored.
        assert mine["wingExcess"].max() == 0.004 and theirs["wingExcess"].max() == 0.03
        # Negative control: a collection that never loaded the calibration reads none of it.
        assert readProfileFibers(qadb, "u/test/none", readFiberProfiles(qadb, COLLECTION)).empty

    def testTwoCalibrationsInOneRunAreToldApartByTheirFirstVisit(self, StubButler, tables, qadb):
        images = tables["iqQaMetrics"]
        earlier, later = images[images["visit"] == 133025], images[images["visit"] == 133040]
        tables["fiberProfilesQaMetrics"] = pd.concat(
            [metricRows(earlier), metricRows(later, REBUILT_VISIT0)], ignore_index=True
        )
        tables[PROFILE_FIBERS] = pd.concat(
            [fiberRows(earlier), fiberRows(later, REBUILT_VISIT0, excess=0.05)], ignore_index=True
        )
        load(StubButler(tables, datasets=PACKAGES), qadb)
        calibrations = readFiberProfiles(qadb, COLLECTION)
        rebuilt = readProfileFibers(
            qadb, COLLECTION, calibrations[calibrations["calibVisit0"] == REBUILT_VISIT0]
        )
        assert len(rebuilt) == 10 and set(rebuilt["calibVisit0"]) == {REBUILT_VISIT0}
        assert rebuilt["wingExcess"].max() == 0.05


def statusOf(qadb) -> dict:
    """Return each image's verdict and the check that decided it, by ``(visit, camera)``."""
    rows = qadb.query_dataframe(
        "SELECT g.* FROM qa_gate g JOIN data_processing_pipe2d p ON p.processing_id = g.processing_id"
        " WHERE p.collection_name = :c",
        params={"c": COLLECTION},
    )
    return {
        (visit, camera): (status, decider)
        for visit, camera, status, decider in zip(
            rows["pfs_visit_id"], rows["camera_name"], rows["qa_status"], rows["qa_decided_by"], strict=True
        )
    }


class TestJudged:
    """The calibration's check on each quartz: at the load, when judged again from qadb, and its normal values.

    The frames are ``quartzFrames`` of ``conftest.py``: b1 and r1 of visits 101 to 106, quartzes that pass
    their own checks.
    """

    VISITS = (101, 102, 103, 104, 105, 106)

    def frames(self, quartzFrames, **metrics):
        tables = quartzFrames(self.VISITS)
        images = tables["iqQaMetrics"]
        r1 = (images["arm"] == "r") & (images["visit"] == 106)
        # Every image measures the calibration of Run30 but r1 of the last visit, reduced with the rebuilt one.
        tables["fiberProfilesQaMetrics"] = pd.concat(
            [metricRows(images[~r1]), metricRows(images[r1], REBUILT_VISIT0, REBUILT_RUN, **metrics)],
            ignore_index=True,
        )
        return tables

    def testTheLoadFailsAQuartzOnItsCalibration(self, StubButler, quartzFrames, qadb):
        tables = self.frames(quartzFrames, maxWingExcess=0.197)
        load(StubButler(tables, datasets=PACKAGES), qadb, visits=self.VISITS)
        status = statusOf(qadb)
        assert status[(106, "r1")] == ("FAIL", "profileWingExcess")
        reason = qadb.query_scalar(
            "SELECT qa_reason FROM qa_gate WHERE pfs_visit_id = 106 AND camera_name = 'r1'"
            " AND processing_id IN (SELECT processing_id FROM data_processing_pipe2d WHERE collection_name = :c)",
            params={"c": COLLECTION},
        )
        assert "0.197" in reason
        # Negative control: the images reduced with the other calibration pass.
        assert {value for key, value in status.items() if key != (106, "r1")} == {("PASS", "")}

    def testJudgedAgainFromQadbAsAtTheLoad(self, StubButler, quartzFrames, qadb):
        tables = self.frames(quartzFrames, maxWingExcess=0.03)
        load(StubButler(tables, datasets=PACKAGES), qadb, visits=self.VISITS)
        atLoad = statusOf(qadb)
        assert atLoad[(106, "r1")] == ("WARN", "profileWingExcess")
        numbers = storedNumbers(qadb, COLLECTION, [(101, 106)])
        assert len(numbers["profiles"]) == 12 * len(METRICS)
        qadb.commit(
            "UPDATE qa_gate SET qa_status = 'PASS', qa_decided_by = '' WHERE processing_id IN"
            " (SELECT processing_id FROM data_processing_pipe2d WHERE collection_name = :c)",
            params={"c": COLLECTION},
        )
        judgeStored(qadb, COLLECTION, 101, 106, log=lambda _: None, now=lambda: NOW)
        assert statusOf(qadb) == atLoad

    def testTheWidthsNormalValueIsMadeAndJudges(self, StubButler, quartzFrames, qadb):
        """Visits 101 to 105 are the calibration frames: the width they store is the normal value from 106 on."""
        tables = self.frames(quartzFrames, medProfileFwhm=3.05 * 1.05)
        load(StubButler(tables, datasets=PACKAGES), qadb, visits=self.VISITS)
        assert statusOf(qadb)[(106, "r1")] == ("PASS", "")  # no normal value yet: the width judges nothing
        _, stored, _ = makeValues(
            qadb, COLLECTION, [(101, 105)], store=True, acceptedBy="test", log=lambda _: None, now=lambda: NOW
        )
        made = stored.set_index(["metric", "camera", "frameType", "selector"])
        assert made.loc[("medProfileFwhm", "r1", "quartz", ""), "value"] == pytest.approx(3.05)
        assert made.loc[("medProfileFwhm", "b1", "quartz", ""), "count"] == 5
        # The wing fraction's normal value is made with it: the camera's median, for the difference check.
        assert made.loc[("medWingFrac", "r1", "quartz", ""), "value"] == pytest.approx(0.012)
        status = statusOf(qadb)
        assert status[(106, "r1")] == ("FAIL", "profileWidth")
        # Negative control: b1 of the same visit, reduced with the calibration the values were made on, passes.
        assert status[(106, "b1")] == ("PASS", "")

    def testACalibrationBeyondFailStillGivesItsQuartzesNormalValues(self, StubButler, quartzFrames, qadb):
        """The check judges the calibration: a quartz it fails is no worse a frame for the trace width's value."""
        tables = quartzFrames(self.VISITS)
        images = tables["iqQaMetrics"]
        tables["fiberProfilesQaMetrics"] = metricRows(images, maxWingExcess=0.197)
        messages = []
        load(StubButler(tables, datasets=PACKAGES), qadb, visits=self.VISITS)
        assert {decider for _, decider in statusOf(qadb).values()} == {"profileWingExcess"}
        compared, _, _ = makeValues(qadb, COLLECTION, [(101, 105)], log=messages.append)
        made = compared.set_index(["metric", "camera", "frameType", "selector"])
        # Negative control below: were the quartzes left out for their calibration, there would be no value.
        assert made.loc[("medFwhm", "b1", "quartz", ""), "count"] == 5
        # A quartz that fails a check of its own is left out, as before.
        own = quartzFrames(self.VISITS, offset={(103, "b1"): 2.5, None: 0.0})
        own["fiberProfilesQaMetrics"] = metricRows(own["iqQaMetrics"], maxWingExcess=0.197)
        load(StubButler(own, datasets=PACKAGES), qadb, visits=self.VISITS)
        compared, _, _ = makeValues(qadb, COLLECTION, [(101, 105)], log=messages.append)
        made = compared.set_index(["metric", "camera", "frameType", "selector"])
        assert made.loc[("medFwhm", "b1", "quartz", ""), "count"] == 4
