"""The detector-health statistics read from synthetic reduction metadata.

No reduction runs here: the ISR and reduceExposure task metadata and the ISR header
are built as dictionaries of the shape drp_stella and obs_pfs record, so the reader is
exercised without the stack. The real keys are verified on a reduced night separately.
"""

import math

import pandas as pd

from pfs.drp.qa.metrics.reductionStats import (
    COVERAGE_METRICS,
    FIT_METRICS,
    ISR_COUNT_METRICS,
    REDUCTION_COLUMNS,
    reductionStatsFrame,
    speciesFitStats,
)

DATA_ID = {"visit": 155486, "arm": "r", "spectrograph": 1}
N_DATA_ID = {"visit": 155527, "arm": "n", "spectrograph": 3}


def _value(frame: pd.DataFrame, metric: str, amplifier: str = "") -> float:
    """Return the single value of one metric (and amplifier) in a frame."""
    rows = frame[(frame["metric"] == metric) & (frame["amplifier"] == amplifier)]
    assert len(rows) == 1, f"{metric!r} amplifier={amplifier!r}: {len(rows)} rows"
    return float(rows["value"].iloc[0])


def _adjustMetadata(applied: bool = True) -> dict:
    """Build reduceExposure metadata with the adjustDetectorMap fit scalars.

    The shape reduceExposure_metadata really has: the top task's own scalar
    ``detectorMapAdjustment`` under the ``reduceExposure`` key, beside the subtask sections.
    """
    section = {name: float(index + 1) for index, name in enumerate(FIT_METRICS)}
    return {
        "reduceExposure": {"detectorMapAdjustment": "applied" if applied else "failed"},
        "reduceExposure:adjustDetectorMap": section,
        "reduceExposure:scatteredLight": {
            "top": 1.0,
            "bottom": 2.0,
            "modelMean": 3.0,
            "modelMax": 4.0,
        },
        "reduceExposure:pfiCorrection": {
            "correctionMean": 0.5,
            "correctionStd": 0.1,
            "skyNormsMean": float("nan"),
            "skyNormsStd": float("nan"),
            "numBad": 7,
        },
    }


def testSchema():
    """The frame has exactly the detector-health columns, in order, with the dtypes."""
    frame = reductionStatsFrame(DATA_ID, reduceExposureMetadata=_adjustMetadata())
    assert list(frame.columns) == list(REDUCTION_COLUMNS)
    assert {str(dtype) for dtype in frame.dtypes} == {"int64", "string", "float64"}
    assert (frame["visit"] == DATA_ID["visit"]).all()
    assert (frame["arm"] == DATA_ID["arm"]).all()


def testCoverageRowsAlwaysPresent():
    """With no reduction metadata, an exposed detector still gets the coverage rows.

    The task is anchored on raw, so reductionStats runs on a detector whose reduction never
    started; the frame is the coverage rows (all zero), not empty — that is what gives every
    exposed detector a row.
    """
    frame = reductionStatsFrame(DATA_ID)
    assert set(frame["metric"]) == set(COVERAGE_METRICS)
    assert (frame["amplifier"] == "").all()
    assert _value(frame, "isrRan") == 0.0
    assert _value(frame, "reduceExposureRan") == 0.0
    assert _value(frame, "reductionStage") == 0.0
    assert list(frame.columns) == list(REDUCTION_COLUMNS)
    # Negative control: the old contract — an empty frame when nothing ran — would drop the detector.
    assert len(frame) != 0


def testCoverageStages():
    """The flags and reductionStage track how far the reduction got."""
    isrOnly = reductionStatsFrame(N_DATA_ID, isrMetadata={"nDefects": 201178})
    assert _value(isrOnly, "isrRan") == 1.0
    assert _value(isrOnly, "reduceExposureRan") == 0.0
    assert _value(isrOnly, "reductionStage") == 1.0

    reduced = reductionStatsFrame(
        DATA_ID, isrMetadata={"nDefects": 1}, reduceExposureMetadata=_adjustMetadata()
    )
    assert _value(reduced, "isrRan") == 1.0
    assert _value(reduced, "reduceExposureRan") == 1.0
    assert _value(reduced, "reductionStage") == 2.0

    # Negative control: a step that produced no metadata is not credited — an ISR-only
    # detector is stage 1, not 2.
    assert _value(isrOnly, "reductionStage") != 2.0


def testFitStatsWhenApplied():
    """Every fit scalar is a whole-detector row when the adjustment applied."""
    frame = reductionStatsFrame(DATA_ID, reduceExposureMetadata=_adjustMetadata(applied=True))
    for name in FIT_METRICS:
        assert _value(frame, name) == float(FIT_METRICS.index(name) + 1)
    # Whole-detector, so no amplifier.
    fitRows = frame[frame["metric"].isin(FIT_METRICS)]
    assert (fitRows["amplifier"] == "").all()


def testFitStatsSkippedWhenNotApplied():
    """fit* and reserved* are dropped when the adjustment did not apply; final* remain.

    Negative control: a fit that failed can leave stale fit*/reserved* in the metadata,
    so they must not be read; the convention is to gate them on ``detectorMapAdjustment``.
    """
    frame = reductionStatsFrame(DATA_ID, reduceExposureMetadata=_adjustMetadata(applied=False))
    present = set(frame["metric"])
    assert "finalXRms" in present
    # Negative control: gated scalars are absent, not merely zero.
    assert "fitXRms" not in present
    assert "reservedChi2" not in present
    assert not any(name.startswith(("fit", "reserved")) for name in present if name in FIT_METRICS)


def testBareSubtaskKey():
    """The subtask is found by its bare name, as reduceExposure_metadata records it."""
    metadata = {
        "detectorMapAdjustment": "applied",
        "adjustDetectorMap": {"fitXRms": 0.021, "fitYRms": 0.034},
    }
    frame = reductionStatsFrame(DATA_ID, reduceExposureMetadata=metadata)
    assert _value(frame, "fitXRms") == 0.021
    assert _value(frame, "fitYRms") == 0.034


def testFlattenedSubtaskKeys():
    """A flattened metadata mapping (dotted keys) is navigated too."""
    metadata = {
        "detectorMapAdjustment": "applied",
        "adjustDetectorMap.fitXRms": 0.021,
        "adjustDetectorMap.fitYRms": 0.034,
    }
    frame = reductionStatsFrame(DATA_ID, reduceExposureMetadata=metadata)
    assert _value(frame, "fitXRms") == 0.021
    assert _value(frame, "fitYRms") == 0.034


def testAdjustmentReadFromReduceExposureSection():
    """``detectorMapAdjustment`` is read from the ``reduceExposure`` key, as a real reduction nests it.

    Negative control: the flag sits only under ``reduceExposure`` (not at the top level), the shape a
    reduced image has; a gate that looked only at the top level would read it as not applied and drop
    every ``fit*``/``reserved*`` row even though the adjustment was used.
    """
    section = {name: float(index + 1) for index, name in enumerate(FIT_METRICS)}
    metadata = {
        "reduceExposure": {"detectorMapAdjustment": "applied"},
        "reduceExposure:adjustDetectorMap": section,
    }
    assert "detectorMapAdjustment" not in metadata  # nothing at the top level to fall back on
    frame = reductionStatsFrame(DATA_ID, reduceExposureMetadata=metadata)
    assert _value(frame, "fitXRms") == float(FIT_METRICS.index("fitXRms") + 1)
    assert _value(frame, "reservedXRms") == float(FIT_METRICS.index("reservedXRms") + 1)


def testScatteredAndPfiNamespaced():
    """Scattered-light and PFI scalars are namespaced so generic keys don't collide."""
    frame = reductionStatsFrame(DATA_ID, reduceExposureMetadata=_adjustMetadata())
    assert _value(frame, "scatteredLight.top") == 1.0
    assert _value(frame, "pfiCorrection.correctionMean") == 0.5
    # Negative control: the bare key is not used.
    assert "top" not in set(frame["metric"])
    # A NaN scalar still gets a row (it is a recorded value).
    assert math.isnan(_value(frame, "pfiCorrection.skyNormsMean"))


def testIsrCountsOnlyWhenPresent():
    """An n-arm count is a row only when recorded; a step that did not run leaves none.

    Negative control: a CDS arc records no CR keys, so ``nCR`` must be absent rather
    than defaulted to zero.
    """
    recorded = {"nSat": 0, "nLow": 977, "nDefects": 201178, "nLinDefects": 194254}
    frame = reductionStatsFrame(N_DATA_ID, isrMetadata=recorded)
    assert _value(frame, "nLow") == 977.0
    assert _value(frame, "nSat") == 0.0  # present and zero: a row, with value 0
    present = set(frame["metric"])
    assert "nCR" not in present  # not recorded on this frame
    assert present <= set(ISR_COUNT_METRICS) | set(COVERAGE_METRICS)
    assert (frame["amplifier"] == "").all()  # n arm: whole-detector


def testPerAmplifierHeader():
    """Per-amplifier gain and read noise come from the ISR header keys."""
    header = {
        "LSST GAIN c1": 1.24,
        "LSST READNOISE c1": 3.91,
        "LSST GAIN c2": 1.19,
        "LSST READNOISE c2": 3.88,
        "W_SEQTYP": "object",  # unrelated header key: ignored
    }
    frame = reductionStatsFrame(DATA_ID, header=header)
    assert _value(frame, "gain", amplifier="c1") == 1.24
    assert _value(frame, "readNoise", amplifier="c2") == 3.88
    # The per-amp rows (c1, c2) beside the whole-detector coverage rows (empty amplifier).
    assert set(frame["amplifier"]) == {"", "c1", "c2"}
    # Negative control: a non-ISR header key does not become a metric.
    assert "W_SEQTYP" not in set(frame["metric"])


def testPerAmplifierHeaderCcdOnly():
    """Per-amp header keys are read on a CCD arm, not on the n arm (an H4, not CCD amps)."""
    header = {"LSST GAIN c1": 1.24, "LSST READNOISE c1": 3.91}
    ccd = reductionStatsFrame({"visit": 155486, "arm": "r", "spectrograph": 1}, header=header)
    assert _value(ccd, "gain", amplifier="c1") == 1.24
    # Negative control: the same keys on the n arm produce no per-amp rows, only coverage.
    narm = reductionStatsFrame({"visit": 155486, "arm": "n", "spectrograph": 3}, header=header)
    assert set(narm["metric"]) == set(COVERAGE_METRICS)
    assert "gain" not in set(narm["metric"])


def _isrMetadata(**scalars):
    """Return ISR metadata of the serialized shape: the task's scalars under ``isr``, beside its subtasks'."""
    sections = ("assembleCcd", "crosstalk", "strayLight", "fringe", "masking")
    return {"isr": scalars, **{f"isr:{name}": {} for name in sections}}


def testIsrScalarsAreReadFromTheIsrSection():
    """``isr_metadata`` as the Butler stores it keeps ISR's own scalars in its ``isr`` section.

    The shape and the r3 values are those of dark 155527 reduced with obs_pfs's recorded dark scale;
    the n-arm counts are the names its ``isr`` section holds there.
    """
    r3 = reductionStatsFrame(
        {"visit": 155527, "arm": "r", "spectrograph": 3},
        isrMetadata=_isrMetadata(darkScale=355.4088439941406, darkScalePerSecond=1.185),
    )
    assert _value(r3, "darkScale") == 355.4088439941406
    assert _value(r3, "darkScalePerSecond") == 1.185

    counts = {"nCR": 1204, "nSat": 0, "nLow": 977, "nDefects": 201178, "nGlitchPairs": 3, "crIterations": 2}
    n3 = reductionStatsFrame(
        {"visit": 155527, "arm": "n", "spectrograph": 3}, isrMetadata=_isrMetadata(**counts)
    )
    for name, value in counts.items():
        assert _value(n3, name) == float(value)
    assert set(n3["metric"]) == set(counts) | set(COVERAGE_METRICS)

    # Negative control: a subtask's section is not ISR's own; a count of the same name there is not read.
    elsewhere = _isrMetadata()
    elsewhere["isr:masking"] = {"nSat": 5}
    frame = reductionStatsFrame({"visit": 155527, "arm": "n", "spectrograph": 3}, isrMetadata=elsewhere)
    assert set(frame["metric"]) == set(COVERAGE_METRICS)
    # Negative control: read at the top level alone, the real shape gives nothing but the coverage rows.
    assert not set(_isrMetadata(**counts)) & set(ISR_COUNT_METRICS)


def testDarkScale():
    """Dark statistics are recorded on a CCD that has a dark."""
    frame = reductionStatsFrame(
        {"visit": 155527, "arm": "r", "spectrograph": 3},
        isrMetadata={"darkScale": 355.41, "darkScalePerSecond": 1.185},
    )
    assert _value(frame, "darkScale") == 355.41
    assert _value(frame, "darkScalePerSecond") == 1.185


def testAllSourcesCombine():
    """ISR, reduceExposure and header rows appear together, keyed to the one image."""
    frame = reductionStatsFrame(
        DATA_ID,
        isrMetadata={"nDefects": 201178},
        reduceExposureMetadata=_adjustMetadata(),
        header={"LSST READNOISE c1": 3.91},
    )
    assert _value(frame, "nDefects") == 201178.0
    assert _value(frame, "fitXRms") == float(FIT_METRICS.index("fitXRms") + 1)
    assert _value(frame, "readNoise", amplifier="c1") == 3.91
    assert (frame["visit"] == DATA_ID["visit"]).all()


def _speciesMetadata(applied: bool = True) -> dict:
    """Build reduceExposure metadata with the adjustDetectorMap per-species arrays.

    The arrays run parallel to ``speciesName``; ``fitDetectorMap`` records them for every
    fitted species, ``Trace`` among them, and leaves an undefined value NaN.
    """
    return {
        "reduceExposure": {"detectorMapAdjustment": "applied" if applied else "failed"},
        "reduceExposure:adjustDetectorMap": {
            "speciesName": ["HgI", "NeI", "Trace"],
            "speciesXRms": [0.021, 0.018, 0.040],
            "speciesYRms": [0.034, 0.030, float("nan")],
            "speciesXSoften": [0.011, 0.009, 0.020],
            "speciesYSoften": [0.0, 0.0, 0.0],
        },
    }


def testSpeciesFitStats():
    """Each species' (xRms, yRms, xSoften, ySoften) comes from the parallel arrays, Trace included."""
    stats = speciesFitStats(_speciesMetadata())
    assert set(stats) == {"HgI", "NeI", "Trace"}
    assert stats["HgI"] == (0.021, 0.034, 0.011, 0.0)
    assert stats["NeI"] == (0.018, 0.030, 0.009, 0.0)
    # Trace is kept here; the lamp-species mapping (longFormat.speciesStats) is what drops it.
    assert stats["Trace"][0] == 0.040 and stats["Trace"][2] == 0.020
    assert math.isnan(stats["Trace"][1])


def testSpeciesFitStatsGatedOnApplied():
    """Nothing is read when the adjustment did not apply.

    Negative control: a fit that later failed can leave stale species arrays in the metadata,
    so an unapplied adjustment must yield no stats rather than those arrays.
    """
    assert speciesFitStats(_speciesMetadata(applied=False)) == {}


def testSpeciesFitStatsAbsent():
    """No metadata, or no species recorded, gives an empty mapping, not an error."""
    assert speciesFitStats(None) == {}
    assert speciesFitStats({"detectorMapAdjustment": "applied"}) == {}


def testSpeciesFitStatsBareSubtaskKey():
    """The subtask is found by its bare name, as reduceExposure_metadata records it."""
    metadata = {
        "detectorMapAdjustment": "applied",
        "adjustDetectorMap": {
            "speciesName": ["ArI"],
            "speciesXRms": [0.025],
            "speciesYRms": [0.035],
            "speciesXSoften": [0.01],
            "speciesYSoften": [0.0],
        },
    }
    assert speciesFitStats(metadata) == {"ArI": (0.025, 0.035, 0.01, 0.0)}


def testSpeciesFitStatsHandlesArrayValues():
    """Array-like metadata values (not Python lists) are iterated, not wrapped as one species.

    Negative control: a single species name stays one species, never split into characters.
    """
    import numpy as np

    metadata = {
        "reduceExposure": {"detectorMapAdjustment": "applied"},
        "reduceExposure:adjustDetectorMap": {
            "speciesName": np.array(["NeI", "HgI"]),
            "speciesXRms": np.array([0.02, 0.03]),
            "speciesYRms": np.array([0.04, 0.05]),
            "speciesXSoften": np.array([0.0, 0.0]),
            "speciesYSoften": np.array([0.0, 0.0]),
        },
    }
    stats = speciesFitStats(metadata)
    assert set(stats) == {"NeI", "HgI"}
    assert stats["NeI"] == (0.02, 0.04, 0.0, 0.0)
    # Negative control: a lone string name is one species, not three characters.
    single = {
        "reduceExposure": {"detectorMapAdjustment": "applied"},
        "reduceExposure:adjustDetectorMap": {"speciesName": "NeI", "speciesXRms": [0.02]},
    }
    assert set(speciesFitStats(single)) == {"NeI"}
