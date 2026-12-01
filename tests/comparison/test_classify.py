"""Tests for `pfs.drp.qa.comparison.classify`."""

import numpy as np
import pandas as pd

from pfs.drp.qa.comparison.classify import (
    classifyVisits,
    designKinds,
    focusSweeps,
    shakaLabel,
    shakaOf,
)


def testDesignKinds():
    categories = pd.DataFrame(
        {
            "pfs_design_id": [1, 1, 2, 2, 3, 4],
            "category": ["EN", "none", "EN", "QF", "UH", "other"],
        }
    )
    kinds = designKinds(categories)
    # 2 is shared by an engineering and a science proposal: science.
    assert kinds.to_dict() == {1: "engineering", 2: "science", 3: "science", 4: "engineering"}


def _sweepVisits(offsets, night="2026-05-04", name="sky1540+3500 pa=90"):
    return pd.DataFrame(
        {
            "night": [pd.Timestamp(night).date()] * len(offsets),
            "sequence_name": name,
            "focus_offset_max": offsets,
        }
    )


def testFocusSweepFound():
    # Run28's sweep: 0.075 mm steps from 2.705 to 3.755 mm.
    sweep = _sweepVisits(np.round(np.arange(2.705, 3.756, 0.075), 3))
    assert focusSweeps(sweep).all()


def testFocusCorrectionIsNotASweep():
    # The focus correction during a night: as many visits, about 0.1 mm.
    tracking = _sweepVisits(np.round(np.linspace(3.21, 3.30, 15), 3))
    assert not focusSweeps(tracking).any()


def testFewStepsAreNotASweep():
    # A large range in a few steps: a refocus, not a sweep.
    refocus = _sweepVisits([2.7, 2.7, 3.2, 3.2, 3.7, 3.7] * 3)
    assert not focusSweeps(refocus).any()


def testSweepIsPerFieldAndNight():
    # Ten steps, but split over two fields: neither is a sweep.
    offsets = np.round(np.arange(2.705, 3.456, 0.075), 3)
    split = pd.concat(
        [_sweepVisits(offsets[:5], name="a"), _sweepVisits(offsets[5:], name="b")], ignore_index=True
    )
    assert not focusSweeps(split).any()
    together = _sweepVisits(offsets, name="a")
    assert focusSweeps(together).all()


def testClassifyVisits(periods, visit, listing):
    visits = listing(
        visit(1, "2026-01-03 18:00", "scienceArc"),
        visit(2, "2026-01-03 18:05", "scienceTrace"),
        visit(3, "2026-01-03 20:00", "scienceObject", design=10),  # science
        visit(4, "2026-01-03 19:00", "scienceObject", design=11),  # twilight, engineering design
        visit(5, "2026-01-03 19:10", "scienceObject_windowed", design=11),
        visit(6, "2026-01-03 21:00", "scienceObject", design=12),  # a design with no science fibers
        visit(7, "2026-01-04 15:00", "darks"),
        visit(8, "2026-01-04 15:10", "darks", expType="test"),
        visit(9, "2026-01-04 15:20", "scienceArc", expType="test"),
        visit(10, "2026-01-04 15:30", None),  # no sequence
        visit(11, "2026-01-20 18:00", "scienceArc"),  # between runs
        visit(12, "2026-02-02 18:00", "scienceArc"),  # run2's pre-run period
        visit(13, "2026-01-03 18:10", "scienceTrace", name="Bootstrap"),  # engineering sequences...
        visit(14, "2026-01-03 18:12", "scienceTrace", name="ImageQuality (Halogen)"),
        visit(15, "2026-01-03 18:14", "scienceArc", name=" health check"),
        visit(16, "2026-01-03 18:16", "scienceTrace", name="Trace"),  # ...and a trace set
        visit(17, "2026-01-03 18:18", "scienceArc", name="LineCheck"),
        visit(18, "2026-01-03 18:20", "scienceArc", name="DetectorMap test (Ne)"),
        visit(19, "2026-01-03 18:22", "scienceArc", name="Arc: Neon"),
    )
    designs = designKinds(pd.DataFrame({"pfs_design_id": [10, 11], "category": ["QF", "EN"]}))
    result = classifyVisits(visits, periods.values(), designs).set_index("pfs_visit_id")

    assert result.loc[3, "category"] == "science"
    for calibration in (1, 2, 4, 5, 6, 7):
        assert result.loc[calibration, "category"] == "calibration", calibration
    assert result["reason"].to_dict() == {
        1: "gated",
        2: "gated",
        3: "unvalidated",  # science frames: judged as arcs on their sky lines
        4: "unvalidated",
        5: "unvalidated",
        6: "unvalidated",
        7: "no method for darks",
        8: "test exposure",
        9: "test exposure",
        10: "no sequence",
        11: "outside every period",
        12: "gated",
        13: "unvalidated",
        14: "unvalidated",
        15: "unvalidated",
        16: "gated",
        17: "unvalidated",
        18: "unvalidated",
        19: "gated",
    }
    assert (
        result["judged"].sum() == 14
    )  # the windowed sky frame and the engineering sequences are measured...
    assert result["validated"].sum() == 5  # ...but aren't gated, nor are the three science frames
    assert result.loc[12, "period"] == "run2-pre"
    assert pd.isna(result.loc[11, "period"])


def testWithoutDesignsSkyIsScience(periods, visit, listing):
    visits = listing(visit(1, "2026-01-03 20:00", "scienceObject", design=10))
    assert classifyVisits(visits, periods.values())["category"].tolist() == ["science"]


def testNoDesignCategoriesMeansNoScience(periods, visit, listing):
    """A period with no design of a proposal (calibrations only) has an empty table of design kinds."""
    answer = listing(
        visit(1, "2026-01-03 18:00", "scienceArc", design=10),
        visit(2, "2026-01-03 20:00", "scienceObject", design=11),
    )
    empty = designKinds(pd.DataFrame(columns=["pfs_design_id", "category"]))
    visits = classifyVisits(answer, periods.values(), empty)
    assert visits["category"].tolist() == ["calibration", "calibration"]
    # Negative control: the same sky visit on a science design is science.
    science = designKinds(pd.DataFrame({"pfs_design_id": [11], "category": ["QF"]}))
    assert classifyVisits(answer, periods.values(), science)["category"].tolist() == [
        "calibration",
        "science",
    ]


def testSubLabels(periods, visit, listing):
    offsets = np.round(np.arange(2.705, 3.756, 0.075), 3)
    rows = [
        visit(100 + i, f"2026-01-03 22:{i:02d}", "scienceObject", name="M39", design=11)
        for i in range(len(offsets))
    ]
    rows.append(visit(200, "2026-01-03 23:30", "scienceObject", name="dither", design=11))
    rows.append(visit(300, "2026-01-03 23:40", "scienceArc"))
    telStatus = pd.DataFrame(
        {
            "pfs_visit_id": [*range(100, 100 + len(offsets)), 200, 300],
            "focus_offset_max": [*offsets, 3.2, 3.2],
            "dither_ra_max": [0.0] * len(offsets) + [1.0, 1.0],
            "dither_dec_max": 0.0,
        }
    )
    result = classifyVisits(listing(*rows), periods.values(), telStatus=telStatus).set_index("pfs_visit_id")
    assert result.loc[100 : 100 + len(offsets) - 1, "focusSweep"].all()
    assert not result.loc[[200, 300], "focusSweep"].any()
    assert result.loc[200, "dithered"]
    assert not result.loc[300, "dithered"]  # only sky visits are dithered


def testCadence(periods, visit, listing):
    daily = [
        visit(
            100 + day,
            f"2026-01-{3 + day:02d} 17:00",
            "scienceArc",
            sequence=100 + day,
            name="Arc: Neon",
            group=7,
        )
        for day in range(4)
    ]  # one visit a night, four nights; a group of its own each day in practice, shared here
    visits = listing(
        *daily,
        visit(2, "2026-01-03 17:05", "scienceTrace", sequence=51, name="Trace"),  # once: a one-off
        *(
            visit(10 + i, f"2026-01-03 18:0{i}", "scienceArc", sequence=52, group=8) for i in range(3)
        ),  # a set
        visit(
            13, "2026-01-03 18:09", "scienceArc", sequence=60, name="Arc: Neon", group=8
        ),  # ...with a single
        visit(
            14, "2026-01-03 18:15", "scienceTrace", sequence=61, name="theta_020", group=8
        ),  # no trace set in 8
        *(
            visit(20 + i, f"2026-01-03 19:0{i}", "scienceTrace", sequence=53) for i in range(10)
        ),  # a set of 10
        visit(40, "2026-01-03 21:00", "scienceObject", sequence=54),  # neither
    )
    cadence = classifyVisits(visits, periods.values()).set_index("pfs_visit_id")["cadence"]
    assert set(cadence.loc[100:103]) == {"daily"}
    assert cadence[2] == "single"
    assert set(cadence.loc[10:13]) == {"set"}  # the one-visit arc of the set's group belongs to it
    assert cadence[14] == "single"  # the group has no trace set
    assert set(cadence.loc[20:29]) == {"set"}
    assert cadence[40] == ""


def testBootstrapIsItsOwnCadence(periods, visit, listing):
    def cadenceOf(arcName, traceName):
        # A one-visit arc on each of four nights.
        arcs = [
            visit(100 + day, f"2026-01-{2 + day:02d} 16:00", "scienceArc", sequence=100 + day, name=arcName)
            for day in range(4)
        ]
        # A sequence of two traces, in a sequence group.
        traces = [
            visit(200 + i, f"2026-01-03 16:1{i}", "scienceTrace", sequence=200, name=traceName, group=9)
            for i in range(2)
        ]
        visits = listing(
            *arcs,
            *traces,
            # A trace taken once, a trace of another name in the two's group, and no arc or trace.
            visit(300, "2026-01-03 16:20", "scienceTrace", sequence=300, name=traceName),
            visit(400, "2026-01-03 16:30", "scienceTrace", sequence=400, name="Trace", group=9),
            visit(500, "2026-01-03 21:00", "scienceObject", sequence=500, name=arcName),
        )
        return classifyVisits(visits, periods.values()).set_index("pfs_visit_id")["cadence"]

    cadence = cadenceOf("Bootstrap (Ne)", "bootstrap")
    assert set(cadence.loc[100:103]) == {"bootstrap"}  # whatever the nights...
    assert set(cadence.loc[200:201]) == {"bootstrap"}  # ...and the visits of the sequence
    assert cadence[300] == "bootstrap"
    assert cadence[400] == "single"  # a bootstrap makes no set of its group's other traces
    assert cadence[500] == ""
    # Negative control: under other names the same visits are told apart by their counts.
    control = cadenceOf("Arc: Neon", "Trace")
    assert set(control.loc[100:103]) == {"daily"}
    assert set(control.loc[200:201]) == {"set"}
    assert control[300] == "single"
    assert control[400] == "set"


def testSequenceNamesAreStripped(periods, visit, listing):
    visits = listing(visit(1, "2026-01-03 17:00", "scienceArc", name="Arc: Neon "))
    assert classifyVisits(visits, periods.values())["sequence_name"].tolist() == ["Arc: Neon"]


def testUnnamedVisitsAreNotASweep():
    offsets = np.round(np.arange(2.705, 3.756, 0.075), 3)
    assert not focusSweeps(_sweepVisits(offsets, name=None)).any()
    assert not focusSweeps(_sweepVisits(offsets, name="  ")).any()
    assert focusSweeps(_sweepVisits(offsets, name="M39")).all()  # negative control: named, it is one


def testArcInAFiberProfilesGroupIsEngineering(periods, visit, listing):
    """An arc inside a fiberProfiles group is exposed with most cobras hidden: judged, not gated."""
    from pfs.drp.qa.comparison.classify import engineeringGroups

    rows = listing(
        visit(1, "2026-01-03 17:00", "scienceArc", name="Arc: Neon", group=1),
        visit(2, "2026-01-03 17:10", "scienceArc", name="Arc: Neon", group=2),
        visit(3, "2026-01-03 17:20", "scienceTrace", name="Trace", group=3),
    )
    rows["group_name"] = rows["group_id"].map(
        {1: "fiberProfiles_dark_group1", 2: "detectorMap", 3: "fiberProfiles_bright_group1"}
    )
    visits = classifyVisits(rows, periods.values()).set_index("pfs_visit_id")
    assert visits.loc[1, "reason"] == "unvalidated" and visits.loc[3, "reason"] == "unvalidated"
    assert (
        visits.loc[2, "reason"] == "gated"
    )  # Negative control: the same arc in a detectorMap group is gated
    assert engineeringGroups(pd.Series(["fiberProfiles_dark_group1", "detectorMap", None])).tolist() == [
        True,
        False,
        False,
    ]


def testShakaOf():
    # Run30's shaka designs: the modulus is the MOD<k> nearest before the group.
    assert shakaOf("cobraHome-MOD4_group2") == (4, 2)
    assert shakaOf("cobraHome-MOD32_group1") == (32, 1)
    assert shakaOf("cobraHome-MOD32_16_4_group1_phase3") == (32, 1)
    assert shakaOf("cobraHome-MOD32_before_MOD4_group1") == (4, 1)
    # Negative controls: a fully lit design, a science field name, and non-strings are not shaka.
    assert shakaOf("cobraHome") == (None, None)
    assert shakaOf("some science field group") == (None, None)  # "group" but no digit and no MOD
    assert shakaOf("cobraHome-group1_MOD4") == (None, None)  # MOD only after the group: not shaka
    assert shakaOf(None) == (None, None)
    assert shakaOf(float("nan")) == (None, None)


def testShakaLabel():
    assert shakaLabel(4, 2) == "shaka MOD4 group2"
    assert shakaLabel(pd.NA, pd.NA) == ""  # negative control: not a shaka exposure


def testClassifyTagsShaka(periods, visit, listing):
    rows = listing(
        visit(1, "2026-01-03 17:00", "scienceArc", name="Arc: Neon", design=20),  # shaka, group 2
        visit(2, "2026-01-03 17:10", "scienceTrace", name="Trace", design=20),  # shaka trace, same design
        visit(3, "2026-01-03 17:20", "scienceArc", name="Arc: Neon", design=30),  # fully lit
    )
    designNames = pd.Series({20: "cobraHome-MOD4_group2"}, name="design_name")  # 30 is absent: not shaka
    result = classifyVisits(rows, periods.values(), designNames=designNames).set_index("pfs_visit_id")
    assert result.loc[[1, 2], "shaka"].all()
    assert result.loc[1, "shakaMod"] == 4 and result.loc[1, "shakaGroup"] == 2
    assert result.loc[2, "shakaGroup"] == 2  # the trace on the same design is shaka too
    # The shaka arc is still gated: judged like a full arc, as PIPE2D-1935 allows for the lit fibers.
    assert result.loc[1, "reason"] == "gated"
    # Negative control: the fully lit arc is not shaka, and without designNames nothing is.
    assert not result.loc[3, "shaka"]
    assert pd.isna(result.loc[3, "shakaGroup"])
    assert not classifyVisits(rows, periods.values())["shaka"].any()
