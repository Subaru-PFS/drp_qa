"""Tests for `pfs.drp.qa.comparison.candidates`: the calibrations named on a command line."""

import pytest

from pfs.drp.qa.comparison.candidates import CANDIDATE, IN_FORCE, PREVIOUS, candidates


def testTheCalibrationInForceIsMeasuredWithoutBeingNamed():
    assert candidates(None) == {IN_FORCE: ""}  # alone: the inputs as they are
    assert candidates(["u/me/gen"]) == {IN_FORCE: "", CANDIDATE: "u/me/gen"}
    assert candidates("u/me/gen") == candidates(["u/me/gen"])
    # Negative control: left out, it is not measured.
    assert candidates(["u/me/gen"], inForce=False) == {CANDIDATE: "u/me/gen"}


def testTheNamesAreFixed():
    """The output collections are named by these: nothing typed on the command line reaches a name."""
    given = candidates(["u/me/gen"], previous=["PFS/calib/old"])
    assert given == {IN_FORCE: "", PREVIOUS: "PFS/calib/old", CANDIDATE: "u/me/gen"}
    assert list(given) == ["inForce", "previous", "candidate"]


def testOneCandidateAndNoLabel():
    with pytest.raises(SystemExit, match="--candidate is given 2 times"):
        candidates(["u/me/gen", "u/me/gen2"])
    with pytest.raises(SystemExit, match="--previous is given 2 times"):
        candidates(None, previous=["a", "b"])
    # The earlier syntax, LABEL=COLLECTION, would otherwise be taken for a collection of that name.
    for item in ("new=u/me/gen", "asis=", "=u/me/gen", ""):
        with pytest.raises(SystemExit, match="takes no label"):
            candidates([item])
    with pytest.raises(SystemExit, match="takes no label"):
        candidates(None, previous=["old=PFS/calib/old"])


def testNothingToMeasureStopsTheCommand():
    with pytest.raises(SystemExit, match="nothing to measure"):
        candidates(None, inForce=False)
