"""Tests for `pfs.drp.qa.comparison.candidates`: the candidates named on a command line."""

import pytest

from pfs.drp.qa.comparison.candidates import IN_FORCE, candidates


def testTheCalibrationInForceIsACandidateWithoutBeingNamed():
    assert candidates(None) == {IN_FORCE: ""}  # alone: the inputs as they are
    given = candidates(["new=u/me/gen", "pick=u/me/pick"])
    assert given == {IN_FORCE: "", "new": "u/me/gen", "pick": "u/me/pick"}
    assert list(given) == [IN_FORCE, "new", "pick"]  # in force first, then as given
    # Negative control: left out, it is no candidate.
    assert candidates(["new=u/me/gen"], inForce=False) == {"new": "u/me/gen"}


def testACandidateNeedsItsLabelAndItsCollection():
    """Without its collection it would be the inputs as they are: the calibration in force, under the build's name."""
    for item in ("u/me/gen", "=u/me/gen", "new=", "asis="):
        with pytest.raises(SystemExit, match="LABEL=COLLECTION"):
            candidates([item])
    with pytest.raises(SystemExit, match="given twice"):
        candidates(["new=a", "new=b"])
    with pytest.raises(SystemExit, match="names the calibration in force"):
        candidates([f"{IN_FORCE}=u/me/gen"])
    # The label is free once the calibration in force is left out of the command.
    with pytest.raises(SystemExit, match="names the calibration in force"):
        candidates([f"{IN_FORCE}=u/me/gen"], inForce=False)


def testNothingToMeasureStopsTheCommand():
    with pytest.raises(SystemExit, match="nothing to measure"):
        candidates(None, inForce=False)
