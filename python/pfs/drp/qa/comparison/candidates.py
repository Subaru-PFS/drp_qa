"""The calibrations ``drpQa.py calib detectorMaps`` and ``calib fiberProfiles`` measure, as given on the command line.

A command measures the candidate and one reference, each into a collection of a fixed name under
its ``--prefix``: the candidate (`CANDIDATE`: ``--candidate COLLECTION``, put first in the inputs so
its calibration is the one resolved) and the calibration in force (`IN_FORCE`: the inputs as they
are, measured without being named) or, for ``calib fiberProfiles``, a collection named in its place
(`PREVIOUS`). The
names are not the user's to choose, so one prefix holds one candidate: another goes under a new prefix.
"""

from collections.abc import Sequence

__all__ = ["CANDIDATE", "IN_FORCE", "PREVIOUS", "candidates"]

#: The calibration in force: the inputs as they are, with no collection before them.
IN_FORCE = "inForce"
#: The candidate calibration.
CANDIDATE = "candidate"
#: A calibration named to set the others against, instead of the one in force.
PREVIOUS = "previous"


def _collection(option: str, values: str | Sequence[str] | None) -> str | None:
    """Return the one collection given for an option, or None; anything else stops the command."""
    if values is None:
        return None
    values = [values] if isinstance(values, str) else list(values)
    if not values:
        return None
    if len(values) > 1:
        raise SystemExit(
            f"{option} is given {len(values)} times: one per --prefix; measure another under a new one"
        )
    (value,) = values
    if not value or "=" in value:
        raise SystemExit(f"{option} {value}: give the collection alone; it takes no label")
    return value


def candidates(
    candidate: str | Sequence[str] | None,
    inForce: bool = True,
    previous: str | Sequence[str] | None = None,
) -> dict[str, str]:
    """Return the collection to put first in the inputs for each calibration to measure, by its name.

    Parameters
    ----------
    candidate : `str` or sequence of `str`, optional
        The ``--candidate`` collection: as parsed, a list with one item.
    inForce : `bool`, optional
        Include the calibration in force. Default is `True`.
    previous : `str` or sequence of `str`, optional
        The ``--previous`` collection.

    Returns
    -------
    `dict` [`str`, `str`]
        By `IN_FORCE`, `PREVIOUS` and `CANDIDATE`, in that order, those
        that apply; the collection is empty for the calibration in force.

    Raises
    ------
    SystemExit
        An option is given twice or with a label (``LABEL=COLLECTION``), or
        there is nothing to measure.
    """
    out = {IN_FORCE: ""} if inForce else {}
    for name, option, values in ((PREVIOUS, "--previous", previous), (CANDIDATE, "--candidate", candidate)):
        collection = _collection(option, values)
        if collection is not None:
            out[name] = collection
    if not out:
        raise SystemExit("nothing to measure: give a --candidate, or leave out --no-in-force")
    return out
