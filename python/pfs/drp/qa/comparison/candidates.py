"""The candidate calibrations of ``drpQa.py calib validate`` and ``calib profiles``, as given on the command line.

A candidate is ``LABEL=COLLECTION``: the label names it in the report and in its output collection,
``<prefix>/<label>``, and the collection goes first in the inputs so its calibration is the one resolved.
The calibration in force is a candidate of every command without being named: the inputs as they are,
under the label `IN_FORCE`.
"""

from collections.abc import Iterable

__all__ = ["IN_FORCE", "candidates"]

#: The label of the calibration in force: the inputs as they are, with no collection before them.
IN_FORCE = "inForce"


def candidates(items: Iterable[str] | None, inForce: bool = True) -> dict[str, str]:
    """Return each candidate's collection by label, the calibration in force first.

    Parameters
    ----------
    items : iterable of `str`, optional
        The ``--candidate`` values, each ``LABEL=COLLECTION``.
    inForce : `bool`, optional
        Include the calibration in force, with an empty collection under
        the label `IN_FORCE`. Default is `True`.

    Returns
    -------
    `dict` [`str`, `str`]
        The collection to put first in the inputs, by label, in the order
        given; empty for the calibration in force.

    Raises
    ------
    SystemExit
        An item is not ``LABEL=COLLECTION`` with both parts, a label is
        `IN_FORCE` or given twice, or there is nothing to measure.
    """
    out = {IN_FORCE: ""} if inForce else {}
    for item in items or []:
        label, equals, collection = item.partition("=")
        if not equals or not label or not collection:
            # Without its collection a candidate would be the inputs as they are, under the build's name.
            raise SystemExit(
                f"--candidate {item}: give LABEL=COLLECTION; the calibration in force is measured without"
                f" being named, as {IN_FORCE}"
            )
        if label == IN_FORCE:
            raise SystemExit(
                f"--candidate {item}: the label {IN_FORCE} names the calibration in force; choose another"
            )
        if label in out:
            raise SystemExit(f"--candidate {item}: the label {label} is given twice")
        out[label] = collection
    if not out:
        raise SystemExit("nothing to measure: give a --candidate, or leave out --no-in-force")
    return out
