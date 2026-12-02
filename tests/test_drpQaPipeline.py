"""pipelines/drpQA.yaml registers the QA task labels a measure pass runs.

Standard library only: the labels are read as text, so this runs in the stack-free job too.
Building the pipeline needs the stack.
"""

import re
from pathlib import Path

PIPELINES = Path(__file__).parent.parent / "pipelines"

#: The labels a measure pass runs, as text, mirroring
#: ``pfs.drp.qa.comparison.reduction.MEASURE_LABELS`` (imported and checked against the pipeline in
#: ``tests/comparison/test_plan.py``); kept in step with that tuple.
MEASURE_LABELS = ("imageQualityQa", "dmLineResiduals", "reductionStats", "fiberProfilesQa")


def testMeasureLabelsAreRegisteredInDrpQa():
    drpQa = (PIPELINES / "drpQA.yaml").read_text()
    for label in MEASURE_LABELS:
        assert re.search(rf"^  {label}:$", drpQa, flags=re.MULTILINE), label
    # Negative control: mergeArms is one of reduceExposure's labels, not one drpQA registers.
    assert not re.search(r"^  mergeArms:$", drpQa, flags=re.MULTILINE)


def testFiberProfilesQaIsInBothPipelines():
    """The QA actor's pipeline has it, and so does the pipeline of its own.

    The first measures the calibration in force on each quartz; ``drpQa.py calib profiles`` runs the second
    on a candidate calibration.
    """
    task = "class: pfs.drp.qa.fiberProfilesQa.FiberProfilesQaTask"
    for name in ("drpQA.yaml", "fiberProfilesQa.yaml"):
        pipeline = (PIPELINES / name).read_text()
        assert re.search(r"^  fiberProfilesQa:$", pipeline, flags=re.MULTILINE), name
        assert task in pipeline, name
    own = (PIPELINES / "fiberProfilesQa.yaml").read_text()
    # Negative control: the pipeline of its own holds that task and no other.
    assert len(re.findall(r"^  \w+:$", own, flags=re.MULTILINE)) == 1
    # Neither sets anyFrameType: the nightly run measures on quartzes only, and the command passes it itself.
    assert "anyFrameType" not in (PIPELINES / "drpQA.yaml").read_text() + own
