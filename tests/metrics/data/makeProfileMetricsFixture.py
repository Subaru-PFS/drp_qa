r"""Remake the fixture of the ``fiberProfiles`` calibrations of Run30 and Run31, as ``fiberProfilesQa`` stores them.

``fiberProfilesQaMetrics-run30-run31.parquet`` holds the detector metrics of two calibrations, each measured
on the same two visits of Run30: 150321, a quartz (b, r and n), and 150146, an exposure of a ``fiberProfiles``
sequence (m). ``calibration`` says which: ``run30``, the one in force on those visits, and ``run31``, the
candidate built for Run31, whose profiles of some fibers carry a neighbor's light. Both visits are calibration
exposures.

The inputs are the per-fiber tables ``drpQa.py calib profiles run`` stored for the two
(``profiles-run31-asis.fibers.parquet`` and ``profiles-run31-run31.fibers.parquet``), reduced to the detector
metrics as the task does (`pfs.drp.qa.metrics.fiberProfiles.detectorMetrics`). The expected fibers are not in
those tables, so ``nMissing`` is NaN here.

    PYTHONPATH=<drp_qa>/python uv run --no-project --with pandas --with pyarrow --with scipy \
        python makeProfileMetricsFixture.py [DIR]

``DIR`` holds the two files, default ``~/Projects/Subaru/PFS/reports/PIPE2D-1247/replay3``.
"""

import sys
from pathlib import Path

import pandas as pd

from pfs.drp.qa.metrics.fiberProfiles import METRIC_COLUMNS, detectorMetrics

#: The label each calibration was measured under, by the name it has in the fixture.
LABELS = {"run30": "asis", "run31": "run31"}

source = Path(sys.argv[1] if len(sys.argv) > 1 else "~/Projects/Subaru/PFS/reports/PIPE2D-1247/replay3")
here = Path(__file__).parent
detector = ["visit", "arm", "spectrograph", "calibVisit0", "calibRun"]

parts = []
for calibration, label in LABELS.items():
    fibers = pd.read_parquet(source.expanduser() / f"profiles-run31-{label}.fibers.parquet")
    for key, rows in fibers.groupby(detector, sort=True):
        values = detectorMetrics(rows)
        table = pd.DataFrame(
            {**dict(zip(detector, key, strict=True)), "metric": list(values), "value": values.values()}
        )
        parts.append(table.astype(METRIC_COLUMNS).assign(calibration=calibration))
metrics = pd.concat(parts, ignore_index=True)
path = here / "fiberProfilesQaMetrics-run30-run31.parquet"
metrics.to_parquet(path, index=False)
print(
    f"{path.name}: {len(metrics)} rows, {metrics.groupby('calibration')[['arm', 'spectrograph']].apply(len).to_dict()}"
)
worst = metrics[metrics["metric"] == "maxWingExcess"].assign(
    camera=lambda t: t["arm"] + t["spectrograph"].astype(str)
)
print(worst.pivot(index="camera", columns="calibration", values="value").round(4).T.to_string())
width = metrics[metrics["metric"] == "medProfileFwhm"].assign(
    camera=lambda t: t["arm"] + t["spectrograph"].astype(str)
)
print(width.pivot(index="camera", columns="calibration", values="value").round(4).T.to_string())
