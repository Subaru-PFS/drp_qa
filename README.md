DRP QA
======

## Introduction

This repository contains the pipeline and corresponding tasks for the quality assurance (QA) of the Prime Focus
Spectrograph (PFS) Data Release Production (DRP)
pipeline. The QA tasks are implementations of the `PipelineTask` class in the LSST Science Pipelines. The tasks are run
on the output of the DRP pipeline to assess the quality of the data products.

## How QA works

QA is four steps:

1. **Tasks measure.** `imageQualityQa`, `dmLineResiduals` and `twilightFluxQa` write numbers per image
   (visit × detector) to the Butler: widths, offsets, scatter, line counts, sky-line residuals. No task holds a
   limit or gives a verdict.
2. **One file holds the limits.** `pfs.drp.qa.metrics.registry.CHECKS` holds 14 checks, each a WARN and a FAIL
   limit and the frame types it applies to. Nothing else in the package holds a limit.
3. **One table holds each camera's normal values.** qadb's `qa_normal_value`, made once per run from the run's
   calibration frames (see [Normal values](#normal-values)).
4. **One function gives the verdict.** `pfs.drp.qa.metrics.gate.gate` takes the numbers, the checks and the normal
   values, and returns `PASS`, `WARN`, `FAIL` or `UNKNOWN` per image. An image takes its worst check. A visit takes
   the worst of its images (`pfs.drp.qa.metrics.visitRollup`).

`drpQa.py load` copies a collection's numbers from the Butler into qadb (`spt_qa_database`), calls the gate, and
stores one verdict per image in `qa_gate`; see [Loading QA results into qadb](#loading-qa-results-into-qadb).

- **It judges quick reductions.** `drpActor` reduces each image during observing (`reduceExposure`, its `hilo`
  pipeline). That is not the reduction the science release uses. `qaActor` listens to `drpActor` and reads
  `drpActor/reductions`, so QA never reduces anything a second time. [Redoing a run](#redoing-a-run) is the
  one exception: it re-reduces a run with an updated pipeline, with `drpActor`'s per-sequence-type config,
  into its own collection.
- **A verdict is on an image, not on a science product.** Judging the quality of science products is a separate
  job, not designed here.
- **Not covered:** cosmic-ray processing.

### The checks

A check is *fixed* or *relative*. A fixed check has its limits in the metric's units and needs only the number
measured. A relative check has its limits in per cent from the camera's normal value for the frame type and lamp
or species, in the metric's bad direction; without a normal value it gives no verdict. A value at a limit has
crossed it.

The 14 checks, as `CHECKS` holds them:

| Check | Judges | Metric | Frames | Arms | WARN | FAIL | Compared with |
|---|---|---|---|---|---|---|---|
| `skyOffset` | offset from the calibration | `medianDeltaX`, `medianDeltaY` | science, all-sky | all | 0.5 px | 1 px | fixed limit |
| `skyLineResidual` | OH residual after the visit's adjustment | `medianDeltaYKms` | science, all-sky | r, n, m | 0.5 km/s | 1 km/s | fixed limit |
| `skyLineResidualBlue` | [O I] residual after the visit's adjustment | `medianDeltaYKms` | science, all-sky | b | 1.5 km/s | 2.5 km/s | fixed limit |
| `calibOffset` | offset from the calibration | `medianDeltaX`, `medianDeltaY` | arcs, quartz | all | 1 px | 2 px | fixed limit |
| `slitOffsetInvariance` | slit offsets changed from the calibration | `maxSpatialOffsetDelta`, `maxSpectralOffsetDelta` | arcs, quartz | all | 0.02 px | 0.1 px | fixed limit |
| `traceCentreOffset` | trace centre offset | `medDxCenter` | engineering-fiber arcs and quartz | all | 1 px | 2 px | fixed limit |
| `twilightLevel` | twilight level offset | `twilightLevelOffset` | twilights | b, r, m | 2 % | 3 % | fixed limit |
| `twilightScatter` | twilight residual scatter | `twilightResidRms` | twilights | b, r, m | 1.5 % | 2.5 % | fixed limit |
| `twilightPatch` | twilight patch | `twilightPatch` | twilights | b, r, m | 2.5 % | 4 % | fixed limit |
| `width` | line and trace width | `medFwhm` | arcs, quartz, engineering-fiber arcs and quartz | all | +3 % | +5 % | normal value per camera and lamp |
| `scatterX` | line scatter in x | `robustRmsDeltaX` | arcs, quartz | all | +20 % | +50 % | normal value per camera and species |
| `scatterY` | line scatter in y | `robustRmsDeltaY` | arcs | all | +50 % | +150 % | normal value per camera and species |
| `linesPerFiberArc` | lines per lit fiber | `linesPerFiber` | arcs, engineering-fiber arcs | all | −25 % | −50 % | normal value per arm and lamp |
| `linesPerFiberQuartz` | lines per lit fiber | `linesPerFiber` | quartz, engineering-fiber quartz | all | −2.5 % | −5 % | normal value per arm |

The frame types that are judged are `science`, `allsky`, `arc`, `quartz`, `twilight`, `iisArc` and `iisQuartz`.
The last two are lit through the 16 engineering fibers of each spectrograph by the IIS lamps.

What a frame is comes from its IIC sequence type (`W_SEQTYP`, stored as `seqType`): `registry.SEQUENCE_TYPES`
gives each sequence type its frame type, and `registry.frameType` adds the sequence name, which tells a twilight
and an all-sky frame from science, and the illumination. A row stored without `seqType` is typed by the tasks'
`obsType`, as before. Nothing else in the package decides what a frame is; both tasks read the same table for
the measurement they make (`registry.observationType`).

A frame type either has checks or is named in `registry.NOT_JUDGED`, with the reason no check applies to it:

| Frame type | Sequence types | Why it is not judged |
| --- | --- | --- |
| `dark` | `darks`, `masterDarks` (and `scienceDark`, which the IIC does not write) | No lamp or sky is exposed. |
| `bias` | `biases`, `masterBiases` | No lamp or sky is exposed. |
| `fiberProfile` | `fiberProfiles` | The slit is dithered in x between the exposures, and one group of fibers is lit at a time. |
| `dotRoach` | `dotRoach`, `dotRoachInit`, `dotRoachNew`, `dotScan` | Cobras are moved between the exposures, so the fibers lit change within the sequence. |
| `throughFocus` | `detThroughFocus`, `fpaThroughFocus`, `slitThroughFocus`, `defocusedArcs` | The focus is stepped between the exposures. |
| `dithered` | `ditheredArcs`, `ditheredFlats` | The slit is dithered between the exposures. |
| `engineering` | `arcs`, `flats`, and their `_binned` forms | Taken with the IIC's plain expose command, with any lamp, exposure time, cameras and row binning. |
| `domeFlat` | `domeFlat` | No normal value is kept for a dome flat. |
| `windowed` | `scienceTrace_windowed` | Only part of the detector is read. |

Their images are `UNKNOWN`, with the frame type and its reason as the verdict's reason. A sequence type the table
lacks gives no frame type, and the reason names it (`no frame type for sequence type rampObject`), so a new
sequence type shows up as untyped instead of being judged as something it is not. A sequence that resumes another
(`dotRoach_continued`) is the same kind of frame. To classify a sequence type, add it to `SEQUENCE_TYPES`; to name
a new kind that is not judged, add it to `NOT_JUDGED` with its reason.

What each check reads (`gate.measurements`):

- `skyOffset`, `calibOffset`: residuals against `detectorMap_calib`, over every good line (`BOTH`, or `UNFITTED`
  when the visit's fit marked none). In x, the median offset of the trace centroids. In y, the species furthest
  off: the sky species (OH, O2, OI, NaI) on a science or all-sky frame, the lamp species on an arc.
- `skyLineResidual`, `skyLineResidualBlue`: residuals against the visit's own detectorMap, the median of the
  held-back (`RESERVED`) lines in km/s: OH on r, n and m, [O I] on b.
- `scatterX`, `scatterY`: against the visit's detectorMap, the robust RMS of the `RESERVED` lines: each lamp
  species of an arc but mercury and cadmium, and in x the trace centroids of a quartz.
- `width`, `linesPerFiberArc`, `linesPerFiberQuartz`, `traceCentreOffset`: `iqQaMetrics` columns.
- `twilightLevel`, `twilightScatter`, `twilightPatch`: the twilight metrics, each exposure measured against the
  other exposures of its sequence (see [Twilights](#twilights)).

Only `iqQaMetrics` records a frame's illumination. An arc or quartz with line residuals and no `iqQaMetrics` row
is not judged on them.

### Not judged

An image with no check judged is `UNKNOWN`, never `PASS`. `registry.EXCLUSIONS` names what is measured and stored
but not judged, each with its reason:

- Width and line or trace scatter on science and all-sky frames. They follow fiber signal and exposure time: the
  width is 15 to 30 % wider on faint fibers, and trace scatter 15 to 20 % higher on 60 s exposures.
- Scatter of mercury and cadmium lines, in x and y. It varies by itself from frame to frame of a healthy run.
- Scatter of trace centroids on arcs and twilights. On a faint continuum they scatter two to three times more
  than on a quartz.
- Sky species on twilights, and the n arm on twilights. Its residuals exceed the noise model on clear nights.
- A width resting on fewer than 5 lines per lit fiber, and a line count whose normal value is below that. Too few
  lines for a median: this covers b-arm Argon.
- Line residuals on frames lit through the engineering fibers. No normal values are kept for them. Their width
  and lines per lit fiber are judged, against their own.
- A relative check whose normal value rests on fewer than 3 exposures, or that has none. A median of one or two
  exposures is not a normal value, however many detectors each gave.
- Flagged-line rate (`pctFlagged`). It is a property of the line list and the fit's flags, not of the frame.
- Saturation (`nSaturatedLines`, `pctSaturatedPixels`) and line flux. Stored for cross-visit comparison; no limit
  has been set.
- The statistics of the `fiberProfiles` calibration (`fiberProfilesQa`). A calibration is built once a run, so
  it is measured and judged once, before it is certified (`drpQa.py calib fiberProfiles`, by
  `registry.PROFILE_LIMITS`), and loaded into qadb for the dashboard's report on it. No image is judged on it:
  every exposure of the run would repeat the calibration's verdict.
- The noise a master bias or dark adds to every exposure (`metrics.masterNoise`). Measured before a master is
  certified and listed for the person certifying it (`drpQa.py calib biasDark`): per master, not stored per image
  or loaded into qadb.
- Every number measured on a frame type of `registry.NOT_JUDGED` (the table above), for the reason given there.
- Frames with no frame type. Their sequence type is missing or not in `SEQUENCE_TYPES`.

A width read back from the `fiberProfiles` calibration (`traceOnly`) counts as not measured.

### Science frames

A science or all-sky frame is judged on two things, both fixed limits, the same for short and long exposures:

- **Offset from the calibration** (`skyOffset`): the traces in x, and the sky species furthest off in y. WARN at
  0.5 px, FAIL at 1 px.
- **Sky-line residual after the visit's detectorMap adjustment**: the median of the held-back lines of the arm's
  species, in km/s. OH on r, n and m at 0.5 and 1 km/s (`skyLineResidual`); [O I] on b at 1.5 and 2.5 km/s
  (`skyLineResidualBlue`).

An image is judged on whichever was measured: one with no sky-line residual is judged on its offsets alone.

The calibration is made with the r arm. On a visit read with the m arm, the b arm sits a fraction of a pixel off
in x, and the n arm in y. That offset is subtracted before `skyOffset` is judged, and the verdict's reason says
so. The offsets are rows of the normal values (`mArmOffsetX` per b camera, `mArmOffsetY` per n camera): the median
with m minus the median with r, from the run's quartz (b, in x) and Neon arcs (n, in y), with at least 3 visits
in each mode.

### Normal values

A normal value is the median of one metric on one camera (or arm), for one frame type and lamp or species, over
the frames a run's calibrations are built from. Each row of `qa_normal_value` also holds the number of frames it
rests on, the collection, the visit it is valid from, the visits it was made from, and who accepted it, when and
why.

- The lamp of an arc is the one its header says was lit (`iqQaMetrics.lamps`), under one spelling per lamp
  (`registry.lampOf`: `Ne` for `Ne`, `Ne_eng` and `Neon`). A row stored without `lamps` takes it from the sequence
  name (`Arc: Neon`, `ImageQuality (Kr)`), which says nothing for a sequence named otherwise. A quartz has one
  lamp, so its values are kept per camera or arm alone. A value stored under another spelling of its lamp
  (`Neon`, or `Halogen` on a quartz) is read under the one above (`registry.lampName`).
- A frame is judged by the latest accepted row at or before its visit, so the previous run's values stay in force
  until the run's own are accepted.
- Normal values belong to a collection. A frame is judged by its own collection's values; in a collection with
  none, the relative checks are `UNKNOWN` and the fixed checks still apply.
- Cameras differ from each other by more than the tolerance, which is why the values are kept per camera.

#### At the start of a run

1. The run's calibration frames are taken, reduced and loaded. They are judged against the values in force, the
   previous run's.
2. `drpQa.py normalValues` makes candidate values from the calibration visits, and prints each beside the value in
   force with its shift:

   ```bash
   python bin.src/drpQa.py normalValues -c qaActor/reductions --visit-range 152652 152705
   ```

   Each candidate has a status: `NEW` (no value in force), `TOO_FEW` (fewer than 3 exposures), else `PASS`, `WARN`
   or `FAIL` by the limits of the check the value is for. Only the rows that are not `PASS` are listed; `--all`
   lists every row. `--visit-range` may be repeated for several ranges, and `--arms b r n` keeps only those arms. An image that fails
   a fixed check is left out of the medians.
3. `--accept [NAME]` stores the values, accepted by `NAME` (default: the user running the command), valid from
   the visit after the last of the calibration frames (`--valid-from` names another), and judges again every frame of the
   collection from that visit on. A value shifted beyond its check's FAIL is refused, and the value in force
   stays, unless `--reason` says why it is accepted. A `TOO_FEW` value is left out. The command exits 1 when a
   value was refused for its shift.
4. The rest of the run is judged against the stored values.

A change during a run is the same command on a named calibration set, giving rows valid from that visit. The
command reads and writes qadb only, and needs no LSST stack.

#### After a change of limit

Verdicts are stored, so a change to `CHECKS` does not reach frames already loaded. `drpQa.py judge` judges the
stored numbers of a visit range again, with the limits and normal values as they are, and replaces the rows of
`qa_gate`:

```bash
python bin.src/drpQa.py judge -c qaActor/reductions --visit-range 152594 155519 [--dry-run]
```

`--dry-run` prints the counts and writes nothing. It reads and writes qadb only.

### Twilights

A twilight is the sky flat behind the screen response, and is judged against the other exposures of its
sequence, minutes apart (`pfs.drp.qa.metrics.twilight`): no calibration enters. `twilightFluxQa` stores each lit
fiber's flux per image. Once the sequence has finished and every visit of it has that table, `drpQa.py load`
measures the sequence, stores the result in `twilight_qa` and judges every exposure of it, those loaded earlier
included. It finds the sequence in the opdb (`--opdb-host`); without an opdb, and until the sequence is complete,
a twilight image is `UNKNOWN`.

- The level of each detector (`twilightLevelOffset`) is judged on every exposure.
- The residual scatter beyond noise (`twilightResidRms`) and the deepest coherent patch (`twilightPatch`) are
  measured on exposures bright enough to be flats: a median b-arm S/N of 15 per pixel or more. A fainter one is
  `tooFaint` and judged on its level alone.
- The n arm is not judged.
- Anything that stays the same through a sequence cancels, whether a pattern on the focal plane or a colour
  change uniform across it.

The three limits are provisional, from 16 sequences of 2025-03 to 2026-09.

### Known faults

`tests/metrics/test_knownFaults.py` holds a table of known faults (a defocused spectrograph, offsets from a
calibration built later, obstructed fibers, twilight level steps, a wrong line list) on stored numbers of
calibration and engineering visits. Each must reach its verdict, and the frames known to be good must not fail.
The rules for adding a check are in [`docs/qa-principles.md`](docs/qa-principles.md).

## Installation

`drp_qa` is a `pyproject.toml`-based package with no compiled components, so there is nothing to build:

```bash
pip install -e .          # or: uv sync
```

Within the LSST stack, EUPS setup still works and is the usual route — `drp_stella`
must be set up first:

```bash
source /path/to/stack/loadLSST.bash
setup -r ../drp_stella
setup -r .
```

`ups/drp_qa.table` only manipulates `PATH`/`PYTHONPATH`; there is no SCons build step. The `bin/` directory that SCons
used to generate is therefore not created, and the scripts under `bin.src/` are invoked directly
(see [Command-line tools](#command-line-tools)).

### Development

```bash
ruff format .          # formatting
ruff check --fix .     # linting and import sorting
pytest tests/
```

Ruff configuration, pytest configuration, and package metadata all live in
`pyproject.toml`; there are no standalone per-tool config files.

## QA Pipeline

The QA pipelines is located at `pipelines/drpQA.yaml`, which runs all of the QA tasks.

> Note: individual tasks can be specified by using the `pipelines/drpQA.yaml#extractionQA`
> syntax.
>
See [documentation](https://pipelines.lsst.io/modules/lsst.pipe.base/creating-a-pipeline.html#command-line-options-for-running-pipelines)
> for details.

Also see the example notebook [`examples/QA Pipelines.ipynb`](examples/QA%20Pipelines.ipynb).

`drpQA.yaml` currently wires up `dmLineResiduals`, `extractionQa`, `extractionQaCombined`, `imageQualityQa`,
`twilightFluxQa` and `reductionStats`. The
remaining tasks below are implemented and importable
but are not registered in the pipeline; run them by referencing their task class directly.

### Tasks

#### `dmLineResiduals`

Per detector, measures every line of `lines` against two references (`reference`): `detectorMap_calib` (`calib`), the
calibration the visit is reduced against, whose offset is drift; and the visit's own `detectorMap` (`visit`), adjusted
to these lines, whose `RESERVED` lines test how well it predicts lines it was not fitted to, as it must on a science
frame. The lines are those the visit's detectorMap fit marked `DETECTORMAP_USED` or `DETECTORMAP_RESERVED`, less
`BAD` ones, with no other selection or clipping; trace centroids are kept on arcs. When the fit marked none, every
good line is measured, as `UNFITTED`. Trace centroids measure x, lamp and sky lines x and y, measured minus reference.
Each row carries the frame's sequence type as read (`seqType`, the raw header's `W_SEQTYP`; the pfsConfig header
stands in when the raw's lacks the card), the observation type it gives (`obsType`, as `imageQualityQa` classifies
it: `trace` for a quartz, `arc`, `twilight`, ...) and the arms the visit read (`cameraSet`).

Per reference, line species and line set (`statusType`: `BOTH`, `USED`, `RESERVED`, or `UNFITTED`): the median and
robust RMS of the x and y residuals in pixels, the median y residual in km/s (`medianDeltaYKms`), `nLines` and
`linesPerFiber`. A species with fewer than `minLines` lines is not measured. In km/s, each line's y residual is
multiplied by `c × dispersion / wavelength`, with the reference detectorMap's dispersion at that line, before the
median is taken; the value is positive to the red. Trace centroids have none.

The task stores numbers only. Which of them are judged is under [The checks](#the-checks). The weighted RMS and
the softening are drp_stella's, in `iqQaMetrics` and `iqQaSpeciesMetrics`, not recomputed. The measurement is in
the stack-free `pfs.drp.qa.metrics.lineResiduals`. No plot is drawn as the task runs: plot `dmLineResidualData`
afterwards with `pfs.drp.qa.plotting.dmResiduals.plotDetectorResiduals` (the former `dmResiduals` 1D and 2D views,
per detector).

It also runs behind drp_stella's `reduceExposure`, measured by a separate `drpQA.yaml` pass, for
[redoing a run](#redoing-a-run) and `drpQa.py calib detectorMaps`.

##### Options

- `minLines`: fewest lines a species needs to be measured. Default `10`.
- `lineFlags`: `ReferenceLineStatus` names that exclude a line. Default `["BAD"]`.
- `maxTraceRowsPerFiber`: most `USED`, and most `RESERVED`, trace rows per fiber stored in `dmLineResidualData`,
  evenly spaced in y; `0` for all. Default `100`. Lamp and sky lines and `UNFITTED` rows are always stored; the
  statistics use every line, so a trace statistic recomputed from the table is an estimate.

##### Outputs

| DataSet Type            | Dimensions                             | Description                                                                                                       |
|-------------------------|----------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| `dmLineResidualMetrics` | `instrument, visit, arm, spectrograph` | Long format: one row per reference, species, `statusType` and metric, with `cameraSet`, `obsType` and `seqType`.  |
| `dmLineResidualSummary` | `instrument, visit, arm, spectrograph` | One row: `cameraSet`, `obsType`, `seqType`, `fitted`, `nSpecies`, `nSpeciesMeasured`, and the calibration used.   |
| `dmLineResidualData`    | `instrument, visit, arm, spectrograph` | One row per line measured (`USED` and `RESERVED` traces sampled), with `dxCalib`, `dyCalib`, `dxVisit`, `dyVisit` in pixels and `dyKmsCalib`, `dyKmsVisit` in km/s. |

##### Coming from `dmResiduals`

`dmResiduals` and `dmCombinedResiduals` were retired on 2026-10-22. Where their outputs went:

| Before                                            | Now                                                                                                      |
|---------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| `dmQaResidualStats`, a row per `status_type` and species | `dmLineResidualMetrics`, long format; `lineResiduals.wideResiduals` gives a column per metric. `reference` `visit` is what `dmResiduals` measured against. |
| `spatial.median`, `spatial.robustRms`             | `medianDeltaX`, `robustRmsDeltaX`                                                                        |
| `wavelength.median`, `wavelength.robustRms`       | `medianDeltaY`, `robustRmsDeltaY`                                                                        |
| `weightedRms`, `softenFit`                        | not recomputed: drp_stella's own, in `iqQaSpeciesMetrics`                                                |
| `num_lines`, per fiber                            | `nLines` (lines of the species) and `linesPerFiber`                                                      |
| `dmQaResidualData`                                | `dmLineResidualData`, with a residual against each reference                                             |
| `dmQaResidualPlot`                                | nothing per quantum: `plotting.dmResiduals.plotDetectorResiduals` draws it from `dmLineResidualData` after the fact |
| `dmQaDetectorStats`, `dmQaCombinedResidualPlot`   | none; `pfs.drp.qa.metrics.readers.exportMetrics` writes a collection's tables to parquet                 |

#### `imageQualityQa`

Measures image quality (FWHM), spatial flexure, and arc-line flag rates on a per-detector quantum
`(instrument, visit, arm, spectrograph)`. The task classifies each visit by reading FITS headers (`W_SEQTYP`,
`W_SEQNAM`) and routes it to the appropriate measurement path. When `reduceExposure` logs are available it also folds
ISR, cosmic-ray, and `fitDetectorMap` statistics into the metrics table.

The task writes numbers only: no plot and no verdict. Which of them are judged is under
[The checks](#the-checks).

##### Inputs

| Connection          | Dataset              | Required    | Description                                                                                                                                                                                                                 |
|---------------------|----------------------|-------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `arcLines`          | `lines`              | Yes         | Per-line arc emission measurements from `fitDetectorMap`, including second moments (`ixx`/`iyy`), flux, flags, and species.                                                                                                 |
| `detectorMap`       | `detectorMap`        | Yes         | Adjusted mapping from `(fiberId, wavelength)` to detector `(x, y)`. Used to enrich arc lines with wavelength and trace position.                                                                                            |
| `fiberProfiles`     | `fiberProfiles`      | Yes (calib) | Stored fiber profile shapes. Used as a last-resort fallback to derive trace-width FWHM when neither arc lines nor a calexp are available.                                                                                   |
| `detectorMapCalib`  | `detectorMap_calib`  | Yes (calib) | Static, pre-adjustment detectorMap. Differencing its `xCenter` against the measured fiber positions gives the flexure diagnostic `dxCenter`.                                                                                |
| `calexp`            | `calexp`             | No          | Post-ISR calibrated image. When present, trace widths are measured directly from its pixels (each fiber fitted with its neighbours) — the primary path for trace/quartz visits and a fallback for sparse arc visits.        |
| `pfsConfig`         | `pfsConfig`          | No          | Fiber configuration for the visit. When provided alongside `calexp`, restricts FWHM measurement to `FLUXSTD+GOOD` fibers to avoid contamination from sky fibers. Also supplies `W_SEQTYP` metadata when `calexp` is absent. |
| `isrLog`            | `isr_log`            | No          | ISR task log. Parsed for bad-pixel counts and runtime.                                                                                                                                                                      |
| `cosmicrayLog`      | `cosmicray_log`      | No          | Cosmic-ray task log. Parsed for CR counts, affected pixels, and runtime.                                                                                                                                                    |
| `reduceExposureLog` | `reduceExposure_log` | No          | `reduceExposure` log. Parsed for `fitDetectorMap` chi², RMS, softening, per-species and per-fiber statistics.                                                                                                               |

All five optional connections are declared `minimum=0`, so the task still runs when they are absent from the input
collection.

##### Measurement Paths

The task classifies each visit from the `W_SEQTYP` FITS header and selects the best available measurement path in
descending preference order:

| Visit type                                        | Primary path                                                           | Fallback                                                               |
|---------------------------------------------------|------------------------------------------------------------------------|------------------------------------------------------------------------|
| Regular arc (`scienceArc`, all fibers)            | Arc-line second moments (`ixx`/`iyy` → FWHM)                           | `calexp` trace widths if `nGoodLines < minGoodLines`                   |
| IIS arc (`scienceArc`, 16 engineering fibers)      | Arc-line second moments on the engineering fibers                      | `calexp` trace widths of those fibers if `nGoodLines < minGoodLines`   |
| Regular trace/quartz (`scienceTrace`, all fibers) | `calexp` trace widths                                                  | Fiber profile calibration widths if the `calexp` is absent or unusable |
| IIS trace/quartz (`scienceTrace`, 16 eng. fibers) | `calexp` trace widths of the engineering fibers                        | Fiber profile calibration widths if the `calexp` is absent or unusable |
| Science / all-sky (`scienceObject*`)              | `calexp` trace widths of `FLUXSTD+GOOD` fibers                         | Sparse if FLUXSTD good fraction < `minFluxstdGoodFrac`                 |
| Unknown (`W_SEQTYP` absent)                       | Heuristic: arc lines if sufficient, else `calexp`, else fiber profiles | —                                                                      |

For arc visits, FWHM is computed as the Gaussian-equivalent width `2√(2 ln 2) × σ` from the second moments of each
arc-line profile. On the calexp, every `profileYStride`-th row is fitted with `pfs.drp.qa.crossDispersion`: each fiber
jointly with its neighbours, as pixel-integrated Gaussians sharing one width, plus a background, with no aperture
(fibers are 6.17 px apart). The `fiberProfiles` fallback reads each profile's width at half its maximum. Every FWHM
includes the pixel response, as the arc-line moments do; `fwhmIntrinsic` in the per-line data leaves it out.

The PFS trace profile is not Gaussian, so these readings were chosen by comparing them on real quartz
([`docs/trace-widths.ipynb`](docs/trace-widths.ipynb)): the joint fit recovers the profile's half-maximum
width, a Gaussian fitted to the profile understates it by 8–10 %, and drp_stella's second moment
(`calculateStatistics().width`) varies between detectors whose profiles agree.

##### What the Metrics Tell Us

- **`medFwhm`** — Median FWHM in pixels across all good measurements for the detector quantum. Reflects the
  cross-dispersion width of the fiber PSF. Typical values (Run25) are 2.5–3.2 px on arcs and 3.1–3.4 px on quartz;
  SM1 defocused in Run27 read 4.1–4.5 px on quartz. Judged on arcs, quartz and engineering-fiber frames (`width`).
- **`medDxCenter`** / **`dxCenterRms`** — Median and scatter of the spatial offset of the measured fiber positions
  from the static calibration detectorMap (measured minus calibration, as drp_stella's residuals), in pixels. This is a flexure diagnostic: a large `|medDxCenter|` means
  the whole detector has shifted relative to the calibration, while a large `dxCenterRms` at small median suggests a
  distortion rather than a bulk shift. `NaN` when no `detectorMap_calib` is available. `medDxCenter` is judged on
  engineering-fiber frames (`traceCentreOffset`); on other frames `dmLineResiduals`' offsets are.
- **`pctFlagged`** — Percentage of arc lines flagged by `fitDetectorMap` (below S/N threshold or otherwise rejected).
  High flag rates on b-arm Ar/Xe/Kr arcs are expected (lamp physics — those species have very few bright lines in the
  blue) and do not indicate an optical problem.
  `pctFlagged` is set to `NaN` for sparse visits and science/FLUXSTD paths where the flag rate reflects
  exposure depth rather than optical quality. Not judged.
- **Flag breakdown** — When `pctFlagged` is finite, the same rejections are broken out by
  `ReferenceLineStatus` bit: `pctNotVisible`, `pctBlend`, `pctSuspect`, `pctRejected`,
  `pctBroad`. On the arc-line path two measurement-level categories are added:
  `pctLowSN` (flagged with no flux measured — the fit never got that far) and `pctMeasFail`
  (flagged despite a finite flux — a centroid or photometry failure). The split matters:
  `pctLowSN` is usually lamp physics, `pctMeasFail` usually is not.
- **`nLines`** — Rows of the `lines` dataset, whichever path measures the FWHM: a row for every line of the
  lamp's list on every `GOOD` fiber, flagged when not measured, and the trace centroids `fitDetectorMap` found,
  on an arc as on a quartz. Not judged: it follows how many fibers the design lights, and on an arc the trace
  centroids, whose number follows the illumination and the pipeline rather than the lamp.
- **Saturation and line flux** — Measured, not judged. `pctSaturatedPixels` is the percentage of `SAT` pixels
  among those the lit fibers' traces cover (7 columns about each trace centre, every row); `nSaturatedLines` counts
  the lamp or sky lines on lit fibers with a `SAT` pixel within one pixel of where the `detectorMap` puts them
  (not the measured centroid: drp_stella's line finder skips `SAT` pixels). It counts rows of `lines`, one per
  line-list entry and fiber, so two entries that fall on the same saturated pixels (Kr 810.625 and 810.659 nm) count
  as two. The reference is the detector's own
  saturation level, which ISR marks in the calexp's `SAT` plane; both are null without a calexp.
  Per species, in `iqQaSpeciesMetrics`: `nSaturatedLines` again, and `medLineFlux` and `robustRmsLineFlux` over
  the species' good lines (unflagged, no bad status bit, finite flux; `nFluxLines` of them). The flux is
  `lines`' own, in the calexp's units and not per second. Within one image a species' lines span orders of
  magnitude, so these say nothing about the lamp alone: they are the inputs to a comparison across visits of the
  same exposure time (`pfs.drp.qa.metrics.lineFlux`, `saturation`; both stack-free).
- **`linesPerFiber`** — The count that compares between frames: unflagged lamp lines per lit fiber on an arc,
  unflagged trace centroids per lit fiber on a quartz (about 4,160, one per detector row); `NaN` on other frames or
  without a pfsConfig.
  A design that lights one fiber group (a *shaka* exposure: every fourth cobra, the others parked behind their black
  dots; see `docs/qa-domain-notes.md`) reads like a full slit;
  an obstructed frame, lit by its design but dim, reads low. On Run30's daily neon, a one-group arc measures
  the same lines on each lit fiber as a fully lit one. Judged on arcs and quartz, those lit through the
  engineering fibers included (`linesPerFiberArc`, `linesPerFiberQuartz`).
- **`nLitFibers`**, **`nFibers`** — The detector's fibers the pfsConfig lights (`fiberStatus` `GOOD`, engineering
  fibers excepted: the only ones `lines` has rows for), and those it lights or hides behind a black dot
  (`BLACKSPOT`). `pctFlagged` on the arc-line path is taken over the lamp lines of the lit fibers, and the calexp
  trace width over the lit fibers. **`nTraceRows`** counts the trace centroids in `lines`.
- **`traceOnly`** — `True` when FWHM comes from fiber profile calibration widths rather than live measurements; these
  values reflect the calibration epoch, not the current visit, so `medFwhm` then counts as not measured: it is
  not judged and enters no normal value. `pctFlagged` is `NaN`. A quartz falls back to them whenever its calexp
  gives no usable measurement.
- **`obsType`** / **`seqType`** / **`seqName`** / **`illumination`** / **`lamps`** — Which measurement was made
  (`arc`, `trace`, `science`, `allsky`, `twilight`, `dark`, `bias`, or `unknown` for a frame with no measurement of
  its own), the raw `W_SEQTYP` and `W_SEQNAM` strings (e.g. `"scienceArc"`, `"Arc: HgCd"`) it was derived from,
  `full` (the science fibers) or `iis` (the 16 engineering fibers), and the lamps the lamp headers say were lit
  (obs_pfs's names joined by `+`: `Ne`, `Kr_eng`; empty when none). Twilight, dark and bias frames are not
  measured. The gate works out the frame type from `seqType`, `seqName` and `illumination`, and the lamp of a
  normal value from `lamps`, so a change of classification is applied to stored rows without the tasks.

##### Options

- `imageQualityQa:minGoodLines`: Minimum good arc-line measurements to trust the arc path. Default `10`.
- `imageQualityQa:minPeakSN`: Minimum significance of a calexp trace (fitted flux over its error). Default `5.0`.
- `imageQualityQa:maxCalexpFlagRate`: Max fraction of bad calexp samples before rejecting the calexp path. Default
  `0.5`.
- `imageQualityQa:minFluxstdGoodFrac`: Min fraction of good FLUXSTD samples for the stellar calexp path. Default `0.10`.
- `imageQualityQa:profileHalfWidth`: Deprecated and ignored; the calexp width uses no aperture.
- `imageQualityQa:profileYStride`: Row sampling interval (pixels) for calexp trace widths. Default `100` (about 40
  rows); the fit's cost is proportional to the rows.
- `imageQualityQa:doWriteLineData`: Write `iqQaData`. Default `False`.

##### Outputs

| DataSet Type  | Dimensions                             | Description                                                                                                                                                                       |
|---------------|----------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `iqQaData`    | `instrument, visit, arm, spectrograph` | Only with `doWriteLineData` (default off). Per-line or per-trace-sample measurements: `fiberId`, `x`, `y`, `lam`, `fwhm`, `fwhmIntrinsic` (calexp only), `theta`, `dxCenter`, `flux`, `fluxErr`, `flag`, `traceOnly`, `peakRatio`, `snr` (calexp only), `status`, plus `visit`/`arm`/`spectrograph`. |
| `iqQaMetrics` | `instrument, visit, arm, spectrograph` | Single-row summary; see below.                                                                                                                                                    |
| `iqQaSpeciesMetrics` | `instrument, visit, arm, spectrograph` | Per-species `fitDetectorMap` statistics from the `reduceExposure` log, one row per species and metric: `visit`, `arm`, `spectrograph`, `description` (line species, e.g. `NeI`, or `Trace`), `metric` (`fitXRms`, `fitYRms`: weighted RMS; `fitXSoften`, `fitYSoften`: softening), `value`. Also, measured from `lines` on lit fibers, each species' `medLineFlux`, `robustRmsLineFlux`, `nFluxLines` and (with a calexp) `nSaturatedLines`; see *Saturation and line flux*. |

`iqQaMetrics` columns, by group:

- **Identity** — `visit`, `arm`, `spectrograph`, `obsType`, `illumination`, `seqName`, `seqType`, `lamps`,
  `calexpRun` (the RUN
  collection of the calexp measured, whose `pfsArm` records the reducing pipeline; null without a calexp)
- **Image quality** — `medFwhm`, `medDxCenter`, `dxCenterRms`, `pctFlagged`, `nLines`, `linesPerFiber`,
  `nLitFibers`, `nFibers`, `nTraceRows`, `traceOnly`
- **Saturation** (null without a calexp) — `nSaturatedLines`, `pctSaturatedPixels`
- **Flag breakdown** (only when `pctFlagged` is finite) — `pctNotVisible`, `pctBlend`,
  `pctSuspect`, `pctRejected`, `pctBroad`, and on the arc-line path `pctLowSN`, `pctMeasFail`
- **Log-derived** (zero/`NaN` when the corresponding log is absent) — `isrBadPixels`,
  `isrTime`, `cosmicRayCount`, `cosmicRayPixels`, `cosmicRayTime`, `reduceExposureTime`
- **`fitDetectorMap` statistics** — `fitChi2`, `fitDof`, `fitXRms`, `fitYRms`, `fitXSoften`,
  `fitYSoften`, `fitNLines`, `fitTotalLines`, the matching `fitReserved*` columns for the reserved-line sample,
  `fitTraceXRms`, `fitTraceYRms`; the per-species values are in `iqQaSpeciesMetrics`
- **Per-fiber arrays** — `fiberIds`, `fiberXRms`, `fiberYRms`, `fiberNLines`

There is no verdict column and no `iqQaPlot` output.

#### `extractionQa`

Determines the quality of the fiber extraction.

##### Options

- `extractionQa:fiberWidth`: Half width of a fiber region (pix), default `3`.
- `extractionQa:plotMinChiMed`: Minimum median Chi to plot, default `-1.5`.
- `extractionQa:plotMaxChiMed`: Maximum median Chi to plot, default `1.5`.
- `extractionQa:plotMinChiStd`: Minimum standard deviation of Chi to plot, default `0.0`.
- `extractionQa:plotMaxChiStd`: Maximum standard deviation of Chi to plot, default `3.5`.
- `extractionQa:plotMinChiAtPeak`: Minimum Chi at peak to plot, default `-1.5`.
- `extractionQa:plotMaxChiAtPeak`: Maximum Chi at peak to plot, default `1.5`.
- `extractionQa:plotMinResFrac`: Minimum residual fraction, default `-5.0`.
- `extractionQa:plotMaxResFrac`: Maximum residual fraction, default `5.0`.
- `extractionQa:plotHistRangeScale`: The scale factor for the Chi histogram range, default `1.5`.
- `extractionQa:plotHistNbin`: The number of bins for the Chi histogram, default `100`.
- `extractionQa:targetType`: Target type for which to calculate statistics, default `["^ENGINEERING"]`.
- `extractionQa:figureDpi`: Resolution of plot for residual, default `72`.

##### Outputs

| DataSet Type        | Dimensions                             | Description                                                                                                                                                 |
|---------------------|----------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `extQaStats`        | `instrument, visit, arm, spectrograph` | Results of the residual analysis of extraction against fiberId are plotted (Chi_median, Chi_stddev, Chi_atProfilePeak, residual_fraction).                  |
| `extQaImage`        | `instrument, visit, arm, spectrograph` | Summary plot for 2D residual, chi, etc. (p.1),  2D image of chi (p.2), zoom-in of the chi image (p.3), and the histogram of residual fraction and chi (p.4) |
| `extQaImage_pickle` | `instrument, visit, arm, spectrograph` | Statistics of the residual analysis.                                                                                                                        |

#### `extractionQaCombined`

##### Options

- `extractionQaCombined:plotMinChiMed`: Minimum median Chi to plot, default `-1.5`.
- `extractionQaCombined:plotMaxChiMed`: Maximum median Chi to plot, default `1.5`.
- `extractionQaCombined:plotMinChiStd`: Minimum standard deviation of Chi to plot, default `0.0`.
- `extractionQaCombined:plotMaxChiStd`: Maximum standard deviation of Chi to plot, default `3.5`.
- `extractionQaCombined:plotMinChiAtPeak`: Minimum Chi at peak to plot, default `-1.5`.
- `extractionQaCombined:plotMaxChiAtPeak`: Maximum Chi at peak to plot, default `1.5`.
- `extractionQaCombined:plotMinResFrac`: Minimum residual fraction, default `-5.0`.
- `extractionQaCombined:plotMaxResFrac`: Maximum residual fraction, default `5.0`.
- `extractionQaCombined:targetType`: Target type for which to calculate statistics, default `["^ENGINEERING"]`.
- `extractionQaCombined:figureDpi`: Resolution of plot for residual, default `72`.
- `extractionQaCombined:footnoteSize`: Fontsize of the footnote, default `9`.

##### Outputs

| DataSet Type         | Dimensions               | Description                                                                                                                    |
|----------------------|--------------------------|--------------------------------------------------------------------------------------------------------------------------------|
| `extQaStatsCombined` | `instrument, visit, arm` | Results of the residual analysis of extraction plotted against fiberId for all spectrographs (left) and PFI positions (right). |

#### `twilightFluxQa`

Per detector of a twilight (a `scienceObject` whose `W_SEQNAM` starts "Twilight"), stores `twilightFiberFlux`:
each lit fiber's median flux / norm over the arm's window, its S/N, good and saturated pixels, and focal-plane
position, with the sequence id (`W_SEQID`). It judges nothing: a twilight is judged against the other
exposures of its sequence, which one quantum cannot see. `drpQa.py load` measures and judges the sequence once it
is complete (see [Twilights](#twilights)). Any other visit is skipped from the raw header (the
pfsConfig's standing in) before its pfsArm is read, so running it on every visit costs the header and the pfsConfig.
Raws without those cards (before 2025-11) need `assumeTwilight` and a data query selecting the twilights.

#### `fiberProfilesQa`

Per detector, measures the `fiberProfiles` calibration the collections resolve for a visit
(`pfs.drp.qa.metrics.fiberProfiles`) and stores numbers only. A calibration is built once a run, and that is
when it is measured: the task is not in `drpQA.yaml`, and no image is judged on it. It has a pipeline of its
own, `pipelines/fiberProfilesQa.yaml`, which `drpQa.py calib fiberProfiles` runs on a candidate calibration before it
is certified (see
[Checking fiber profiles before they are certified](#checking-fiber-profiles-before-they-are-certified)).

- `fiberProfilesQaFibers`, one row per fiber: the profile's width at half maximum, core centroid, wing fraction
  (the share of its light 4 px or more from the center), highest wing value, lowest value and swath-to-swath
  variation; `wingExcess` and `fwhmExcess`, the wing fraction and width minus their median over the fibers
  beside it on the slit; and `replaced` with its `donors`, for a profile that is the mean of two to four nearby
  fibers' profiles. drp_stella stores such a copy for a fiber it has no trustworthy measurement of, and the
  calibration does not mark it: a copy inherits whatever its donors carry, and it is left out of the
  neighbours a measured profile is set against.
- `fiberProfilesQaMetrics`, long format: `nProfiles`, `nMissing` (against the pfsConfig's fibers, engineering
  fibers apart), `nPlaceholder`, `nReplaced`, `nUnmeasured`, `medProfileFwhm`, `medWingFrac`, `medVariation`, `maxWingExcess`
  and `maxAbsFwhmExcess` over the measured profiles, `maxWingExcessReplaced` over the copies, and
  `minProfileValue`.
- `fiberProfilesQaSwaths`, one row per swath of each fiber: drp_stella's own statistics
  (`FiberProfile.calculateStatistics`: `centroid`, `width`, `min`, `max`, `skew`, `r90`, `wingFrac`,
  `variation`), with the swath's place up the detector (`swath`) and the detector row at its middle (`row`).
  They are drp_stella's definitions, kept because the people who certify a calibration read them: its width is
  a second moment and its wings start 3 px from the center, so they are not the `fwhm` and `wingFrac` of the
  per-fiber table.

With a candidate calibration's collection first in the inputs, it is the candidate that is measured.
`calibVisit0` in every table says which calibration a row is of, and `calibRun` the Butler RUN it was read from.
The visit may be of any type: it gives the date the calibration is resolved at, the fiber configuration and the
detectors it exposed.

#### `fiberNormsQa`

Plot the fiber normalization for the given detector and visit.

##### Options

- `fiberNormsQa:plotLower`: Lower bound for plot (standard deviations from median), default 2.5.
- `fiberNormsQa:plotUpper`: Upper bound for plot (standard deviations from median), default 2.5.

##### Outputs

| DataSet Type     | Dimensions               | Description                                   |
|------------------|--------------------------|-----------------------------------------------|
| `fiberNormsPlot` | `instrument, visit, arm` | Plot of the fiber normalizations for a visit. |

#### `fluxCalQa`

##### Options

- `fluxCalQa:filterSet`: Filter set to use, default `ps1`.
- `fluxCalQa:includeFakeJ`: Include the fake narrow J filter, default `True`.
- `fluxCalQa:fakeJoffset`: Offset from the ps1 bands for the fake narrow J, default `0.054`.
- `fluxCalQa:diffFilter`: Filter to use for the color magnitude difference, default `g_ps1`.
- `fluxCalQa:doAnonymize`: Mask sensitive information in the plot, default `True`.

##### Outputs

| DataSet Type         | Dimensions          | Description                                        |
|----------------------|---------------------|----------------------------------------------------|
| `fluxCalStats`       | `instrument, visit` | Statistics of the flux calibration analysis.       |
| `fluxCalMagDiffPlot` | `instrument, visit` | Plot of the flux calibration magnitude difference. |

#### `skySubtractionQa`

There are two tasks in the Sky Subtraction QA, the `skyArmSubtractionQa` and `skySubtractionQa`. The
`skyArmSubtractionQa` task is used to subtract the sky from the spectra of each arm and the `skySubtractionQa` task is
used to plot the results of the sky subtraction for the entire visit.

##### Options

If config options are not passed, the default values come from `mergeArms_config.fitSkyModel`.

- `skyArmSubtractionQa:blockSize`: Block size for the sky subtraction, default `None`.
- `skyArmSubtractionQa:rejIterations`: Number of rejection iterations, default `None`.
- `skyArmSubtractionQa:rejThreshold`: Rejection threshold, default `None`.
- `skyArmSubtractionQa:oversample`: Oversampling factor, default `None`.
- `skyArmSubtractionQa:mask`: Mask types to use, default `None`.

##### Outputs

| DataSet Type           | Dimensions               | Description                                                                                 |
|------------------------|--------------------------|---------------------------------------------------------------------------------------------| 
| `skySubtractionQaPlot` | `instrument, visit, arm` | PDF of various plots related to sky subtraction <br/>built from all the arms for the visit. |

## LAM1D QA

`python/pfs/drp/qa/lam1d/lam1dQa.py` checks the outputs of LAM1D, the 1D redshift pipeline, for one run. It reads
the `pfsCoZcandidates` file of every `{catId}_{objGroup}` folder in a LAM1D output directory, keeps the best
candidate of each class by `cRank`, removes sky fibres, and runs two QAs in one pass:

- **Redshift QA (GALAXY, QSO)** — objects are matched on the sky (1 arcsec) to a spec-z catalog. A redshift
  matches when `|Δz| ≤ 0.01` for galaxies and `≤ 0.02` for QSOs; the plots and rates use objects whose catalog
  type agrees with the LAM1D class. Spectra of representative mismatches, chosen by KMeans, are read from the
  matching 2D coadds through the Butler.
- **Stellar velocity QA (STAR)** — objects are matched to an RV catalog. LAM1D stars with a catalog RV error of
  at most 5 km/s are compared, and a velocity matches when `|Δv| ≤ 15` km/s; the median Δv and its NMAD are
  reported.

It is a script, not a `PipelineTask`, and needs the stack. Run it on a server with the LAM1D outputs and the
data store:

```bash
python python/pfs/drp/qa/lam1d/lam1dQa.py \
    --lam1d-run-dir /lfs_pfs/Subaru/PFS/1d/lam1d/run29/20261102/brn_400_960_stellar_output \
    --drp2d-dir /lfs_pfs/Subaru/PFS/data/datastore_20260226 \
    --collections PFS/science/run29/coadd.20261102 \
    --combination brn_run29 \
    --qa-output-dir .
```

| Option | Meaning |
|---|---|
| `--lam1d-run-dir` | LAM1D output directory, `{lam1d_root}/{run_name}/{rerun}/{output_dir}` |
| `--drp2d-dir` | Butler repository of the matching 2D data |
| `--collections` | Butler collection holding the coadds |
| `--combination` | `pfsCoadd` combination, e.g. `brn_run29` |
| `--qa-output-dir` | Where the outputs are written, created if missing (default: the current directory) |

The catalog paths and match limits are set at the top of the script. It checks the LAM1D directory, the Butler
repository, the collection and the combination before reading anything, and stops with the reason if one fails.
The outputs are named `{run_tag}_...`, where `run_tag` joins the last three folders of `--lam1d-run-dir`:

| File | Contents |
|---|---|
| `{run_tag}_all_lam1d.csv` | Every LAM1D object |
| `{run_tag}_galqso_catalog_matched.csv` | Objects matched to the spec-z catalog |
| `{run_tag}_galqso_redshift_qa.pdf` | LAM1D vs catalog redshift, and Δz vs r-band magnitude |
| `{run_tag}_galqso_unmatched_spectra.pdf` | Spectra of representative redshift mismatches |
| `{run_tag}_star_catalog_matched.csv` | Objects matched to the RV catalog, before the RV error cut |
| `{run_tag}_star_velocity_qa.pdf` | LAM1D vs catalog radial velocity, and Δv vs r-band magnitude |

## Guider tools

`pfs.drp.qa.guiders` analyses the AG (guider) cameras' data in notebooks: guide errors, the boresight and
per-camera models, drift, focus and image sizes. It replaces `pfs.drp.stella.utils.guiders`, and needs `pfs_utils`
but not the LSST stack.

- `queries` reads the opdb (and, for INST-PA and early M2_OFF3, a butler). It is the only module that does.
- `analysis` fits and averages; `plotting` draws. Both take DataFrames and return their results, leaving their
  inputs alone.
- `coordinates` holds the conventions: positions in hardware coordinates, offsets as a center minus a named
  reference in microns, units in the column names. 1 AG pixel is 13 µm, or 0.14 arcsec.

```python
from pfs.drp.qa.guiders import analysis, plotting, queries
from pfs.utils.database.opdb import OpDB

opdb = OpDB(host="pfsa-db", user="public_user")
agcData = queries.readAgcData(opdb, range(148284, 148292))

plotting.showAgcErrorsForVisits(agcData)

fit = analysis.fitGuiderModel(agcData, analysis.GuiderFitConfig(maxGuideError_um=100))
plotting.showGuiderErrors(fit, plotting.GuiderPlotConfig(guideStarFrac=0.3))

plotting.plotFocus(agcData, plotBy="agc_exposure_id", showFocusSets=True)
```

Each plot draws on a new figure, or on the `fig`, `ax` or `axes` it is given, and returns a `GuiderPlot` holding
the figure, its panels, the artists and the colorbars. Given the `colorbars` of an earlier call, it updates them,
so a figure can be redrawn in place. The notebook [`docs/guider-plots.ipynb`](docs/guider-plots.ipynb) describes
each plot (what it shows, where its data come from, how to read it and what to look for) beside an annotated sample.
It runs on the tests' AG data or, with `USE_OPDB = True`, on the opdb, where it also checks the readers and fits the
plots don't use.

Coming from drp_stella ([`docs/guiders-migration.ipynb`](docs/guiders-migration.ipynb) runs each of its calls
beside the replacement):

- Fit, then plot. `GuiderConfig` is split into `analysis.GuiderFitConfig` and `plotting.GuiderPlotConfig`.
  drp_stella's `estimateGuideErrors(plot=True)`, `plotDriftRate` and `compareAGCPfsUtils` become
  `analysis.estimateGuideErrors`, `analysis.fitDriftRate` and `analysis.comparePfsUtilsPositions`, whose results
  `plotting.plotGuideErrors`, `plotting.plotDriftRate` and `plotting.plotPfsUtilsComparison` draw.
- The plots take AG data, not an opdb connection. Cameras are `agcCameraIds`, 0-5, rather than `AGC`, 1-6, and the
  cursor readout takes design names by visit (`designNames`).
- The readers become `queries.readAgcData`; `compat` keeps their names, deprecated.

A raster scan visit holds two pointings: once its shutters close, the telescope moves to the next position. The
`boresight` reference, and the plots using it, are only right for its shutter-open rows (`shutter_open == 1`).

### End-of-run report

`drpQa.py ag` reports how the AG cameras and the guide loop did over an observing run, so
problems are caught once the run is over. The runs are the same ones `redo` uses
([`observingRuns.yaml`](python/pfs/drp/qa/comparison/data/observingRuns.yaml)).

```bash
python bin.src/drpQa.py ag fetch --period run30   # the opdb, once: ~10 MB, a few seconds
python bin.src/drpQa.py ag report --period run30 --title "Run 30" [--notes notes.md]
```

`fetch` reads six aggregated tables (`queries.readAgRun`, the matches on a 4×4 grid over each detector among them) into `~/.cache/drp_qa/agRun/opdb/`; `report` writes
`<period>/report.md`, its figures and `metrics.json` from them, without the database. The report opens with its
flags, then a camera-presence map, AG1/3/5 against AG2/4/6, the settled guiding of each science visit, focus and
acquisition, and a section per camera: its flags, and its matched stars, FWHM per detector half, focus against the
others, presence, clusters of rejected matches and position-model error, night by night. Cameras are shown and compared by group, AG1/3/5 and
AG2/4/6: they are wired and placed separately, and can fail together (Run 30 lost AG1/3/5 after 2026-09-08).

What it flags (`runAnalysis.RunConfig` holds the numbers):

- **A camera that matched no star** in 30 or more consecutive AG exposures, among those in which some camera
  matched one and its design had 3 or more guide stars brighter than mag 20 there (fewer may well go
  undetected), and whether it detected anything at all.
- Guide frames rejected (INVALID_OFFSET), frames with no guide offset, and **offsets accepted from fewer than 3
  matched stars**, which the guider sends to the telescope while they are under `max_correction`.
- **Rejected matches clustered on one side of a detector**: detections paired with guide stars but not counted as
  good matches, whose mean position is far from the good ones', on that camera alone in its AG exposure. When a
  camera's position model is off, the matches far from where it fits best go first, always on the same side: AG3's
  top half in Run 29 visit 147728 (INSTRM-2982), a corner of AG4 in the same visit. Flagged at 2.5× the other
  cameras' median, with the clusters' mean direction and how consistent it is (Runs 29 and 30: AG3 toward ~115°,
  consistency 0.9; AG1 in Run 30).
- **A camera position model that is off**: a 2×2 fit, per night, of the good matches' residuals (measured minus
  expected position, less the camera's mean in each AG exposure, so the pointing drops out) against their position
  on the detector; quoted as the error 500 px from the centre and the direction it grows in. The residual is the guide fit's own: the detection through pfs_utils' `coordinates.det2dp` against the guide star through `Subaru_POPT2_PFS`, not the `CoordTransp` (`sky_pfi_ag`, `ag_pfimm_to_pixel`) chain that places guide stars in pfsDesign and pfsConfig. Flagged over 4 µm and
  1.5× the cameras' median (Runs 29 and 30: AG3 8 µm toward ~113°, the others 3–6 µm).
- Science visits whose settled jitter (frame-to-frame, after the first 5 frames) is over 3× the run's median, and
  cameras whose FWHM is 15% from the others'. The two detector halves focus differently by design, so their FWHM
  difference is plotted, not flagged.

The report holds science visit IDs and guiding statistics: keep it within the team.

## Redoing a run

`drpQa.py redo <run>` redoes an observing run (or its pre-run calibration period) with an updated pipeline, end
to end (`pfs.drp.qa.comparison`): it reads the run's visits from the opdb, reduces the raw frames, measures
them, loads the numbers into qadb, makes the run's normal values and compares them with the previous pipeline's,
judges every frame, and points at the dashboard for the run report. It runs on the processing host, where the
opdb, the Butler and qadb are all reachable, and writes no parquet and no report of its own.

- **The visits come from the opdb**, not from the hand-written run summaries: every SpS visit between the
  period's dates, with its sequence, `cmd_str`, cameras, design, obslog notes and telescope status. The periods
  (each run's nights and its pre-run calibration nights, HST, a night running noon to noon) are in
  [`comparison/data/observingRuns.yaml`](python/pfs/drp/qa/comparison/data/observingRuns.yaml), derived from
  gaps in SpS activity.
- **Calibration or science is what the exposure is**, not when it was taken: every sequence type but
  `scienceObject` and `scienceObject_windowed` is a calibration, and those are science when their design has a
  science proposal. Twilight frames, dithers and telescope focus sweeps are on engineering designs, so they are
  calibrations.
- **Everything measurable is measured; the calibration recipe comes first.** `scienceArc` and `scienceTrace`
  visits are *gated*: their passes are planned and run first. Every other type the tasks can measure (science
  frames, engineering arcs, flats, fiber profiles, focus sweeps, windowed readouts, and the engineering
  sequences taken as an arc or trace: bootstraps, IIS `ImageQuality` frames, health checks, line checks and
  detectorMap tests, by sequence name) is *unvalidated*, in its own pass: a result out of the ordinary there
  may be what an engineering test expected. Biases and darks are listed only, unless `--biases-darks` asks for
  them; test exposures are always listed only.
- **Daily arcs and traces are told from sets.** A calibration *set* is 3 exposures per arc lamp and 10
  traces; one-visit sequences of its sequence group (`group_id`) belong to it. Another one-visit sequence is *daily* when
  its name recurs on 4 or more nights (from Run28, a neon arc and a trace, and IIS frames, each day, for drift), and
  a one-off *single* otherwise (positioner scans).
- **A bootstrap's arcs and traces are a cadence of their own**, *bootstrap*, by sequence name (`Bootstrap`,
  `Bootstrap (Ne)`), whatever the number of visits in a sequence or of nights they were taken on. They count
  towards no set and no daily.
- **Sky visits are labelled** from the telescope status: a *focus sweep* (10 or more focus offsets spanning at least
  0.5 mm on one field in one night), and *dithered* visits.

```bash
# Redo run31 with the current stack: reduce afresh, measure, load, make and compare normal values, judge
python bin.src/drpQa.py redo run31 --opdb-host pfsa-db --accept wtg
# Reuse an already-reduced collection (measure, load and judge only)
python bin.src/drpQa.py redo run31 --reductions drpActor/reductions --accept wtg
# Resume after the long reduce/measure: just load, make values and judge
python bin.src/drpQa.py redo run31 --stages load,normalValues,judge --accept wtg
```

The stages are `process` (reduce then measure), `load`, `normalValues` and `judge`; `--stages` runs a subset to resume
after an interruption. `-j` sets the `pipetask` processes (default 8); `--cadence set` (or `daily`, `single`, `bootstrap`;
repeatable) processes only the arcs and traces of those cadences; `--arms b r m` and `--spectrographs 1 2`
process only some detectors (e.g. `--arms b r m` skips the slow `n` arm); `--dry-run` builds each pass's graph
(`pipetask qgraph`) and writes nothing. `--biases-darks` also reduces and measures the biases and darks, off by
default: no check judges them, so each gets its detector-health numbers and a row saying it is not judged, at the
cost of many more images, most of them on the `n` arm.

By default redo reduces every frame afresh with the current pipeline, into
`u/$USER/redo/<run>/<version>/<pipeline>`: the pipeline from drp_stella's `getPfsVersions` (each product's
version if they differ; `--pipeline-version` names it), so a different stack starts a fresh collection, and the
version is `git describe` of the last commit that could change what is written (not the driver, tests or docs),
so a change to the driver keeps the collection and uncommitted changes to the rest are refused. `--reductions
<collection>` reuses that collection's reductions instead, measuring only, into `u/$USER/redo/<run>/<version>`;
reductions an earlier drp_qa version of the same pipeline made are reused too. Since the pipeline label comes
from the stack set up in the shell, a fresh redo stops when its label has no reductions of the run yet while
another does (the whole reduction again, where a measure pass was meant); `--new-pipeline` reduces anyway, and
`--dry-run` only warns.

The reduction is drp_stella's `reduceExposure` (less `mergeArms`) with drpActor's per-sequence-type
configuration and cosmic-ray grouping; the measurement is `imageQualityQa`, `dmLineResiduals` and
`reductionStats`, a separate `pipetask` command that reads the reductions from the output chain. Passes are
`calibration`, `sky` and `unvalidated-calibration` (and, with `--biases-darks`, `unvalidated-darks` and
`unvalidated-masterDarks`, which drpActor reduces with settings of their own), gated first, each split by sequence: a sequence with a frame
to reduce is reduced whole (so `cosmicray` combines it) and then measured, and one already reduced is measured
alone (a `-judge` pass). A failed quantum fails its pass but not the others; redo lists the failures at the end
and exits 1. Images whose quanta failed before (read from the run's `pipetask` logs) are not rescheduled, since
they fail the same way each time; `--retry-failed` retries them. Visits with no `pfsConfig` can't be reduced and
are reported, not scheduled.

Once the frames are loaded, redo makes the run's normal values from its calibration set and prints each beside
the value in force in the previous pipeline's collection (`--previous-collection`, default `qaActor/reductions`),
with its shift; `--accept NAME` stores them for the redo collection, valid from the run's first visit, and judges
every frame against them (a shift beyond FAIL needs `--reason`; without `--accept` nothing is stored and the
relative checks stay `UNKNOWN`). The collection holds that run alone, so the values judge all of it, the
calibration frames included; where values are carried from run to run (`drpQa.py normalValues`) they start after the
calibration frames instead.
`--calib-visits FIRST LAST` names the calibration frames, and can be repeated; the default is the run's
calibration set, its first complete take of the recipe (see [Calibration inputs](#calibration-inputs)).
The run report is the dashboard's: redo prints the `qaDashboard.py report --collection <redo collection> …`
command (`pfs_qa_dashboard` reads qadb and renders a stand-alone page; see [Loading QA results into
qadb](#loading-qa-results-into-qadb) and the dashboard's own README).

### Calibration inputs

`drpQa.py calib inputs` judges a run's calibration set exposure by exposure and detector by detector, for
whoever builds `detectorMap_calib` and the fiber profiles from it: which visits to use per detector,
which to leave out and why. It finds the set in the period's visit listing (the opdb, `--opdb-host`), reads
what was measured on it (`iqQaMetrics`, `dmLineResidualMetrics`) from a Butler collection (a redo's,
`-c`), and writes a Markdown report with its tables beside it as CSV. It is blind: no calibration
built from the set is used.

The set is the run's first complete take of the calibration recipe (`calibInputs.calibrationSet`). The recipe
is ten traces and three exposures of each arc lamp, in two configurations: full slit (b, r and n cameras:
Argon, Xenon, Krypton, HgCd, Neon) and b+m (the same without HgCd). A recipe exposure is a gated arc or trace
on the home design, `cobraHome`, in one of those configurations: not an engineering-fiber `DetectorMap test`,
not one behind the black dots or with one fiber group lit, not one arm alone. For each configuration the set
is the recipe exposures of the first sequence group that holds every lamp of its recipe; an attempt given up
part way is passed over. A set with fewer exposures than the recipe takes is still the set, and the report
says how many it has; so does a run with no b+m set. Recipe exposures taken after the set (a lamp taken again,
a second set) are no part of it and are listed in the report: name them, with the set, as visit ranges
(`--visit-range FIRST LAST`, repeated), which take the recipe exposures in the ranges and leave out, and name, any
other arc or trace there.

```bash
python bin.src/drpQa.py redo run31 --cadence set                                # measure the set
python bin.src/drpQa.py calib inputs --period run31 --opdb-host pfsa-db \
    -c u/wtg/redo/run31/<version> -o calibInputs-run31.md
```

Each detector image is judged on its own detector against the other exposures of its sequence, with no outside
reference (`pfs.drp.qa.comparison.calibInputs`, stack-free):

- **out**: its reserved-line RMS is more than 2x the detector's median
  over the sequence; or its FWHM is more than 1.25x (either way) from that median *and* the RMS is also off (1.5x). A
  detector gone wrong mid-sequence shows in both (Run31: n4 from 152673); FWHM alone can be the measurement on a faint
  lamp's few lines, so it only says *check*.
- **check**: FWHM or RMS beyond 1.1x / 1.5x the detector's sequence median. Look before deciding.
- **weak**: a species with fewer than 0.8 of the lines of the detector's best exposure of the sequence: usable, with
  fewer lines. Kr and Xe fade through a set and Cd and Hg warm up; the *Lamps through their sequences*
  section shows it per arm. Line counts don't see the Cd warm-up (the same lines are matched); its flux does.

The gate judges each image too, on its width, lines per lit fiber and held-back line scatter, against the normal
values in force at the visit (`--normal-values FILE`, parquet or CSV with the columns of `qa_normal_value`): a
`FAIL` is *out* and a `WARN` is *check*. Every one of those checks needs a normal value, so without the table the
gate gives no verdict, the report says so, and the go/no-go rests on the sequence rules alone. A detector wrong
through a whole sequence agrees with itself, so only the gate catches it. The offset from the calibration is not
judged here: the set replaces that calibration.

The report is a go/no-go: the no-go detector images in one line, species a detector has no go exposure of, visits
with no data, the go/no-go grid (detectors down, the set's visits across, sequences named), and a per-detector table
of go and no-go visits; the same grid is written as CSV for the build. *Out* is no-go; every other
measured image is go. `--detail` adds the reasons for every no-go and check, the weak exposures, the lamp trends and
three more figures (every verdict, each detector's FWHM and reserved RMS through the set, the lamps through their
sequences); the per-image tables are always beside the report as CSV. The factors are `Thresholds` and the
`--fwhm-*`, `--rms-*` and `--weak-lines` options. With `--normal-values` the figures show the gate's limits, and
`<stem>-gate.csv` holds every number the gate judged. Judging per arm would hide a single bad detector (the medians over
spectrographs looked normal on Run31's n arm), so nothing aggregates over detectors except the lamp trends.

### Validating a built calibration

`drpQa.py calib detectorMaps` is the verdict after the build: it compares a candidate calibration with the one in
force on the same visits. `measure` reduces the run's calibration set (as `calib inputs` finds it) and the period's
daily arcs and traces, or the arcs and traces in the `--visit-range FIRST LAST` ranges —
`reduceExposure` with drpActor's arc configuration, then `dmLineResiduals` — twice: with the candidate's
collection (`--candidate COLLECTION`) first in the inputs, so its `detectorMap_calib` is the one used, into
`<prefix>/candidate`; and with the inputs as they are (e.g. the certified calibration in `PFS/defaults`), into
`<prefix>/inForce`. The calibration in force is measured without being named; `--no-in-force` leaves it out,
and without `--candidate` it is measured alone. The collections' names are fixed, so a prefix holds one
candidate: validate another under a new `--prefix`. `report` lays the two'
`dmLineResidualMetrics` side by side per detector: the offsets and RMS of every line against the calibration (the
drift it leaves) and the reserved-line RMS against the visit's own map, medians over the set's images and over
the nights after it, with a figure per detector (`pfs.drp.qa.comparison.calibValidate`,
`plotting.calibInputs.plotCalibrationComparison`).

```bash
python bin.src/drpQa.py calib detectorMaps measure --period run31 --opdb-host pfsa-db --detectors b1 r2 \
    --candidate u/wtg/pipe2d-1941/detectorMaps-pick --prefix u/wtg/pipe2d-1941/validate
python bin.src/drpQa.py calib detectorMaps report ... -o validate-run31.md
```

A visit the Butler holds a raw image of the detectors for, but no `pfsConfig`, is left out and named on the
first line of output: `pipetask` refuses a candidate's whole pass over one such visit.

`report` asks the candidate's reductions which `detectorMap_calib` they read (one `calexp` per detector, from
its provenance) and says so, in its output and at the head of the report, when it is not one the candidate's
collection holds: the collection named was not first in the inputs when `<prefix>/candidate` was reduced, or
holds no calibration for that detector, and the comparison is then of another calibration.

The set's own images read near zero against a calibration built from them, so the later nights are the fair
comparison. A candidate built from the go/no-go pick is made with the certified build's own task configurations,
stack and inputs (read from its collection) and only the visit list changed.

### Checking fiber profiles before they are certified

`drpQa.py calib fiberProfiles` measures a candidate `fiberProfiles` calibration before it is certified. `measure`
measures the candidate (`--candidate COLLECTION`) with `fiberProfilesQa`, its collection first in the inputs so
its `fiberProfiles` is the one resolved, into `<prefix>/candidate`, and the calibration in force with the
inputs as they are, into `<prefix>/inForce`. `--visits` names visits of the run the candidates are for, of any frame type:
each gives the fiber configuration, the date the calibration in force is resolved at and the detectors it
exposed, and nothing of it is reduced. A visit has the red arm in low or in medium resolution, so name one of
each to measure all four arms.

`measure` then loads what it measured into qadb, each calibration under its output collection (`<prefix>/candidate`,
`<prefix>/inForce`, `<prefix>/previous`; `--qadb-host` and its fellows say where; `--no-load` measures only): the
detector metrics, the per-fiber rows and the per-swath statistics. The QA dashboard draws its report on a
calibration from them (`/profiles?collection=<prefix>/candidate&previous=<prefix>/inForce`).

`report` writes a Markdown report (`pfs.drp.qa.comparison.calibProfiles`) with a figure of every fiber's wing
light along the slits (`plotting.fiberProfiles.plotWingExcess`). For each candidate it gives:

- **What to do**: the measured fibers over the limit, which stand against certifying the calibration as built;
  those that the calibration in force already has; the copies over the limit, which clear when the fibers they
  are the mean of do; a detector whose calibration was not the candidate's own (its collection holds none, so
  the inputs after it were measured instead); a whole detector whose median wing fraction or width rose from
  the calibration in force; fibers with no profile or none that could be measured; and the profiles that go
  far below zero.
- **Fibers over the limit**: one row per fiber, in order along the slit, an arm per column.
- **Profiles far below zero**, when there are any: the profiles whose lowest value is below -0.1 of their peak
  (`metrics.fiberProfiles.PROFILE_MINIMUM_LIMIT`). A profile is a share of light; one that negative was fitted
  where the build had nothing usable, such as a masked region of the detector, and is not a shape there.
- **Detectors**: each detector's numbers, with the change from the calibration in force.

The output collections' names are fixed, and each is defined with its calibration's collection first, so a
prefix holds one candidate: measure a rebuilt candidate under a new `--prefix`. Give the collection the build's
RUNs sit under, as `pipetask` names them; a RUN outside it counts as not the candidate's.

The calibration in force is measured without being named: it is whatever is certified for each detector,
whichever run built it. The candidate is set against it, and it gets no section of its own. `--no-in-force`
leaves it out. `--previous COLLECTION` measures that collection in place of the calibration in force, into
`<prefix>/previous`, and sets the candidate against it; a named collection is a reference only for the
detectors it holds.

```bash
python bin.src/drpQa.py calib fiberProfiles measure --visits 156021 155123 --prefix u/wtg/profiles/run31 \
    --candidate <the build's output collection>
python bin.src/drpQa.py calib fiberProfiles report --visits 156021 155123 --prefix u/wtg/profiles/run31 \
    --candidate <the build's output collection> -o profiles-run31.md
```

A fiber is over the limit when its wing fraction is more than 0.01 (`metrics.fiberProfiles.WING_EXCESS_LIMIT`)
above the median of the measured fibers beside it on the slit. It is a listing for the person about to certify,
as the slit-offset outliers of `calib detectorMaps` are, not a verdict on an image. A whole detector that drifts,
such as a floor of light under every profile, moves no fiber against its neighbours: it is named when its median
wing fraction or its median width rose from the calibration in force by more than the limits below, and the
report says not to certify it as built beyond the second of each pair.

The limits on a calibration are `registry.PROFILE_LIMITS`, applied here and by the dashboard's report, and by
nothing per image:

| | WARN | FAIL | set on the Run24 to Run31 calibrations |
|---|---|---|---|
| a measured profile's wing excess | 0.01 | 0.05 | 8 to 10 of the 16 detectors of every calibration have a profile over 0.01; over 0.05, 7 detectors of Run31's and 6 of Run24's, none of Run30's |
| rise of a detector's median width | 2 % | 4 % | a camera's moved by 1.3 % at most from Run25 to Run31; Run24's was up to 5 % wider |
| rise of a detector's median wing fraction | 0.008 | 0.015 | a camera's rose by 0.005 at most from one calibration to the next, but b4's, by 0.017 to 0.020 |

The wing fraction's limits are in its own units: it is 0.0005 on n1 and 0.08 on b4, so a percentage means
nothing.

### Checking a master bias or dark before it is certified

A master bias or dark is subtracted from every exposure it covers, so its noise is the same in each of them and
does not average down in a coadd. `drpQa.py calib biasDark` checks a candidate bias, a candidate dark, or a dark
with the bias it was built with, on the CCD detectors, before it is certified. `measure` does the work that needs
the Butler, in three stages, and stores tables in the output directory; `report` writes `report.md` and its
figures from them, without the stack.

- **`halves`**: each candidate's input frames, read from its header (`CPP_INPUT_*`), are reduced again as its
  build reduced them and combined in four halves: alternate frames, which differ by noise only, and the first
  half in time against the second, which also differ by any change with time. The master's noise is the scatter
  of a difference of two halves over 2 (`metrics.masterNoise.halfMasterNoise`); its variance plane states the
  read noise over the number of frames, and holds neither noise correlated between pixels nor the bias inside a
  dark. One detector at a time, its four halves combined at once, and the reduced frames (205 MB each) are
  removed before the next; a detector
  whose halves are already under `--prefix` is not built again without `--rebuild`, which builds them anew
  beside the old ones; the newest are read. At `-j 12` a dark of 120 frames takes about 2 h and a bias of 270
  about 2.5 h.
- **`heldout`**: `--heldout` names dark frames that are in no master, of the run the candidates are for and of
  the length of a science exposure. They are reduced with the candidates and with the masters in force. Two
  such frames share nothing but the masters subtracted from both, so the covariance between them
  (`pairCovariance`, from adjacent-pixel differences) is the variance the masters added, and it is set against
  what the masters' noise predicts (`sharedMasterVariance`); what is left of each frame is measured as well
  (`residualFlatness`). A control, one frame reduced each way, gives what the method measures for nothing: the
  two share no master when a bias and a dark are both candidates, and with one kind alone they share the other,
  in force, by an amount that is predicted (`sharedAcrossMasters`). The reduced frames are then removed. Name at least two frames of one length. A frame the
  masters in force were built from, such as a run's own pre-run darks, is not held out of them: it is reduced
  with the candidates only.
- **`reference`**: `--reference` names reduced science exposures (`--reference-collection`, by default
  `drpActor/reductions`). The median variance on their sky-fiber traces, less the variance planes of the
  masters they were reduced with, is what the masters' noise is a share of.

A stage with nothing to do is skipped, and `--stages` picks some. A run narrowed with `--detectors` replaces
those detectors' rows in the tables and keeps the others'; an output directory holds one set of candidates. Everything is written under `--prefix`; the
shared collections are only read.

```bash
python bin.src/drpQa.py calib biasDark measure --bias bias=<the bias's collection> --dark run31=<the dark's collection> \
    --prefix u/wtg/masters --heldout 153799 153952 154075 154221 --reference <science visits> -o masters-run31
python bin.src/drpQa.py calib biasDark report -o masters-run31
```

A candidate is `LABEL=COLLECTION`. The label names its collections under `--prefix`
(the half-masters are in RUNs under `<prefix>/<kind>.<label>.<half>.<arm>`), so a rebuilt candidate takes a new label. A second
dark built with the same bias is another run with the same `--bias`: the bias's halves are found and not built
again. The report (`pfs.drp.qa.comparison.calibMasters`) gives:

- **What stands out**: the detectors where the half-masters do not reproduce the candidate (the candidate was
  not built from the frames its header names, or not with the bias given); where the early and late halves
  differ over 64-pixel blocks by more than 2 times what alternate frames do (`DRIFT_RATIO_LIMIT`); where the
  candidates add more than the masters in force; where held-out frames share a variance further from the
  prediction than any control pair is from its own; and where every held-out frame is left less flat than any
  reduced with the masters in force.
- **Noise added to an exposure** (`--exposure-time`, 900 s by default): each candidate's noise, the variance
  they add, the same for the masters in force (between held-out frames of that length, and by their variance
  planes), and each as a share of the exposure's own variance on sky-fiber traces.
- **Half-masters** and **Held-out dark frames**: the numbers behind it, per detector, with figures of the
  shared variance against the prediction and of what is left of the frames.
- **Dark fitted per exposure**: on r3, whose glow changes from night to night, ISR does not subtract the dark
  by dark time. It fits the master's amplitude in a box at the glow's peak and subtracts the master times that
  factor, so the master's noise is multiplied by it and a bias no longer cancels at the dark frames' length.
  The command reads the factor ISR recorded for each held-out frame (in its task metadata, or its log for a
  reduction made before the metadata held it), predicts each pair by its own two factors,
  and gives the detector a section: the factors, the shared variance by region of the detector, and what the
  candidates add over the factors seen.

It is a listing for the person about to certify, not a verdict on an image: nothing is loaded into qadb, and
the Butler keeps only the half-masters, under `--prefix`. The NIR masters are not covered.

## Loading QA results into qadb

`drpQa.py load` copies what `imageQualityQa`, `dmLineResiduals`, `twilightFluxQa`, `reductionStats` and
`fiberProfilesQa` wrote to the Butler into
qadb (`spt_qa_database`), after the fact, and judges it (`pfs.drp.qa.qadb.loader`). The Butler is the record of
what was measured, and a database outage cannot fail a quantum. One code path serves qaActor after each visit's
pipetask (`loadVisit`) and the backfill of whole collections (`loadCollection`).

- **Numbers.** `iqQaMetrics` → `image_quality_qa`, `iqQaSpeciesMetrics` → `image_quality_qa_species`,
  `dmLineResidualSummary` → `dm_line_residual_qa`, `dmLineResidualMetrics` → `dm_line_residual_qa_metric`: the same
  columns in snake_case (`pfs.drp.qa.qadb.tables`), keyed by the processing, the visit and the camera (`b1`). A
  Butler column reaches qadb once both the schema and the table's spec name it; the fiber arrays and the
  per-flag percentages of `iqQaMetrics` stay in the Butler. No numbers table holds a verdict.
- **Twilights.** `twilight_qa` holds the twilight metrics per image. The loader measures them from
  `twilightFiberFlux` once the sequence is complete; see [Twilights](#twilights).
- **Fiber profiles.** A calibration is measured when it is built, into a collection of the candidate's own, and
  `drpQa.py calib fiberProfiles measure` loads that collection. `fiberProfilesQaMetrics` → `fiber_profiles_qa`: the
  calibration's detector metrics per image it was measured on, with the calibration they are of (`calib_visit0`,
  `calib_run`). `fiberProfilesQaFibers` → `fiber_profiles_qa_fiber` and `fiberProfilesQaSwaths` →
  `fiber_profiles_qa_swath`, keyed by the collection, the camera, the calibration and the fiber (and the swath),
  not by the image: every visit a calibration is measured on stores the same rows, so each load reads them from
  the Butler for one image per calibration. A later load replaces the same rows, which name the image they were
  last loaded from. `pfs.drp.qa.qadb.reader.readFiberProfiles` reads the metrics back, and `readProfileFibers`
  and `readProfileSwaths` the fibers and swaths of the calibrations they name. No verdict is stored for them.
- **Processing.** Each Butler RUN found is a `data_processing_pipe2d` row (collection and RUN name), with the drp_qa
  that wrote it (the RUN's `packages` dataset) and the pipeline that reduced its images (`datamodel`,
  `obs_pfs` and `drp_stella`, from their `pfsArm` headers; null when the RUN holds reductions of more than one
  pipeline, or none is recorded). `--no-pipeline-versions` skips the header reads.
- **Verdicts.** `qa_gate` holds one row per image: its frame type (`frame_type`), the verdict (`qa_status`), the
  check that decided it (`qa_decided_by`), the reasons of every `WARN` and `FAIL` (`qa_reason`; for `UNKNOWN`,
  why nothing was judged), the mode (`realtime`, `comparison`, `backfill`) and when it was decided. The gate
  judges with the collection's normal values in `qa_normal_value`.
- **Idempotent.** Every write is `INSERT ... ON CONFLICT DO UPDATE` on the row's key, and a long table's rows of each
  image are deleted before its reload: load a collection again after a load that stopped, or when more of a
  sequence has been reduced, and the rows are replaced, not duplicated. Visits qadb's `pfs_visit`
  lacks get a row, filled from the opdb when one is given.

```bash
# What would be written, as parquet, touching no database
python bin.src/drpQa.py load -c u/wtg/comparison/run30/<version> --visit-range 148302 148348 --dry-run -o ~/reports/dry
# Load and judge (qadb user that may write; credentials in ~/.pgpass), with the opdb's visit descriptions
python bin.src/drpQa.py load -c qaActor/reductions --visits 150001 150002 --opdb-host pfsa-db
```

`load` needs the stack, since it reads the Butler. With `--dry-run` and no database, the relative checks give no
verdict.

The tests (`tests/qadb/`) run the writer's statements on SQLite through SQLAlchemy, whose `ON CONFLICT` and
`RETURNING` match PostgreSQL's; set `PFS_QADB_TEST_DSN` to a scratch PostgreSQL to run them there too. They
empty its QA tables, so they refuse a database whose name does not end in `_test` or `_tests`: run them on a copy
(`CREATE DATABASE qadb_tests TEMPLATE qadb`). The
schema the tests create (`tests/qadb/conftest.py`) is the one `spt_qa_database`'s migration follows: change both
together.

## Reading qadb back

`pfs.drp.qa.qadb.reader` reads what the loader wrote, read-only, with one query per table and no Butler:

- `readQadb(qadb, collection, first, last, since=None)` returns a collection's numbers as the tables they came
  from (`iqQaMetrics`, `dmLineResidualSummary`, `dmLineResidualMetrics`, `twilightMetrics`) and qadb's visit
  listing. An image measured in more than one RUN of the collection is read, table by table, as the newest RUN
  that wrote that table; with `since`, only images whose verdict was decided at or after it are read.
- `readNormalValues(qadb, collection)` returns the collection's normal values.
- `readGate(qadb, collection, first, last)` returns each image's verdict.

`drpQa.py normalValues` and `drpQa.py judge` are built on it, and so is the QA dashboard (`pfs_qa_dashboard`), with the
opdb's IIC sequences, times and notes from `comparison.queries.readVisitTimes` and `readNotes`.

### Verdicts per visit

`metrics.visitRollup.rollupVisits(gate, expected=None)` rolls `readGate`'s rows up to one row per
visit: the worst of its images' verdicts, the count of each, and for a `WARN` or `FAIL` the camera, check and
reason of the first image with that verdict (by spectrograph, then arm). An `UNKNOWN` image is
counted and does not lower a visit whose other images passed. Given the cameras that exposed
(`comparison.queries.readVisitCameras`, from the opdb), the rollup names those without a verdict (`missingCameras`);
they are reported, not judged. `drpQa.py verdicts` prints it:

```bash
python bin.src/drpQa.py verdicts -c qaActor/reductions --visit-range 153000 153534 --opdb-host pfsa-db --json summary.json
```

Its exit status is the worst visit verdict, for a nightly job: 0 `PASS`, 1 `WARN`, 2 `FAIL`, 3 when no visit was
judged. A summary that could not be made is none of those: 4 for a collection qadb holds no processing of (a mistyped
name is an error, not missing data) or a database that could not be read, 64 for bad arguments. Visits of the range
with SpS exposures and no verdict at all are counted on their own line (and listed in the JSON), not in the status:
not every exposure is one the QA tasks judge.

## Command-line tools

Scripts live in `bin.src/` and are run directly; there is no SCons step to copy them into a `bin/` directory on
`PATH`. One command, `drpQa.py`, has a subcommand for each job (`pfs.drp.qa.cli`). Each subcommand imports only
what it needs, so those that read only qadb run without the LSST stack.

```bash
python bin.src/drpQa.py --help                 # the subcommands
python bin.src/drpQa.py <subcommand> --help    # a subcommand's options
```

| Subcommand | Does | Needs the stack | See |
|---|---|---|---|
| `redo` | Redoes a run with an updated pipeline end to end: reduce, measure, load, make and compare normal values, judge, point at the dashboard | yes | [Redoing a run](#redoing-a-run) |
| `load` | Copies a collection's numbers from the Butler to qadb and judges them; measures and judges a complete twilight sequence | yes | [Loading QA results into qadb](#loading-qa-results-into-qadb) |
| `normalValues` | Makes, compares and accepts a run's normal values, then judges the frames they cover | no | [At the start of a run](#at-the-start-of-a-run) |
| `judge` | Judges stored numbers again for a visit range of a collection | no | [After a change of limit](#after-a-change-of-limit) |
| `markFailed` | Records a visit's `reduceExposure` failure in qadb as a `REDUCE FAILED` verdict (qaActor runs it) | no | |
| `verdicts` | Prints the verdict of each visit of a collection, and exits with the worst | no | [Verdicts per visit](#verdicts-per-visit) |
| `calib inputs` | Says which exposures of a calibration set to build from, per detector | yes (the Butler) | [Calibration inputs](#calibration-inputs) |
| `calib detectorMaps` | Compares candidate `detectorMap` calibrations on the same visits | yes | [Validating a built calibration](#validating-a-built-calibration) |
| `calib fiberProfiles` | Measures candidate `fiberProfiles` calibrations before one is certified | yes | [Checking fiber profiles before they are certified](#checking-fiber-profiles-before-they-are-certified) |
| `calib biasDark` | Checks a candidate master bias or dark before it is certified: the noise it adds to every exposure | yes (`report`: no) | [Checking a master bias or dark before it is certified](#checking-a-master-bias-or-dark-before-it-is-certified) |
| `fiberNorms` | Plots fiber normalizations from a Butler collection (`pfs.drp.qa.fiberNormsQa.main`) | yes | |
| `ag` | The end-of-run guider report (`fetch`, then `report`) | no | [End-of-run report](#end-of-run-report) |

An option that several subcommands take is spelled the same in each (`pfs.drp.qa.utils.cliOptions`):

| Option | Means |
|---|---|
| `-b/--butler PATH` | The Butler repository (default `/work/datastore`) |
| `--qadb-host`, `--qadb-port`, `--qadb-user`, `--qadb-dbname` | qadb (defaults `pfsa-db`, `5436`, `pfs`, `qadb`); credentials are read from `~/.pgpass` |
| `--opdb-host`, `--opdb-port`, `--opdb-user`, `--opdb-dbname` | The opdb (defaults `5432`, `public_user`, `opdb`; the host's default is the subcommand's) |
| `-c/--collection` | The collection the QA tasks wrote to, as read from the Butler or as loaded into qadb |
| `-i/--input COLLECTION ...` | Input collections, given apart or joined by commas |
| `--prefix` | The collection a subcommand's output collections go under |
| `--visits VISIT ...` | Visits, listed (`--visit`: the one visit of `markFailed`) |
| `--visit-range FIRST LAST` | An inclusive range of visits; repeated where a subcommand takes several |
| `--period` | An observing run, by its name in the run table (`--runs`); `redo` takes it as its argument |
| `--detectors b1 r2`, `--arms b r` (or `br`), `--spectrographs 1 2` | Detectors, arms and spectrographs |
| `--stages STAGE ...` | Run only these stages of a subcommand that has several |
| `-o/--output` | The file or directory a subcommand writes: never a collection |
| `-j/--jobs` | Processes |
| `--dry-run` | Write nothing to a database or a Butler |

A subcommand with steps takes the step first: `measure` then `report` for `calib detectorMaps`, `calib fiberProfiles`
and `calib biasDark`, `fetch` then `report` for `ag`.

The QA tasks themselves run under `pipetask`, from `pipelines/drpQA.yaml`.
