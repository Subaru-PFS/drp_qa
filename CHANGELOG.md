# Changelog

All notable changes to `drp_qa` are recorded here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Releases are tagged two ways. The LSST-style weekly tag (`w.2026.45`, `w.2026.43`, …) is what the pfs_pipe2d build sets
up. Since 0.1.0 (2026-11-05) each release also gets a semantic version (`0.1.1`), for EUPS and pip installs that cannot
set up by weekly tag (ics_qaActor's); sections from 0.1.0 on are keyed to it, with the weekly tag beside it when one was
made, and earlier sections to the weekly tag alone.

## [Unreleased]

## [0.27.0] - 2026-12-16

### Added

- **`dmLineResiduals`: how the x residuals vary across the detector** (PIPE2D-2064) — two more metrics in
  `dmLineResidualMetrics`, per reference and species, on the `BOTH` (or `UNFITTED`) set of a species with at
  least 100 lines spread across the detector in x: `stretchX`, the change of the x residual per 1000 pixels of
  x about the middle of the detector (pixels per 1000 pixels), and `curvatureX`, its curvature in x (pixels per
  1000 pixels squared),
  from `pfs.drp.qa.metrics.lineResiduals.residualShape`. A move of the slit along the optical axis changes the
  size of the image: `stretchX` against the calibration follows it, with its direction, where the median stays
  put and the scatter has no sign. On Run 26, the stretch of the trace centroids steps where the slit focus did,
  on science, quartz and arc frames alike. Stored and loaded into qadb with the other line metrics (no schema
  change); not judged (`registry.EXCLUSIONS`). `speciesResiduals` takes the middle of the detector (`center`),
  which the task reads from the calibration detectorMap's bounding box. `gate.longLines` turns the two columns
  of a wide table back into rows, with the other statistics.

## [0.26.0] - 2026-12-03

### Added

- **`drpQa.py fiberNorms`: the percentile bands of the visit trend plot are configurable** —
  `--config-trend-bands` takes pairs of lower and upper percentiles (default `25,75,10,90,1,99`; e.g.
  `25,75,10,90,1,99,0.5,99.5` adds a 0.5-99.5% band). Only the median and the band edges are measured, and
  opacity steps evenly from 0.2 (widest band) to 0.8 (narrowest).

### Changed

- **`drpQa.py`'s subcommands spell an option one way, and their names say what they work on** (PIPE2D-2052) —
  the options several subcommands take are defined once (`pfs.drp.qa.utils.cliOptions`) and listed in `AGENTS.md`
  (*Command-line conventions*) and `README.md` (*Command-line tools*); `tests/test_cliOptions.py` reads every
  subcommand's parser for another spelling. **The former names and spellings are gone, with no alias**: a
  command line that uses one stops with the usage or argparse's error. `ics_qaActor` runs `load` and
  `markFailed`, and must be updated with this release (ics_qaActor 0.7.1).

  | Subcommand was | Is |
  |---|---|
  | `values` | `normalValues` |
  | `summary` | `verdicts` |
  | `markReduceFailed` | `markFailed` |
  | `calib validate` | `calib detectorMaps` |
  | `calib profiles` | `calib fiberProfiles` |
  | `calib masters` | `calib biasDark` |
  | `agReport fetch`, `agReport report` | `ag fetch`, `ag report` |

  `redo`, `load`, `judge`, `calib inputs` and `fiberNorms` keep their names. `redo`'s stage `values` is
  `normalValues` too (`--stages load,normalValues,judge`). The pipetask logs of `calib detectorMaps` and
  `calib fiberProfiles` go to `~/.cache/drp_qa/detectorMaps` and `~/.cache/drp_qa/fiberProfiles` by default,
  named for the subcommand.

  | Subcommand (as named now) | Option was | Is |
  |---|---|---|
  | `load`, `normalValues`, `judge`, `markFailed`, `verdicts` | `--host`, `--port`, `--user`, `--dbname` | `--qadb-host`, `--qadb-port`, `--qadb-user`, `--qadb-dbname` |
  | `ag` | `--host`, `--port`, `--user` | `--opdb-host`, `--opdb-port`, `--opdb-user` (and `--opdb-dbname`) |
  | `ag` | `--out` | `-o/--output` |
  | `load` | `--dry-run DIR` | `--dry-run -o DIR` |
  | `normalValues` | `--visits FIRST-LAST ...` | `--visit-range FIRST LAST`, repeated |
  | `normalValues` | `--arms brn` | `--arms b r n` (`brn` still read) |
  | `judge`, `calib inputs`, `calib detectorMaps` | `--visits FIRST LAST` | `--visit-range FIRST LAST` |
  | `calib fiberProfiles` | `--visit` | `--visits` |
  | `calib detectorMaps`, `calib fiberProfiles`, `calib biasDark` | the step `run` | `measure` |
  | `calib detectorMaps`, `calib fiberProfiles`, `calib biasDark` | `--inputs` | `-i/--input` |
  | `redo` | `--only` | `--stages` |
  | `calib biasDark` | `--stage` | `--stages` |
  | `redo` | `--arm`, `--spectrograph` | `--arms`, `--spectrographs` |
  | `fiberNorms` | `-b/--butler-config` (required) | `-b/--butler` (default `/work/datastore`) |

  `-b` is now the Butler repository in every subcommand that takes one, and `-c` the collection in `calib inputs`;
  `redo`, `calib inputs` and `calib detectorMaps` take `--opdb-user`; `--stages` and `-i` take their words apart
  or joined by commas; a `--visit-range` that ends before it starts is an argument error everywhere; and
  `markFailed` has its row in the table of subcommands. No subcommand reads an abbreviated option any more
  (`--arm` is not `--arms`). `--stages` takes every word that follows it, where `--only` took one, so the
  run goes first: `redo run31 --stages load judge`.
- **`drpQa.py redo --dry-run` runs no stage that writes** (PIPE2D-2052) — it stopped after `process` only
  when `process` was among the stages, so `--stages load --dry-run` loaded into qadb. It now stops before
  `load`, `normalValues` and `judge` whatever the stages, and says which it left out.
- **The default Butler repository is written once** (PIPE2D-2052) — `/work/datastore` is `utils.cliOptions.BUTLER`,
  the default of every subcommand's `-b` and of `fluxCalQA.py`'s `--datastore`, and appears nowhere else in the
  package.
- **`drpQa.py fiberNorms`: without `-r`, each quartz is looked at by itself, as `pfsArm.flux/pfsArm.norm`** — no
  longer divided by the quartz of the smallest visit. Every visit is then measured, file names lose their
  `_over_<visit>` part, and the noise subtracted from sigma is that of one spectrum instead of two. `-r <visit>`
  still divides by that visit's quartz, as before.
- **`drpQa.py fiberNorms` reads no `fiberNorms`** — panels [3] and [6] show the target's `pfsArm.flux/pfsArm.norm`,
  which is what `fiberNorms.values` is (drp_stella's `ExposureFiberNormsTask` computes it from the same pfsArm), and
  the observation date is the pfsArm's. A visit needs only `pfsConfig` and `pfsArm` to be measured.
- **`drpQa.py fiberNorms`: the "flattened" ratio is renamed "fluxOverNorm"** — in the file names
  (`quartzPercentiles_fluxOverNorm_*`) and the `kind` column of the CSV, saying what it is, `pfsArm.flux/pfsArm.norm`.
  "Normalized" was not taken, as the `--config-normalize-*` options already name the division by the median that both
  kinds undergo.
- **`drpQa.py fiberNorms`: the columns of `quartzPercentiles_*.csv` are named `p<percentile>`** (`p0.5`, `p1`,
  `p99.5`, ...), no longer `p005`/`p01`/`p995`, and only the configured percentiles are written.

### Fixed

- **`drpQa.py fiberNorms`: the footnote of the per-visit figure is as wide as the figure above it** — it starts at
  the left edge of what is drawn and wraps to its width, instead of sitting at a fixed offset from the last panel,
  which pushed it out to the left and left a wide blank margin. Without `-r`, it also gives the noise subtracted as
  `sqrt(1/pfsArm.variance)`, as computed.

## [0.25.0] - 2026-12-02

### Changed

- **The `fiberProfiles` calibration is measured and judged when it is built, not on each quartz** (PIPE2D-2050)
  — a run has one calibration, so every quartz measured the same thing and stored the same verdict.
  `fiberProfilesQa` leaves `pipelines/drpQA.yaml` and the redo's measure pass, and measures on a visit of any
  type (its `anyFrameType` option is gone). The checks `profileWingExcess`, `profileWidth` and
  `profileWingFraction` leave `CHECKS` (14 again), the gate, the normal values and `drpQa.py values`/`judge`,
  and the `difference` kind of check goes with them. Their limits are `registry.PROFILE_LIMITS`, applied by
  `drpQa.py calib profiles report`: a detector whose median wing fraction rose by 0.008 from the calibration in
  force, or its median width by 2 %, is named, and beyond 0.015 or 4 % the report says not to certify it as
  built; both changes are between the detector's medians over the fibers the two calibrations measured. A
  measured fiber that was already over 0.01 in the calibration in force and is now over 0.05, where it was
  not, stops certification too (`fibersOverLimit` has a `worse` column for it), and the report no longer
  calls the fibers already over the limit "no worse than what is in force". A fall is no longer named. `qa_gate` rows already stored with a profile verdict stay until their
  images are judged again.
- **`drpQa.py calib profiles run` loads what it measured into qadb** (PIPE2D-2050) — the candidate, the
  calibration in force and a `--previous` collection, each under its output collection (`<prefix>/candidate`,
  `<prefix>/inForce`, `<prefix>/previous`; `--qadb-host`, `--qadb-port`, `--qadb-user`, `--qadb-dbname`;
  `--no-load` measures only). `fiber_profiles_qa` and `fiber_profiles_qa_fiber` now hold calibrations as
  measured at the build.

### Added

- **`fiberProfilesQa` stores drp_stella's statistics of each swath** (PIPE2D-2050) — a third table,
  `fiberProfilesQaSwaths`: `FiberProfile.calculateStatistics` (centroid, width, min, max, skew, r90, wingFrac,
  variation) for every fiber and swath (`metrics.fiberProfiles.stellaStatistics`, `STELLA_STATISTICS`).
  `drpQa.py load` stores it once per collection and calibration in `fiber_profiles_qa_swath` (from the first
  image of the calibration that holds the table), and
  `qadb.reader.readProfileSwaths` reads it back. Needs the `spt_qa_database` revision `444dffd1356e` (0.10.0).
- **Figures of a calibration, for the dashboard's report** (PIPE2D-2050) —
  `plotting.fiberProfiles.plotStatistics` (one detector: each statistic as a histogram and a map with one cell
  per fiber and swath), `plotStatisticsMosaic` (one arm: its spectrographs side by side on one range per
  statistic, `statisticRanges`) and `plotProfileShapes` (every fiber's profile overlaid with the worst named,
  and a sample swath by swath, chosen by `comparison.calibProfiles.sampleFibers`).
  `comparison.butlerQueries.findFiberProfiles` finds the calibration measured for each detector, in the RUN
  the task recorded for it, so that it is the one measured whatever the collection resolves later. They redraw
  what `examples/check_fiberProfiles.ipynb` drew: its maps were hexbins that averaged about six fibers into a
  cell, its histograms left out the values beyond a fixed range, and its 25 fibers were random ones.

### Removed

- **`examples/check_fiberProfiles.ipynb`** (PIPE2D-2050) — the QA dashboard's report on a calibration
  (`/profiles`, pfs_qa_dashboard 0.22.0) draws its figures from qadb and the Butler: per detector the profile
  shapes and each of drp_stella's eight statistics as a histogram and a map, and a mosaic per arm. PNG only; the
  notebook's PDF copies and its header images have no counterpart.
### Fixed

- **`drpQa.py calib profiles report` names a calibration for what it is** (PIPE2D-2050) — its table of
  collections called the calibration in force a candidate when it was measured alone, and a `--previous`
  collection "in force". The command's three names now read `candidate`, `inForce (in force)` and
  `previous (set against)`.
## [0.24.1] - 2026-12-02

### Fixed

- **`calibInputs.speciesTable` returns an empty table when no line of the set was measured** (PIPE2D-2053) — it
  raised a `KeyError` when the line metrics it was given held no usable row for the set's visits, as when the
  dashboard reads a whole collection from qadb and the set is not measured yet: the run report then dropped its
  calibration-set section. `speciesOf` takes a lamp with no name (NaN) for unknown, as it did `None`.

## [0.24.0] - 2026-12-02

### Changed

- **`drpQa.py calib inputs` and `calib validate` take the run's first complete calibration set** (PIPE2D-2028) —
  they took every arc and trace of the `set` cadence in the period: in Run31, 149 visits on four nights, with
  arcs behind the black dots, one-fiber-group arcs, engineering-fiber tests and the later sets. The set is now
  `calibInputs.calibrationSet`: for each configuration of the recipe (full slit; b+m), the recipe exposures of
  the first sequence group that holds every lamp (`RECIPE`), a recipe exposure being a gated arc or trace on
  the home design. On Runs 25 to 31 that is the set each run's calibrations were built from (Run31: 152652 to
  152677 and 152684 to 152705). The report says where the set is short of the recipe's ten traces and three
  exposures per lamp (`recipeCounts`), which configuration has no set, and which recipe exposures were taken
  after it. `--visits FIRST LAST` can be repeated, to add exposures taken again; in `calib inputs` the ranges
  take recipe exposures only. `calib validate` reduces the set and the daily arcs and traces, and
  `drpQa.py redo` makes its normal values from the set (it took the same set-cadence arcs and traces);
  `--calib-visits` can be repeated.
  `queries.readDesignNames` also returns the home design's name, and `classifyVisits` has a `homeDesign` column.
- **`drpQa.py calib validate` and `calib profiles` take one candidate, with no label, and measure the
  calibration in force by default** (PIPE2D-2028) — candidates were `--candidate LABEL=COLLECTION`, any number
  of them, the label naming the output collection (`<prefix>/<label>`), and the calibration in force was one
  with an empty collection (`asis=`). A mistyped label made a new collection, and `calib validate` took a
  candidate with no `=` for the calibration in force under that name. Now `--candidate COLLECTION` is given at
  most once and goes to `<prefix>/candidate`; the calibration in force is measured without being named, into
  `<prefix>/inForce`, and `--no-in-force` leaves it out. A value with a `=`, or an option given twice, is an
  error: a second candidate goes under a new `--prefix`. `calib profiles report` sets the candidate against the
  calibration in force by default; `--previous` now takes a collection, measured by `run` into
  `<prefix>/previous`, to set the candidate against in place of the calibration in force. `calib masters` keeps its labels. The parsing is
  `pfs.drp.qa.comparison.candidates`.

### Added

- **`drpQa.py calib validate report` checks the candidate is what was reduced** (PIPE2D-2028) — it reads, from
  one `calexp` per detector of `<prefix>/candidate`, the `detectorMap_calib` its reduction used
  (`butlerQueries.detectorMapUsed`) and warns, in its output and in the report, when the candidate's collection
  does not hold it (`butlerQueries.heldDetectorMaps`, `calibValidate.notTheCandidates`): the comparison is then
  of another calibration under the candidate's name.

### Fixed

- **`drpQa.py calib validate report`: the slit offsets are those of the calibration that was reduced with**
  (PIPE2D-2028) — the section read the first `detectorMap_calib` found through `<prefix>/<label>`, which holds
  the reductions' inputs and so every run's calibrations (as `redo` did before 0.23.0). It reads the one in
  force for the last visit measured (`readSlitOffsets(..., visit=)`): the candidate's where it holds one.
- **`drpQa.py calib inputs` judges a set its collection holds no `reductionStats` for** (PIPE2D-2028) — it
  stopped with a `LookupError`, as on Run31's set in `qaActor/reductions`, which was measured before the task
  existed. It now says so and leaves the reserved-line RMS unjudged, as the report already allowed for.
- **`drpQa.py calib validate` leaves out a visit with no `pfsConfig` again** (PIPE2D-2028) — a chosen visit the
  Butler holds a raw image of the detectors for, but no `pfsConfig`, stopped `pipetask` from building a
  candidate's whole pass. `run` and `report` now leave it out and name it, from the Butler
  (`butlerQueries.visitsWithoutPfsConfig`); the earlier filter read a parquet table that is no longer written.
  A visit with no raw image stays in the list: it makes no quanta.

## [0.23.0] - 2026-12-02

### Added

- **`drpQa.py redo --biases-darks`: biases and darks are reduced and measured too** (PIPE2D-2019) — off by
  default, they are listed only, as before. With it the `biases`, `darks`, `masterBiases` and `masterDarks`
  sequences are reduced with drpActor's settings and measured like the other unvalidated frames, so each image
  gets its `detector_health_qa` rows (the n arm's pixel counts, r3's dark scale, read noise and gain per
  amplifier) and a `qa_gate` row saying it is not judged; no check applies to them. Darks and master darks have
  passes of their own (`unvalidated-darks`, `unvalidated-masterDarks`), biases go with the other calibrations.
  Test exposures stay unmeasured.

- **`scienceObject_binned` is an engineering frame** (PIPE2D-2019) — the sequence type was missing from
  `registry.SEQUENCE_TYPES`, so its images (Run31's 155914 to 155934) had no frame type and read `UNKNOWN: no frame
  type for sequence type scienceObject_binned`. It is named `engineering`, like `arcs_binned` and `flats_binned`,
  and not judged. Stored images take the name when they are judged again.

### Fixed

- **`drpQa.py redo`: a run's normal values judge the whole run** (PIPE2D-2019) — they were stored valid from the
  visit after the run's last calibration-set exposure, as `drpQa.py values` does where values are carried from
  run to run. A redo's collection holds one run and no earlier values, so every arc and quartz before that visit
  had no normal value, and its width, scatter and lines-per-fiber checks gave no verdict: all of them in a run
  whose last set is at its end. They are now valid from the run's first visit. The value each is printed beside
  is still the previous pipeline's just after the calibration frames (`makeValues` reads a `baseline` there,
  whatever `validFrom` is). Science frames are judged by fixed limits and were not affected.
- **`drpQa.py redo`: the slit offsets recorded for a run are that run's** (PIPE2D-2019) — they were read from
  the first `detectorMap_calib` found through the redo collection, whose inputs hold every run's calibrations:
  a redo of Run30 recorded a Run18 calibration's outliers under `run30`. They are now read from the calibration
  in force for the run's last measured visit (`butlerQueries.readSlitOffsets(..., visit=)`), and the log names
  it. `drpQa.py calib validate` reads candidates' own collections and is unchanged.
- **`drpQa.py redo`: the plan's table counts each row's own images** (PIPE2D-2019) — gated and unvalidated
  visits of one sequence type and cadence each showed the images of both. The total under the table was right.

## [0.22.0] - 2026-12-01

### Added

- **`fiberProfilesQa` runs after each quartz, and its numbers are loaded into qadb** (PIPE2D-2039) — the task
  joins `pipelines/drpQA.yaml`, so the QA actor measures the `fiberProfiles` calibration in force on each quartz;
  any other visit is skipped at its raw header. `drpQa.py load` stores `fiberProfilesQaMetrics` per image in
  `fiber_profiles_qa`, with the calibration it is of, and `fiberProfilesQaFibers` in `fiber_profiles_qa_fiber`,
  keyed by the collection, the camera, the calibration (`calib_visit0`, `calib_run`) and the fiber: each load
  reads the rows for one image per calibration and replaces the calibration's in its collection, so a collection
  keeps them once however many quartzes measured it, and a redo of the same calibration keeps its own.
  `qadb.reader.readFiberProfiles` and `readProfileFibers` read them back. Needs the `spt_qa_database` revision
  `26b384a2aeac`. A redo's measure pass runs the task too (`comparison.reduction.MEASURE_LABELS`), and the
  task's files count towards `drpQaVersion` again.
- **Two checks judge the `fiberProfiles` calibration in force, on each quartz** (PIPE2D-2039) —
  `profileWingExcess`, fixed: the measured profile with the most wing light above its slit neighbors
  (`maxWingExcess`), WARN at 0.01 and FAIL at 0.05, on a quartz however it is lit. Of the 16 detectors of every
  calibration from Run24 to Run31, 8 to 10 read over 0.01. Over 0.05 read 7 of Run31's (0.056 to 0.27) and 6 of
  Run24's, none of Run30's (0.047 at most), and one each of Run25's, Run28's and Run29's (0.060, 0.110 and 0.053,
  one fiber each). `profileWidth`, relative: the median profile width (`medProfileFwhm`) against the camera's
  normal value, WARN at +2 % and FAIL at +4 %, on the full-slit quartz; a camera's moved by 1.3 % at most
  between the Run25 to Run31 calibrations. They judge the calibration: a quartz reduced with it carries the same
  verdict of them as the next until the calibration is rebuilt, so a visit's verdict on a quartz can now be a
  `WARN` or `FAIL` of the calibration. One that passes says nothing of the frame and does not make an image
  `PASS`: a quartz with nothing of its own judged stays `UNKNOWN`.
  `gate`, `measurements`, `normalValues.candidates` and `qadb.judge.storedNumbers` take the calibration's
  metrics (`profiles`); `drpQa.py values` makes the width's normal values, and does not leave a quartz out of the
  others because its calibration fails. The Run31 fault is in `tests/metrics/test_knownFaults.py`, on the stored
  metrics of the Run30 and Run31 calibrations. `EXCLUSIONS` names the calibration's other statistics.
  `drpQa.py judge` and `values` need the `spt_qa_database` revision too.
- **A third kind of check, `DIFFERENCE`, and `profileWingFraction`** (PIPE2D-2039) — a difference check compares
  a number with the camera's normal value, as a relative check does, with its limits in the metric's own units
  and not in per cent: for a number that sits near zero on some cameras. `profileWingFraction` judges the
  calibration's median wing fraction (`medWingFrac`) so, on each full-slit quartz: WARN at +0.008 and FAIL at
  +0.015 from the camera's normal value. Between the Run24 to Run31 calibrations a camera's rose by 0.005 at most from one
  to the next, but b4's, by 0.017 to 0.020 in three of five; in per cent b4's steps (+26 %, +36 %) are smaller
  than r4's, m4's and n3's, and n1's value is 0.0005. `drpQa.py values` makes the normal values, prints a
  difference check's shift in the metric's units and refuses one beyond FAIL without a reason, so a camera whose
  calibration stepped is looked at once, when the run's values are made: within a run every quartz equals the
  run's own value, and in a redo, where the values in force are the same run's, the two normal-value checks show
  nothing. b4's step from Run30 to Run31 is in `tests/metrics/test_knownFaults.py`.

### Changed

- **`metrics.fiberProfiles.WING_EXCESS_LIMIT` is the WARN of `profileWingExcess`** (PIPE2D-2039) — read from the
  registry, which holds every limit; its value is unchanged.
- **`plotWingExcess` names the fibers under the limit in its legend** (PIPE2D-2039) — the small gray points had no
  entry. Its title and axis label, and `drpQa.py calib profiles`' figure title, read "neighboring".

## [0.21.0] - 2026-12-01

### Changed

- **A bootstrap's arcs and traces are a cadence of their own** (PIPE2D-2044) — `comparison.classify` gives the
  sequences named `Bootstrap` (`BOOTSTRAP_SEQUENCES`; with the lamp from Run30, `Bootstrap (Ne)`) the cadence
  `bootstrap`, by what they are. They were `set`, `daily` or `single` by the number of visits in a sequence and
  of nights their name recurred on: `set` through Run28, where a bootstrap sequence had two or three visits, so
  the defaults of `drpQa.py calib inputs` and `calib validate` and the dashboard's set events took them for part
  of the calibration set. They stay unvalidated, and count towards no set and no daily. `drpQa.py redo --cadence`
  takes `bootstrap`.

## [0.20.0] - 2026-12-01

### Added

- **`drpQa.py calib masters`: a master bias or dark is checked before it is certified** (PIPE2D-1937) — for a
  candidate bias, a candidate dark, or a dark with the bias it was built with, on the CCD detectors. `run`
  rebuilds each candidate's input frames into four half-masters (alternate frames, and early against late), one
  detector at a time, removing the reduced frames as it goes; reduces dark frames that are in no master
  (`--heldout`) with the candidates and with the masters in force, measures the variance each pair shares and
  what is left of each frame, and removes them; and reads the variance on the sky-fiber traces of reduced
  science exposures (`--reference`). It writes only under `--prefix`, and stores parquet tables in its output
  directory. `report` writes `report.md` and its figures from them, without the stack: what stands out, the
  variance the candidates add to an exposure beside the masters in force and as a share of the exposure's own,
  the half-masters, the held-out frames against the prediction, and a section for a detector whose dark ISR
  fits per exposure (r3), where the fitted factor ISR recorded enters the prediction. A listing for the person
  certifying, recorded in `registry.EXCLUSIONS`: nothing is loaded into qadb, and the Butler keeps only the
  half-masters. See *Checking a master bias or dark before it is certified* in the README.
- **`metrics.masterNoise`: the measurements behind it** (PIPE2D-1937) — stack-free: `halfDifferenceNoise` and
  `halfMasterNoise` (a master's noise from its half-masters, per pixel and for block means), `sharedVariance`,
  `highPass` and `pairCovariance` (the variance two reduced frames have in common, with its interval and its
  map over the detector), `sharedMasterVariance`, `sharedAcrossMasters` and `addedVariance` (what a bias and
  a dark put into two exposures, or one: with the dark built with the same bias, the bias enters with one
  minus the ratio of the time the dark is scaled to and the dark frames', so it cancels at equal lengths and is
  doubled at three times; and what two exposures reduced with different masters still share),
  `residualFlatness` and `traceVariance`. No task uses it, so it does not change `drpQaVersion`.

## [0.19.1] - 2026-12-01

### Fixed

- **`reductionStats`: ISR's counts and dark scale are written** (PIPE2D-2048) — the task read them at the top
  level of `isr_metadata`, but ISR keeps its own scalars in the `isr` section, beside its subtasks' sections, so
  on a real reduction none was written: `darkScale` and `darkScalePerSecond` on r3, and the n-arm counts
  (`nCR`, `nSat`, `nGlitchPairs` and the rest of `ISR_COUNT_METRICS`). They are now read from the section
  (`metrics.reductionStats._isrScalars`), as `detectorMapAdjustment` is from `reduceExposure`'s. From this
  version on `detector_health_qa` gains those rows for each newly measured visit; visits measured before
  keep only their coverage rows until they are measured again. This changes `drpQaVersion`.

## [0.19.0] - 2026-11-30

### Added

- **`drpQa.py calib profiles`: fiber profiles are checked before they are certified** (PIPE2D-1247) — `run`
  measures each candidate `fiberProfiles` calibration, its collection first in the inputs, on any visit of the
  run; `report` writes a Markdown report with a figure of every fiber's wing light along the slits. The report
  says what to do: the measured fibers whose wing fraction is more than 0.01
  (`metrics.fiberProfiles.WING_EXCESS_LIMIT`) above their measured slit neighbours, which stand against
  certifying the calibration as built, apart from those the calibration in force already has; the copies over
  the limit; a detector whose calibration was not the candidate's own; a whole detector whose median wing
  fraction moved; and the profiles that go below -0.1 of their peak (`PROFILE_MINIMUM_LIMIT`), fitted where the
  detector gave nothing usable. Then the fibers over the limit, a row per fiber and an arm per column, and each detector's
  numbers with the change from the calibration in force. Replayed on Run31's build against Run30's, it names
  31 measured fibers on spectrographs 3 and 4 and the rise of b4's wing light.
- **`fiberProfilesQa`: a task that measures a `fiberProfiles` calibration** (PIPE2D-1247) — with a pipeline of
  its own, `pipelines/fiberProfilesQa.yaml`, which the command runs; it is not in `drpQA.yaml`. It stores
  `fiberProfilesQaFibers` (one row per fiber) and `fiberProfilesQaMetrics` (the detector's metrics, long
  format), with the calibration's first visit and the RUN it was read from. Per fiber: width at half maximum,
  core centroid, the share of light and the highest value 4 px or more from the center, the lowest value and
  the swath-to-swath variation; `wingExcess` and `fwhmExcess` against the measured fibers beside it on the
  slit; and `replaced`, with its `donors`, for a profile that is the mean of two to four nearby fibers'
  profiles (drp_stella stores such copies unmarked, and a copy inherits what its donors carry). The stack-free
  measurement is `pfs.drp.qa.metrics.fiberProfiles`, which also sets one calibration against another
  (`compareFibers`). Numbers only: nothing is loaded into qadb or judged. On Run31's r4 it measures the fibers
  reported with a neighbour's light at 0.05 to 0.20 and 12 copies that inherited it; Run30's r4 reads below
  0.02 (`tests/fiberProfiles/`, on the real profiles).

## [0.18.1] - 2026-11-24

### Changed

- **Guider boresight reference** (PIPE2D-1910) — `coordinates.addReferencePositions(..., "boresight")` now
  documents that it takes one shift per `pfs_visit_id`, so it assumes a single pointing per visit. In a raster
  or dither the telescope moves to the next point once the shutters close, within the same visit, so
  `agc_nominal_[xy]_mm` jumps (~90 µm in Run 30's raster) and the one shift lands between the pointings; limit
  the rows to one pointing first (e.g. `shutter_open == 1`). A `test_realData.py` negative control pins it: a
  3.8 µm nominal-to-boresight residual on one pointing, 50 µm across both. No behaviour change.

### Removed

- **`OverlapRegionLinesTask`** (PIPE2D-1375) — `pfs.drp.qa.tasks.overlapRegionLines`, and the `tasks` package
  it was alone in, are gone. Nothing has called the task since the Gen3 conversion, it was not in
  `drpQA.yaml`, and it only drew a plot. Its check, that a sky line seen in two arms of a spectrograph gives
  the same wavelength in both, is not made by any current task.

## [0.18.0] - 2026-11-23

### Added

- **`drpQa.py markReduceFailed`** (PIPE2D-2036) — records a visit's reduceExposure failure in qadb, so the
  dashboard shows it as a verdict instead of leaving it AWAITING. When reduceExposure fails the qaActor
  skips QA and nothing is loaded, so the visit reads as still-pending. This stack-free qadb+opdb subcommand
  writes a `REDUCE FAILED` `qa_gate` verdict (`qa_decided_by="reduceExposure"`, the returnCode in
  `qa_reason`) for each detector the visit exposed (from the opdb), under the actor's collection and a RUN of
  its own. No schema change: `qa_status` is free text, and the row needs only the `data_processing_pipe2d`
  and `pfs_visit` rows the writer makes. The measurement is `pfs.drp.qa.qadb.reduceFailed.markReduceFailed`.

## [0.17.0] - 2026-11-22

### Added

- **Slit-offset QA** (PIPE2D-1677) — the per-fiber spatial and spectral slit offsets carved into a
  `detectorMap_calib` are now checked. The stack-free measurement is `pfs.drp.qa.metrics.slitOffsets`:
  `slitOffsetResiduals`/`flagOutliers`/`offsetSummary` detrend each MTP ferrule and flag per-fiber outliers,
  `crossArmConfirmed` keeps the fibers an outlier in ≥2 arms of a spectrograph (the robust bad-fiber signal),
  and `compareRuns`/`changeSummary` give the run-to-run change (new/cleared/persisted). Validated on stored
  calibrations: it flags the documented bad fibers (SM3 1358/1373/1415 on Run21, SM2 940/941) with no
  single-detector false positives.
  - **`dmLineResiduals` now writes a per-visit slit-offset invariance** — three `reference="slit"`,
    `description="SlitOffset"` rows in `dmLineResidualMetrics`: `maxSpatialOffsetDelta`,
    `maxSpectralOffsetDelta` and (for context, unjudged) `nSlitOffsetChanged`, the visit's slit offsets
    against the calibration's. Normal reduction leaves them untouched (`doSlitOffsets=False`), so a change
    means they were refit or a different calibration was resolved.
  - **New gate check `slitOffsetInvariance`** (fixed, WARN 0.02 px / FAIL 0.10 px, calibration frames) in
    `metrics/registry.py`, with its three metric specs; `nSlitOffsetChanged` is an `EXCLUSIONS` entry. The
    per-fiber outlier count and the cross-arm confirmed set are run-level (reported from the calibration
    comparison), not per-image gated.
  - **`drpQa.py calib validate report` now includes a slit-offset section** — `butlerQueries.readSlitOffsets`
    reads each candidate's `detectorMap_calib` offsets with their MTP ferrule, `calibValidate.slitOffsetHealth`
    flags the outliers and `buildSlitOffsetSection` writes the confirmed set; `--previous <collection>` adds
    the new/cleared/persisted change against the previous run's calibration. A per-candidate
    `*.slitoffsets.parquet` is written beside the report.
  - **Run-to-run trajectory, stored in qadb** — `metrics.slitOffsets.offsetTrajectory` lays the confirmed
    outliers out fiber-by-run (a chronic fiber is confirmed every run, a lasting change steps and stays, fit
    wobble flickers); `plotting.slitOffsets.plotTrajectory` draws the heatmap. `drpQa.py redo` records each
    run's confirmed set in the new `slit_offset_confirmed` qadb table (`qadb.writer.writeSlitOffsetConfirmed`),
    keyed by the observing run so a reprocessing replaces its rows; `qadb.reader.readSlitOffsetConfirmed`
    reads the trajectory back. Needs `spt_qa_database` ≥ 0.8.0 (revision `b2d4f6a8c019`); until the
    migration is applied `redo` logs that it could not record and carries on, so the two can be merged
    independently.

## [0.16.0] - 2026-11-22

### Changed

- **`extractionQa`'s summary plot moved to `pfs.drp.qa.plotting.extraction.plotExtractionStats`** (PIPE2D-2031)
  — the four-panel per-detector summary (chiMed / chiStd / chiAtPeak / resFrac vs fiberId, coloured by
  pfsArmAve) is now drawn by a stack-free function taking the `extQaImage_pickle` arrays, so it can be made
  from the stored pickle alone, outside the stack (the QA dashboard's per-visit page).
  `ExtractionQaTask.drawStats` delegates to it; the stored `extQaStats` PDF is unchanged.

### Fixed

- **`extractionQa` produces output on degenerate frames instead of writing nothing** (PIPE2D-2031) — two
  failures stopped extraction QA from writing any output on frames with few or no fibers reconstructed:
  - a pfsConfig GOOD fiber can be absent from the extracted `pfsArm`; `run` now records NaN for its mean
    flux (`pfsArmAve`) instead of indexing an empty array, which raised an uncaught `IndexError` that failed
    the whole QA pipetask; and
  - when the residual and chi images are all-NaN the detail histograms' percentile range was `(nan, nan)`,
    on which `matplotlib` raised a `ValueError` that `runQuantum` swallowed (so the detector wrote nothing);
    each histogram is now drawn only over a finite range, with a note otherwise.

  Both were seen across visit 156424. A fiber's chi statistics (from the image and detectorMap) are unaffected.

## [0.14.0] - 2026-11-22

### Changed

- **`fitGlobalModel` fits the zenith model's exposure and camera terms jointly** (PIPE2D-1909) — the guider
  analysis' global zenith-frame fit (`pfs.drp.qa.guiders.analysis.fitGlobalModel`) now solves for every
  exposure's offset/rotation/scale and every camera's offset/rotation in one constrained least-squares step,
  rather than fitting the exposure and camera terms in turn. Fitting them in turn, as drp_stella did, did not
  converge once the exposures had rotations as well as the cameras, leaving a few microns in the terms. The
  offset shared by every camera is degenerate with one shared by every exposure, and, with both rotations on, so
  is a rotation of the whole AG ring; the camera terms are pinned to sum to zero, leaving those common parts in
  the exposure terms. The signature and returned `GlobalModelFit` are unchanged. Checked on the committed raster
  fixture, where the camera offsets take the valid-match residual from 9.2 to 5.9 µm.
- **AG conditions' transparency takes each camera's zero point** (INSTRM-3115) — `exposureConditions`
  passes `agMetrics.agCameraZeroPoint` (per camera and detector half) to `magnitudesToTransparency`, and
  `readConditionSpots` now also returns `agc_camera_id` and the detection `flags` (0 where NULL) for it. Without
  it stars on AG3 without RIGHT read 16% low. Needs pfs_utils 7.4.50 or later, which
  also recalibrates the colour term for agcc 2.4.0 and narrows it to 0.5 < BP-RP < 2.8; that calibration applies to
  every visit given, including ones from before agcc 2.4.0, whose values it does not fit.

## [0.13.0] - 2026-11-22

### Added

- **Detector-map residual plots, drawn from stored data** (PIPE2D-1920) — `plotting.dmResiduals`
  adds `plotDetectorResiduals`, which draws one detector image's line residuals from
  `dmLineResidualData`, replacing the retired `dmResiduals` task's 1D and 2D views so the pipeline
  renders no detector-map plot. Per detector, two rows (Δx spatial from traces and line x; Δy
  wavelength from lamp and sky lines) by three columns: a median-residual hexbin face map against
  the calibration detectorMap (drift) and against the visit's own (scatter), and a trend of the
  reserved lines by species with each reference's median, the gate's warn/fail bands (optional
  `limits`), and a reserved median/robust-RMS/outlier box. The Δy trend is in km/s when the
  collection stored it, else pixels. Stack-free, DataFrames in; tested in
  `tests/plotting/test_dmResiduals.py`, with a worked example in `docs/dm-residual-plots.ipynb`.

## [0.12.0] - 2026-11-22

### Added

- **Per-detector reduction-coverage metrics** (PIPE2D-2020) — `reductionStats` now writes `isrRan`,
  `reduceExposureRan` and the derived `reductionStage` (0 raw, 1 ISR, 2 reduceExposure) as whole-detector
  rows of `detector_health_qa`, whatever the reduction did. With the raw anchor below, every exposed detector
  gets a row saying how far its reduction got — even one whose reduction never ran — with no new table or
  migration (the loader is metric-agnostic).

### Changed

- **`reductionStats` anchored on the raw header** (PIPE2D-2020) — the task takes `raw.metadata` as its
  anchor input, so a quantum runs on every exposed detector rather than only where ISR produced metadata;
  `isr_metadata` is now an optional input (as `reduceExposure_metadata` and the ISR header already were).

## [0.11.0] - 2026-11-22

### Added

- **Shaka exposures labelled and reported apart** (PIPE2D-1955) — comparison mode now tags a *shaka* exposure,
  one taken on a `cobraHome-MOD<k>_group<n>` design that lights one group of every `k`-th cobra, with its
  modulus and group. `classifyVisits` gains `shaka`, `shakaMod` and `shakaGroup` columns and a `designNames`
  argument; `comparison.classify.shakaOf`/`shakaLabel` parse and format the label, and
  `comparison.queries.readDesignNames` reads the names, keeping only the one-fiber-group designs so proprietary
  field names stay in the opdb. The fetch summary and the coverage table (`plan.coverage`/`summarize`) report
  shaka arcs and traces on their own rows, apart from the fully lit ones. The judgement is unchanged:
  `linesPerFiber` already allows for the lit fibers (PIPE2D-1935).

## [0.10.0] - 2026-11-22

### Changed

- **`imageQualityQa` no longer parses logs** (PIPE2D-2016) — the ISR, cosmic-ray and reduceExposure log
  connections (`isr_log`, `cosmicray_log`, `reduceExposure_log`) are gone, and with them the ISR/cosmic-ray,
  task-timing and detectorMap-fit scalar columns of `iqQaMetrics` (`isrBadPixels`, `isrTime`, `cosmicRayCount`,
  `cosmicRayPixels`, `cosmicRayTime`, `reduceExposureTime`, `fitChi2`, `fitDof`, `fitXRms`, `fitYRms`,
  `fitXSoften`, `fitYSoften`, `fitNLines`, `fitTotalLines`, `fitReserved*`, `fitTrace*`, `fiber*`). The fit scalars
  and ISR/cosmic-ray counts are read from the reduction's task metadata by `reductionStats` (into
  `detector_health_qa`); the task-timing and per-fiber arrays had no other source and are dropped.
- **Per-species fit statistics from `reduceExposure_metadata`** (PIPE2D-2016) — `iqQaSpeciesMetrics`' `fitXRms`,
  `fitYRms`, `fitXSoften` and `fitYSoften` are read from the `adjustDetectorMap` metadata (`speciesName` and the
  parallel `speciesXRms` … arrays, `metrics.reductionStats.speciesFitStats`), replacing the `Stats for <species>`
  log scraping. `imageQualityQa` gains a `reduceExposure_metadata` input for this. No QA task parses a log now.
- **`calibInputs` reserved RMS from `reductionStats`** (PIPE2D-2016) — `calib inputs`' detector table reads the
  detectorMap fit's reserved-line RMS from the `reductionStats` dataset (`reservedXRms`/`reservedYRms`) rather
  than from `iqQaMetrics`.

### Removed

- **`iqQaMetrics` log-derived columns** (PIPE2D-2016) — as above; the matching `image_quality_qa` columns are
  dropped from qadb (spt_qa_database 0.7.0, revision `3f9b7c1e5a24`).

## [0.8.0] - 2026-11-21

### Added

- **AG seeing and sky transparency for qadb** (INSTRM-3115) — a new `guiders.conditions` module computes the
  `seeing_agc_exposure` and `transparency_agc_exposure` values (the observatory `obsCondition` tool's) from the
  good matches only (`agc_match.flags = GOOD_MATCH`, `agc_data.flags <= 1`) with the shared `pfs.utils.agMetrics`
  calc — the airmass-corrected, PSF-floored seeing and the magnitude-based transparency, aggregated as the
  real-time ag actor log reports them (transparency over the brighter stars, via `agMetrics.summarizeTransparency`).
  `queries.readConditionSpots` reads the spots from opdb; `exposureConditions` aggregates per AG exposure
  (stack-free, tested); `writeConditions` upserts both tables via `qadb.writer`. It runs as a **shadow** of
  `obsCondition` in the loader (`drpQa.py load --ag-conditions`, on by default; `loadCollection(agConditions=True)`):
  with an opdb it computes the conditions of the loaded visits and **logs** what it would write
  (`logConditions`), touching no qadb, so it can be validated in the live chain before taking over the
  writes. Not a `drpQA.yaml` task (the compute reads opdb, not a Butler); the qadb write stays off pending
  the `obsCondition` handoff.
- **Detector health from the reduction's metadata** (PIPE2D-2014) — a new `reductionStats` task in `drpQA.yaml`
  reads the detectorMap fit, scattered-light and PFI-correction scalars from `reduceExposure_metadata`, the n-arm
  counts and dark scale from `isr_metadata`, and per-amplifier gain and read noise from the ISR header, and writes
  them long format (amplifier, metric, value; the measurement is stack-free in `metrics.reductionStats`). The
  loader copies them into qadb's `detector_health_qa`. Stored, not judged: no check reads them, limits come after
  a run of values. The per-amplifier overscan level is not yet recorded by ISR and is not read.
- **Redo a run with an updated pipeline in one command** (PIPE2D-2016) — `drpQa.py redo <run>` reduces the run's
  raw frames (drp_stella's `reduceExposure` with drpActor's per-sequence-type configuration, unless `--reductions`
  names a collection already reduced), measures them with `drpQA.yaml`'s `imageQualityQa`, `dmLineResiduals` and
  `reductionStats`, loads the numbers into qadb, makes the collection's normal values from its own calibration
  frames and prints each beside the same run's value under the previous pipeline (`--previous-collection`, default
  `qaActor/reductions`), judges every frame, and prints the `pfs_qa_dashboard` command that renders the run report
  from qadb. `--only` runs a subset of the stages (`process`, `load`, `values`, `judge`) to resume, and
  `--arm`/`--spectrograph` process only a subset of the detectors (e.g. `--arm b r m` to skip the slow `n`).
  It folds in comparison mode's old `fetch`/`plan`/`run`, reads the opdb in memory, and writes no parquet and
  no report.

### Changed

- **The live qadb reader reads only what changed** (PIPE2D-2025) — `readQadb` with `since` now restricts its
  CTEs to the images whose latest gate was decided at or after `since`, instead of rebuilding `latest`/`newest`
  over the whole collection every call. The output is identical; a live poll does far less work (≈10× fewer heap
  reads on a measured run), which keeps the dashboard responsive while reading a busy summit qadb. An index on
  `(pfs_visit_id, camera_name)` on the number tables turns the remaining scan into a seek — a separate
  `spt_qa_database` change that helps only together with this one.
- **The reduction and measurement are two pipetask commands** (PIPE2D-2016) — comparison mode and `calib validate`
  reduced and measured in one run through `pipelines/qaThresholds.yaml`; they now run `reduceExposure` (less
  `mergeArms`) and then `drpQA.yaml`'s tasks as separate commands, so measurement uses `drpQA.yaml` directly. The
  reduce/measure pipeline labels moved to `comparison.reduction` (the version-bearing module), so adding a task
  bumps the collection version. `pfs.drp.qa.qadb.judge.makeValues` gained a `baseline` collection: a redo's shift
  is against the previous pipeline while the values are stored for and judged on the redo collection.
- **`calib inputs` and `calib validate` read the opdb, not a parquet cache** (PIPE2D-2016) — they take the
  period's visit listing from the opdb (`--opdb-host`) and the measured numbers from the Butler collection; their
  `--data-dir`/`--exports`/`--residuals` no-database mode is gone.

### Removed

- **`pipelines/qaThresholds.yaml` and `bin.src/qaComparison.py`** (PIPE2D-2016) — the combined reduce-and-measure
  pipeline and the separate comparison-mode entry point; `drpQa.py redo` replaces them.

## [0.6.1] - 2026-11-20

### Fixed

- **The qadb tests refuse a database that is not a scratch one** (PIPE2D-2013) — with `PFS_QADB_TEST_DSN` set,
  `tests/qadb` empties the database's QA tables. It now stops, deleting nothing, unless the database's name ends
  in `_test` or `_tests`; run them on a copy (`CREATE DATABASE qadb_tests TEMPLATE qadb`).

## [0.6.0] - 2026-11-20

### Changed

- **Frames are typed from their IIC sequence type, in one place** (PIPE2D-2015) — `metrics.registry.SEQUENCE_TYPES`
  gives each sequence type (`W_SEQTYP`) its frame type, and `registry.frameType(seqType, seqName, illumination,
  obsType)` replaces `frameType(obsType, illumination)`. Both tasks classify through the registry
  (`registry.sequenceOf`, `registry.observationType`) and store the sequence type as read. On Run31's stored
  numbers 5,640 of 18,340 images had no frame type and now none has: 3,885 are darks, 868 fiber-profile
  exposures, 832 dot-roach exposures and 55 engineering exposures. What changes:
  - *New frame types that are not judged*, each with its reason in `registry.NOT_JUDGED` and `EXCLUSIONS`:
    `dark`, `bias`, `fiberProfile`, `dotRoach`, `throughFocus`, `dithered`, `engineering` (the IIC's plain
    `arcs` and `flats`, binned or not), `domeFlat` and `windowed`. Their images stay `UNKNOWN`; `qa_reason` now
    says what the frame is and why it is not judged, and for a frame with no type names the sequence type nobody
    has classified. No image that had a frame type changes type or verdict.
  - *New output columns.* `iqQaMetrics`: `seqType` (`W_SEQTYP` as read) and `lamps` (the lamps the lamp headers
    say were lit, obs_pfs's names joined by `+`). `dmLineResidualSummary` and `dmLineResidualMetrics`: `seqType`.
    qadb needs `seq_type` on `image_quality_qa` and `dm_line_residual_qa`, and `lamps` on `image_quality_qa`
    (PIPE2D-2013). Rows stored without `seqType` are typed by `obsType`, as before.
  - *Darks and biases measure nothing.* `darks`, `masterDarks`, `biases` and `masterBiases` take
    `imageQualityQa`'s path for a dark (`obsType` `dark` or `bias`), which the task reserved for a `scienceDark`
    sequence type the IIC never wrote. They were measured as `unknown` frames before: 880 of Run31's 1,412 n-arm
    darks have a width and a trace-centre offset stored.
  - *The raw header's sequence type stands.* A raw whose `W_SEQTYP` has no measurement of its own is `unknown`
    whatever the pfsConfig header says; the pfsConfig is read only when the raw has no `W_SEQTYP`
    (`lineResiduals.frameType`), and `imageQualityQa` reads the pfsConfig's when the calexp has none.
  - *The lamp of a normal value comes from the header.* `registry.lampOf(seqName, lamps)` gives the lamp the
    header says was lit, the sequence name's only for rows stored without `lamps`, under one spelling per lamp:
    `selector` is `Ne`, `Ar`, `Kr`, `Xe`, `He` where it was `Neon`, `Argon`, `Krypton`, `Xenon`, `Helium`, and a
    quartz frame's is empty (an engineering-fiber quartz had `Halogen`). The values themselves are unchanged
    (Runs 25 to 30: 1,354 of 1,354; Run31: 242 of 242). A row of `qa_normal_value` stored under an old spelling
    still judges the frames it was made for: the gate reads its lamp under the new one (`registry.lampName`).
  - *The visit summary counts frame types that are not judged apart.* `visitRollup.rollupVisits` adds
    `frameType` to its columns, and `drpQa.py summary` prints how many `UNKNOWN` visits are of frame types that
    are not judged, by type, and names the frame type on each `UNKNOWN` visit's line.

## [0.5.0] - 2026-11-19

### Changed

- **Tasks write numbers; one gate gives the verdict** (PIPE2D-2012) — `imageQualityQa` and `dmLineResiduals` no
  longer judge. Every limit is in `metrics.registry.CHECKS` (13 checks, each a WARN and a FAIL), and
  `metrics.gate.gate` gives each image its verdict, from the numbers, the checks and each camera's normal values,
  when the numbers are loaded into qadb. What breaks:
  - *Config fields removed.* A pipeline or `-c` override that sets one fails. `imageQualityQa`:
    `fwhmWarnThreshold`, `fwhmFailThreshold`, `dxCenterWarnThreshold`, `dxCenterFailThreshold`,
    `flagRateWarnThreshold`, `flagRateFailThreshold`, `thresholdsFile`, `extraThresholdsFiles`. `dmLineResiduals`:
    `thresholdsFile`, `xWarnThreshold`, `xFailThreshold`, `yWarnThreshold`, `yFailThreshold`, `xRmsWarnThreshold`,
    `xRmsFailThreshold`, `yRmsWarnThreshold`, `yRmsFailThreshold`.
  - *Output columns removed.* `iqQaMetrics`: `qaStatus`, `qaDecidedBy`, `qaReason`, `thresholdsFiles`,
    `thresholdsSha256`. `dmLineResidualSummary`: the same five and `recommendedAction`. `dmLineResidualMetrics`:
    `status`. The verdict is in qadb's `qa_gate` only; read it with `qadb.reader.readGate`. The tasks' log lines
    (`IQ QA`, `DM line residuals`) carry no status.
  - *`metrics.gate` rewritten.* `gate(iq, lines, twilight, normalValues)` takes the tasks' tables and returns one
    row per image (`visit`, `arm`, `spectrograph`, `frameType`, `qaStatus`, `qaDecidedBy`, `qaReason`);
    `qaDecidedBy` names a check (`width`, `skyOffset`, ...), not a metric. `STATUS_ORDER` is `UNKNOWN`, `PASS`,
    `WARN`, `FAIL`. The thresholds-file functions (`loadThresholds`, `thresholdsPath`, `configThresholds`,
    `taskThresholdsRecord`, `pipelineMismatch`, ...) are gone, with the provisional flag (`qaProvisional`,
    `qaPipeline`).
  - *`MetricSpec`* loses `groupBy`, `physicalLimit`, `tolerance` and `toleranceBy`; the limits are `Check` entries.
- **What is judged differs** (PIPE2D-2012) — verdicts change on stored frames once they are judged again:
  - Science and all-sky frames are judged on two fixed checks: the offset from the calibration (WARN 0.5 px, FAIL
    1 px) and the sky-line residual after the visit's adjustment, in km/s (OH on r, n and m: 0.5 and 1; [O I] on
    b: 1.5 and 2.5). Their width and scatter are stored and not judged; the config's width limits (3.2 and 3.5 px)
    no longer apply to them.
  - Width, line scatter and lines per lit fiber are judged, on arcs and quartz, in per cent from the camera's
    normal value in qadb, not from Run25 medians in a packaged file. A collection with no normal values gets
    `UNKNOWN` on those checks until `drpQa.py values --accept` has stored them.
  - On a visit read with the m arm, the b arm's x offset and the n arm's y offset from the calibration (normal
    values `mArmOffsetX`, `mArmOffsetY`) are subtracted before a science frame's offset is judged.
  - `medDxCenter` is judged only on frames lit through the engineering fibers; `dmLineResiduals`' offsets judge
    the others.
  - An image with no check judged is `UNKNOWN`, with the reason in `qaReason`.
- **qadb schema** (PIPE2D-2012) — the loader needs the `spt_qa_database` schema that goes with this change;
  `tests/qadb/conftest.py` holds it. Against the previous schema: `qa_thresholds`, `qa_threshold_entry` and
  `qa_processing_thresholds` are dropped; `qa_status`, `qa_decided_by` and `qa_reason` are dropped from
  `image_quality_qa`, `dm_line_residual_qa` and `twilight_qa`, with `dm_line_residual_qa.recommended_action` and
  `dm_line_residual_qa_metric.status`; `qa_gate` loses `decided_by_task` and `provisional` and gains `frame_type`;
  `image_quality_qa` gains `n_saturated_lines` and `pct_saturated_pixels`; `qa_normal_value` is added.
  `qa_gate.qa_decided_by` holds the check's name.
- **Twilights are measured and judged by the loader** (PIPE2D-2012) — `drpQa.py load --opdb-host` looks up a
  twilight visit's IIC sequence and, once it has finished and every visit has its `twilightFiberFlux`, measures the
  sequence into `twilight_qa` and judges it, the visits loaded earlier included. No `twilightQaMetrics` dataset is
  written to the Butler, and no RUN is prepended to the collection. Without an opdb, and until the sequence is
  complete, a twilight image is `UNKNOWN`. `metrics.twilight` keeps the measurement (`fiberFlux`,
  `sequenceConsistency`, `sequenceReadiness`); `twilightThresholds`, `twilightVerdict`, `twilightImageVerdict` and
  `twilightThresholds.yaml` are gone, their limits being the three twilight checks of `CHECKS`.
- **Comparison mode measures and gives no verdict** (PIPE2D-2012) — `qaComparison.py` keeps `fetch`, `plan` and
  `run`. `report` is removed with its HTML report, its parquet and CSV files and `comparison.findings`,
  `residuals`, `report` and `persistence`. `comparison.findings.lampsOf` is `comparison.calibInputs.lampsOf`, and
  `metrics.validationVisits.visitExpression` is `comparison.plan.visitExpression`.
- **`comparison.calibInputs`** (PIPE2D-2012) — `lineThresholds` is replaced by `scatterLimits(arm, spectrograph,
  species, visit, normalValues, frameType)`, the gate's scatter limits from a table of normal values. The tasks'
  tables carry no verdict, so the report judges each image with the gate itself (`gateNumbers`, `gateVerdicts`),
  on its width, lines per lit fiber and held-back line scatter; `lineVerdicts`, `parseReason` and the columns
  `lineStatus` and `lineReason` are gone, and `judge` adds a `rules` column. Without normal values the gate gives
  no verdict and the go/no-go rests on the sequence rules alone.
- **`qadb.reader`** (PIPE2D-2012) — `readQadb` also returns `twilightMetrics`, and `readNormalValues` reads a
  collection's normal values. `readGate` returns `frameType` and no `decidedByTask` or `provisional`;
  `metrics.visitRollup` drops the same two columns. The thresholds readers (`thresholdsLayers`,
  `layeredThresholds`, `thresholdsTables`) are gone.
- **`qadb.loader.loadCollection`** (PIPE2D-2012) — takes `opdb` for twilight sequences as well as visit
  descriptions, and `normalValues` to judge with (default: the collection's in qadb). It reads no task config.

### Added

- **`drpQa.py`, one command for the QA jobs** (PIPE2D-2012) — `bin.src/drpQa.py` (`pfs.drp.qa.cli`) has a
  subcommand for each job, imported only when asked for, so those that read only qadb run without the stack:
  `load` (Butler to qadb, with the verdicts), `values` (normal values), `judge` (stored numbers again), `summary`
  (verdict per visit, with an exit status), `calib inputs`, `calib validate`, `fiberNorms`, `agReport`.
- **Normal values per camera** (PIPE2D-2012) — `metrics.normalValues` makes the median of each relatively judged
  metric per camera or arm, frame type and lamp or species from a run's calibration frames (`candidates`), sets it
  beside the value in force (`compare`) and returns the rows to store (`accepted`). `drpQa.py values -c COLLECTION
  --visits FIRST-LAST ...` prints the comparison; with `--accept [NAME]` it stores them in `qa_normal_value`, valid
  from the visit after the calibration frames (`--valid-from`), and judges again every frame from there on. A
  value shifted beyond its check's FAIL is refused, and the value in force kept, unless `--reason` is given; one
  resting on fewer than 3 exposures is left out. `--arms` restricts it to some arms and `--all` lists every value.
- **`drpQa.py judge`** (PIPE2D-2012) — `-c COLLECTION --visits FIRST LAST` judges the numbers qadb holds again,
  with the limits and normal values as they are, and replaces the `qa_gate` rows (`qadb.judge.judgeStored`);
  `--dry-run` writes nothing. For use after a change to `CHECKS`.
- **Sky-line residuals in km/s** (PIPE2D-2012) — `dmLineResiduals` writes `medianDeltaYKms` rows in
  `dmLineResidualMetrics`, for every species with a y residual and against both references, and `dyKmsCalib` and
  `dyKmsVisit` in `dmLineResidualData`: each line's y residual times `c × dispersion / wavelength`, with the
  reference detectorMap's dispersion at the line, positive to the red. No schema change: they are rows of
  `dm_line_residual_qa_metric`. Reductions measured before this have none, and their science frames are judged on
  their offsets alone.
- **`registry.EXCLUSIONS`** (PIPE2D-2012) — what is measured and stored but not judged, each with its reason.
- **Known-fault test** (PIPE2D-2012) — `tests/metrics/test_knownFaults.py` holds a table of faults on stored
  numbers of calibration and engineering visits; each must reach its verdict, and the frames known to be good must
  not fail.
- **`--normal-values` for `drpQa.py calib inputs`** (PIPE2D-2012) — a table of normal values (parquet or CSV) for
  the gate to judge the set's images with; the figures show its limits and `<stem>-gate.csv` every number judged.

### Removed

- **Scripts, and what replaces each** (PIPE2D-2012):

  | Removed | Use |
  |---|---|
  | `loadQadb.py` | `drpQa.py load` |
  | `twilightQa.py` | `drpQa.py load --opdb-host ...`; no separate twilight step |
  | `qaVisitSummary.py` | `drpQa.py summary`, same options and exit statuses |
  | `calibInputsReport.py` | `drpQa.py calib inputs` |
  | `calibValidate.py` | `drpQa.py calib validate` |
  | `fiberNormsQa.py` | `drpQa.py fiberNorms` |
  | `agRunReport.py` | `drpQa.py agReport` |
  | `exportMetrics.py` | none; the function `metrics.readers.exportMetrics` stays |
  | `qaCompareRuns.py` | none; `drpQa.py values` shows a run's shift against the values in force |
  | `judgeScatterThresholds.py` | none; `drpQa.py judge --dry-run` counts the verdicts of a visit range |
  | `plotIqQaTimeSeries.py`, `imageQualityLogQa.py`, `fitDetectorMapLogQa.py` | none |

- **Thresholds files and their machinery** (PIPE2D-2012) — `iqQaThresholds-run25.yaml`,
  `iqQaThresholds-iis-run30.yaml`, `dmLineResidualThresholds-run25.yaml`, `twilightThresholds.yaml` and the
  `make*Thresholds.py` scripts beside them; `metrics.thresholds`, `metrics.calibration`, `metrics.coverage`,
  `metrics.runComparison`, `qadb.compareRuns`, `qadb.store`; `qadb.writer.registerThresholds` and
  `registerThresholdsContent`.
- **The validation visit set** (PIPE2D-2012) — `metrics.validationVisits`, `validationVisits.yaml`,
  `docs/validation-visits.md` and `docs/qa-thresholds.ipynb`. The known faults are the table in
  `tests/metrics/test_knownFaults.py`.
- **Plots of removed code** (PIPE2D-2012) — `plotting.iqQa`, `plotting.thresholds`, `plotting.comparison` and
  `iqQaPlots`. `pfs.drp.qa.plotting` exports the palettes only; `plotting.calibInputs` stays.

## [0.4.1] - 2026-11-19

### Changed

- **AG second moments are read as the stars' variance, for any exposure** (INSTRM-3114) — ics_agccActor stored
  half the variance and now stores the variance; the exposures at half scale are those whose
  `agc_exposure.version_actor` is the literal `"git"`. `guiders.queries.readAgcData` (`mxx`, `myy`, `mxy`) and
  `readAgRun` (`cameras.sigma_pix`) double the moments of those exposures in the query, except on `BAD_SHAPE`
  spots, whose moments are unweighted, so everything downstream is on one scale across the change. `rms_pix`,
  `sigma_pix`, `rms_left_pix`, `rms_right_pix` and `compat`'s `rms` are therefore the stars' sigma, sqrt(2) larger
  than before for the same exposures, and `mxx`, `myy`, `mxy` twice as large. The focus slope is 0.0043 mm/pix^2,
  half of 0.0086, and it and the offset are read from `pfs.utils.agMetrics` (`AG_FOCUS_MM_PER_PIX2`,
  `AG_FOCUS_OFFSET_MM`), which ics_agActor uses: `analysis.FOCUS_PISTON_MM_PER_PIX2` and
  `FOCUS_PISTON_OFFSET_MM` are gone. The FWHM is 2.05 times the sigma: `fwhm_arcsec` and the run report's FWHM
  are what they were, and so is `focus_error_um` from stars without `BAD_SHAPE` (`plotFocus` and `plotFocusFit`
  use only those). `estimateFocusErrors` now leaves `BAD_SHAPE` detections out, as ics_agActor's focus does:
  their moments are unweighted, and they used to enter the medians sqrt(2) above the other stars. Where good
  matches are `BAD_SHAPE` the result changes: in visit 142916 (27% of them) 83 of 236 camera values go, a half of
  the detector being left without a star, and 61 of the other 153 change, by a median of 6 µm (66 µm at most).
  The 1,120 exposures of May 2022 with no `version_actor` are not doubled, so their FWHM is sqrt(2)
  smaller and their focus slope term half what it was. A run fetched before this (its stamp has no `sigmaPix`) is
  rescaled when it is loaded, which is right while every exposure in it was stored at half the variance; fetch
  again a period that reaches past the ics_agccActor release. The fixtures in `tests/guiders/data` hold the
  moments as `readAgcData` now returns them. Needs pfs_utils 7.4.47 or later, set up
  together with this: drp_qa 0.4.0 with that pfs_utils reports FWHM sqrt(2) too small.

## [0.4.0] - 2026-11-19

### Added

- **Saturation and per-species line flux in `imageQualityQa`** (PIPE2D-1922) — `iqQaMetrics` gains
  `nSaturatedLines` (lines on lit fibers with a `SAT` pixel at their `detectorMap` position) and
  `pctSaturatedPixels` (`SAT` pixels among those the lit fibers' traces cover), from the calexp's `SAT` mask plane
  and null without a calexp. `iqQaSpeciesMetrics` gains, per line species, `medLineFlux`, `robustRmsLineFlux`,
  `nFluxLines` and `nSaturatedLines`, measured from `lines`: the inputs to cross-visit lamp stability. None is
  judged, and no config field is added. The measurements are stack-free in `metrics.saturation` and
  `metrics.lineFlux`; `metrics.longFormat.metricsFrame` writes them, and `speciesStats` now skips a species with
  no fit statistic. The validation set records Run30's saturated nightly IIS Kr arcs (13 visits on the r arm and one on the m arm, known
  bad for `nSaturatedLines`, unchecked) in place of its saturated-frame placeholder. The per-species rows reach qadb's `image_quality_qa_species` as they are; the two
  `iqQaMetrics` columns are not in `image_quality_qa` yet.

## [0.3.3] - 2026-11-16

### Changed

- **AG image sizes come from `pfs.utils.agMetrics`, and the FWHM is 21-23% larger** (INSTRM-3069) —
  `guiders.analysis.addImageSizes` (`fwhm_arcsec`) and the run report (`guiders.runAnalysis`) took the second
  moments in `agc_data` as the variance of a Gaussian star. ics_agccActor stores weighted moments, half the
  variance, and the stars are Moffat-shaped: fitted to AG images, their FWHM is 2.9 times the radius of the
  stored moments, where the old code used 2.355. Both now call `agMetrics.storedRadiusToFwhm`: `fwhm_arcsec`
  (and so `plotFocus` and `compat`'s `FWHM`) reads 23% larger; the run report, which also used 0.14 arcsec per
  pixel where the plate scale gives 0.137, 21% (Run 30's median goes from 0.59 to 0.71 arcsec). `rms_pix` and
  `sigma_pix` stay on the stored scale, which ics_agActor's focus calibration uses. `BAD_SHAPE` detections,
  whose moments are unweighted, get no FWHM and are left out of `sigma_pix`: they were up to 3% of a month's
  good matches before July 2026 (up to 12% of a night's camera-half rows change) and none since. Fetch a run
  again before reporting on it: a `fetch` made before this holds the old `sigma_pix`. The report's header says
  what its FWHM is. Needs pfs_utils 7.4.45 or later.

## [0.3.2] - 2026-11-16

### Changed

- **The AG run report names the flag bits it reads** (INSTRM-2800) — `agc_guide_offset.mask` is tested with
  pfs_utils's `GuideOffsetFlag` (new `runAnalysis.isRejectedOffset`) instead of `& 1`, and `readAgRun` binds
  `GOOD_MATCH` and `RIGHT` instead of writing `1` into its SQL (the tables it returns are unchanged). The
  rejected-frames flag also says how many were `TOO_FEW_STARS`, which ics_agActor writes (with `INVALID_OFFSET`)
  when fewer than 3 guide stars matched. Needs pfs_utils 7.4.44 or later.

## [0.3.1] - 2026-11-10

### Fixed

- **A config thresholds layer hashes the same in every process** (PIPE2D-1991) — `metrics.gate.thresholdsDocument`
  wrote each entry's keys in the order of a set, which Python shuffles per process, so the SHA-256 a task recorded
  for its config's fields differed from quantum to quantum and from what `loadQadb.py` rebuilt: the layer was
  left null in qadb ("neither in qadb nor what this drp_qa builds"). The keys are now written in a fixed order.
  Images judged before this keep the SHA-256 they recorded, and their config layer stays null.

## [0.3.0] - 2026-11-10

### Added

- **Verdicts per visit** (PIPE2D-1923) — `qadb.reader.readGate` reads each image's latest `qa_gate` row of a
  collection, and `metrics.visitRollup.rollupVisits` rolls them up to one row per visit: the worst verdict, the count
  of each, the camera, task, metric and reason that decided a `WARN` or `FAIL`, and, given the cameras that exposed
  (`comparison.queries.readVisitCameras`), those without a verdict. `bin.src/qaVisitSummary.py` prints it for a
  collection and visit range, optionally as JSON, and exits 0/1/2/3 for `PASS`/`WARN`/`FAIL`/nothing judged; a
  collection qadb holds no processing of (`qadb.reader.collectionLoaded`) or an unreadable database exits 4, bad
  arguments (a range that ends before it starts among them) 64, and a `--json` file that cannot be written 4.
- **Run comparison** (PIPE2D-1923) — `metrics.runComparison.compareRuns` compares a set of visits' metrics with one
  or more references' (the previous run's set, the run's own first calibration night): per metric, camera and
  population (illumination, frame type, lamp) the two medians, their difference, and `PASS`/`WARN`/`FAIL` where the
  metric declares a tolerance (`medFwhm`, the line-residual scatter). A reference's `WARN` and `FAIL`
  values are left out of its medians. Nothing is stored: `qadb.compareRuns.compareCollections` reads the visits from
  qadb when asked, and `bin.src/qaCompareRuns.py` prints the result, optionally as JSON, with the exit statuses of
  `qaVisitSummary.py`; two references of one name are refused. For callers that hold the tables already (the
  dashboard), `qadb.compareRuns.comparisonTables` turns what `readQadb` read into the tables `compareRuns` takes, and
  `metrics.runComparison.toleranceStatus` judges single relative differences by the same tolerances.

## [0.2.1] - 2026-11-10

### Fixed

- **Each QA table reads back at its own newest RUN** (PIPE2D-1989) — `qadb.reader.readQadb` joined every table to
  the image's latest `qa_gate` row, whose processing is the first task's RUN, so a `dmLineResiduals` rerun alone
  into a newer RUN updated the gate verdict but the reader kept the older line-residual rows. Each table now comes
  from the newest processing of the collection that wrote it for the image, with that processing's thresholds
  layers; `since` stays on the gate row.
- `qadb.tables.gateRows` no longer trips pandas' downcasting `FutureWarning` on the task-presence flags.

## [0.2.0] - 2026-11-10

### Changed

- **Every thresholds layer an image was judged with is cited** (PIPE2D-1991) — a task judges each metric by the
  first of its layers with an entry for the image: its thresholds files, then its config's threshold fields.
  `qa_gate` cited the first layer alone, so a metric a later layer judged (the `medianDeltaX/Y` drift rows of
  `dmLineResiduals`, which the run25 file leaves to the config) had no stored limits. Now `imageQualityQa` and
  `dmLineResiduals` record the config's fields as a layer of their own (`metrics.gate.thresholdsDocument`: the
  table written as a thresholds file, so it has a content hash; `taskThresholdsRecord` lists it after the files
  as `<task>.config`), the qadb loader registers it in `qa_thresholds` under that name when the RUN's stored
  config rebuilds the recorded content (`loader.CONFIG_LAYERS`, `configDocumentOf`; a mismatch is logged and the
  layer left out) and writes every layer, in order, to the new `qa_processing_thresholds`, one row per processing
  (a Butler RUN, which has one config), task and layer: the one record of what judged an image. `qa_gate`'s
  `iq/dm/twilight_thresholds_id` are gone, their values moved in as layer 0 by the migration (spt_qa_database
  0.5.0, `acbd1a9681d6`). `qadb.reader.readQadb` gives each table `thresholdsIds` (its processing's cited ids in
  the order judged, comma-joined; `thresholdsLayers` splits it, `layeredThresholds` gives `judge` the tables) in
  place of `thresholdsId`. `qadb.tables.gateRows` takes no thresholds; `processingThresholdsRows` makes the layer
  rows.
  `metrics.calibration.parseThresholds` reads a document from text, `writer.registerThresholdsContent` registers
  one from bytes.

## [0.1.4] - 2026-11-06

### Added

- **The thresholds an image was judged with read back** (PIPE2D-1988) — `pfs.drp.qa.qadb.reader.readQadb` gives
  every table a `thresholdsId` (the file `qa_gate` cites for the image's task) and returns `thresholds`, the cited
  files' `qa_threshold_entry` rows as the files' tables (the keys stored only in `population`, `species` and
  `seqName`, parsed back into columns), and `thresholdsFiles`, their `qa_thresholds` rows; `thresholdsTables` gives
  them to `metrics.gate.judge`. A reader shows the limits an image was judged by, not ones rebuilt from the files
  its drp_qa ships.

## [0.1.3] - 2026-11-06

### Added

- **Reading qadb back** (PIPE2D-1924) — `pfs.drp.qa.qadb.reader.readQadb` returns what the loader wrote for a
  collection as the Butler tables (`iqQaMetrics`, `dmLineResidualSummary`, `dmLineResidualMetrics`, latest RUN per
  image, one read-only query per table), optionally only the images loaded since a time, and qadb's visit times.
  `comparison.queries.readVisitTimes` reads visits' SpS start times and IIC sequences by visit. The QA dashboard
  that uses both is `pfs_qa_dashboard`.

## [0.1.2] - 2026-11-06

### Changed

- **Twilight judge and loader wording** (PIPE2D-1987) — `twilightQa.py --sequence-of-visit` says `not reduced` for a
  visit with no pfsArm (the drpActor is the one to wait for) and `no tables yet` only when it is reduced; an arm without
  thresholds is `UNKNOWN` per exposure as it is per image, not blank; the loader says `none for these visits in …`,
  since a task that did not run on them leaves none.

### Added

- **The comparison report answers two questions in order** (PIPE2D-1941) — *Calibration set against run25*:
  each detector's FWHM, flag rate and lines per fiber over the set's arcs and traces beside the reference set's,
  lamp by lamp, with the thresholds (`plotSetAgainstReference`); *Daily drift against the current calibration*:
  the nightly arcs' and traces' drift from `detectorMap_calib` per visit, shaded with the reference run's
  calibration images against its own calibration, and the nightly image-quality series. Then the problems and
  the folded detail.

- **Arcs and traces inside a fiberProfiles group are engineering exposures** (PIPE2D-1941) — most cobras hidden,
  the rest dithered: judged, not gated (`classify.ENGINEERING_GROUPS`). The drift figure shows the nightly arcs and
  traces only, with b read with m hollow (PIPE2D-1927).

- **The report shows the drift, not a verdict grid** (PIPE2D-1941) — the Line residuals section plots every
  gated image's offset from `detectorMap_calib`, visit by visit (`plotDriftTimeline`): x from the traces, y from
  the arc lines (`residuals.driftByImage`; a median over lamp species cancels where the species disagree, as the
  b arm's did against the Run30 map), one scale per row, nights named along the top and a dashed line at the first
  visit measured against each new calibration. It replaces the worst-verdict-per-night grid; the Unvalidated
  section's grid is gone too. Those grids took the worst of a night's images and coloured nearly every cell.

- **Science frames are unvalidated** (PIPE2D-1941) — `scienceObject` leaves comparison mode's validated types: its
  images are judged as arcs on their sky lines against thresholds derived from arc lamps, so their verdicts are
  reported with the unvalidated ones until a sky population exists (PIPE2D-1984).

- **A proposal without a category code is a science program** (PIPE2D-1941) — `S26B-047`-style IDs were
  `other`, hence engineering, so comparison mode classed their visits as calibration and the report printed their
  sequence names. `proposalCategory` returns `uncoded` for them, outside `ENGINEERING_CATEGORIES`.

- **Calibration inputs report** (PIPE2D-1941) — `bin.src/calibInputsReport.py --period runNN --collection ...`
  judges a run's calibration set per exposure and detector from comparison mode's measurements, with no calibration
  built from it: the gate and line-residual verdicts, FWHM and reserved-line RMS against the detector's own sequence,
  and each species' line count against the detector's best exposure (lamp warm-up and fading). Reports a go/no-go
  per detector and visit (a grid, a table, a CSV) for whoever builds the calibrations, with the reasons and lamp
  trends behind `--detail`, and a figure of each no-go image's line residuals (the first drawing of
  `dmLineResidualData`). `bin.src/calibValidate.py` then compares candidate calibrations (certified, or rebuilt from
  the pick) on the same visits: offsets and RMS against each, reserved RMS against the visit's map, per detector.
  New stack-free `pfs.drp.qa.comparison.calibInputs`, `comparison.calibValidate` and `plotting.calibInputs`. Comparison mode also now rebases the output chain on every pass
  after the first, and leaves visits without a pfsConfig out of a whole-sequence pass; `observingRuns.yaml` has
  `run31`.

## [0.1.1] - 2026-11-05

### Changed

- **The opdb account is an option** (INSTRM-3089) — `loadQadb.py` and `twilightQa.py` take `--opdb-port`,
  `--opdb-user` and `--opdb-dbname` beside `--opdb-host` (defaults 5432, `public_user`, `opdb`: what they used to
  hardwire), so ics_qaActor can pass its `db.opdb` block through.


## [0.1.0] - 2026-11-05 (w.2026.45)

### Added

- **The twilight check joins the per-image gate** (INSTRM-3089) — `bin.src/twilightQa.py` stores its verdict per
  detector image in the Butler as `twilightQaMetrics` (`metrics.twilight.twilightImageVerdict`: the detector's level
  offset with its arm's RMS and patch, `UNKNOWN` for the unjudged n arm), in a new RUN prepended to the collection
  it read (`qadb.store`; `--no-store` skips it), judged with the shipped `twilightThresholds.yaml` and recording
  it. The qadb loader treats it as a third task, `twilightQa`: `twilight_qa` mirrors the table and `qa_gate` takes
  the worst of the image's tasks, citing `twilight_thresholds_id` (`spt_qa_database` 0.3.0). `--qadb-host` then
  loads the judged visits itself; a failed store or load prints the verdicts and metrics in full and exits 5, so a
  caller's log keeps them. `--sequence-of-visit` reports in its exit status (0 judged, 6 judged with a `WARN` or `FAIL`,
  3 pending, 4 not a twilight, 5 not written), for ics_qaActor to log, and `-o` is optional: nothing goes to disk unless asked.

- **Twilight sky flats are judged against their own sequence** (PIPE2D-1973) — the new `twilightFluxQa` task, in
  `drpQA.yaml`, stores each lit fiber's median flux on a twilight as `twilightFiberFlux` (any other visit stops at
  its header, before the pfsArm is read), and
  `bin.src/twilightQa.py` compares each sequence's exposures (`pfs.drp.qa.metrics.twilight`): each detector's level
  (`twilightLevelOffset`, every exposure), and on exposures bright enough to be flats (b-arm S/N ≥ 15) the field's
  RMS beyond noise (`twilightResidRms`) and its deepest coherent patch (`twilightPatch`), with the RMS of the mean
  and half-difference of each fiber's b and r residuals as diagnostics. Verdicts per exposure and arm: `PASS`,
  `WARN`, `FAIL` or `TOO_FAINT`. Thresholds are provisional (level 2/3 %, RMS 1.5/2.5 %, patch 2.5/4 %; the n arm is
  not judged). The validation set gains Run21 and two twilight known-bad entries (b1 through 121949–121952, b4 in
  123320), checked by known-bad coverage, and Run29's b-arm patch in 145073 as unconfirmed. Raws from before the
  `W_SEQTYP`, `W_SEQNAM` and `W_SEQID` cards (Run21) need the task's `assumeTwilight` and the CLI's `--sequences`.
  `twilightQa.py --sequence-of-visit VISIT` judges a visit's sequence only once it is a finished twilight with every
  visit's tables stored (the opdb's `iic_sequence_status` and `visit_set`), and otherwise does nothing: for running
  after every visit.

### Changed

- **The "cloudy" Run25 twilight (134334–134337) is an unconfirmed known-bad entry** (PIPE2D-1973) — it was listed
  from its obslog note, as `skyFluxUniformity` (unchecked). The cloud shows in its spectrum (bluer in b, redder in
  r than the clear nights' at the same brightness) but not across the field: it is as uniform as any clear night,
  within its sequence and against other nights. It keeps the metric so that it labels no other, and no longer counts
  among the entries coverage must catch.

## [w.2026.43] - 2026-10-29

### Added

- **The end-of-run AG report has a section per camera** (INSTRM-2466, INSTRM-2982) — each camera's flags and a
  figure of its matched stars, FWHM per detector half, focus against the others, presence, clusters of rejected
  matches and position-model error. Two new flags, both direction-free: rejected matches clustered on one side of a
  camera's detector, on it alone (`runAnalysis.findRejectionClusters`), and a camera position model that is off,
  from a 2×2 fit of its residuals across the detector (`runAnalysis.fitModelErrors`). `readAgRun` reads a sixth
  table, `grid`: the paired and good matches, their positions and residuals on a 4×4 grid over each detector.
  `runPlotting.plotCamera` replaces `plotPerCamera`, and `plotFocus` keeps the run-wide panels.

- **End-of-run AG report** (INSTRM-2466) — `bin.src/agRunReport.py fetch|report --period runNN` reports how the AG
  cameras and the guide loop did over an observing run: flags (a camera that stopped matching stars, rejected or
  missing guide frames, offsets accepted from fewer than 3 matched stars, visits with unusual settled jitter,
  cameras with unusual image sizes), a camera-presence map, stars and FWHM per camera and detector half, AG1/3/5
  against AG2/4/6, guiding, focus and acquisition plots, and `metrics.json`. New `guiders.queries.readAgRun`
  (five aggregated reads of a period) and the stack-free `guiders.runAnalysis`, `guiders.runPlotting` and
  `guiders.runReport`.

- **The QA tasks record the thresholds files they judged with** (PIPE2D-1976) — `iqQaMetrics` and
  `dmLineResidualSummary` gain `thresholdsFiles` and `thresholdsSha256`: each file judged with, in the order judged,
  and the sha256 of its content then, comma-separated (empty when judged by the config fields alone;
  `gate.thresholdsRecord`). The qadb loader cites those, by content, rather than what the drp_qa that loads ships
  under the names the stored config gives: a file changed or renamed since is cited as it judged, and a layer the
  config class gained later is not registered. A registration that stopped before its entries is completed on the
  next load, and a malformed record leaves that image's id null, logged, rather than stopping the load.
  `registerThresholds` takes the `name` to record.

- **QA results load into qadb** (PIPE2D-1385) — `pfs.drp.qa.qadb` copies the tables `imageQualityQa` and
  `dmLineResiduals` write to the Butler (`iqQaMetrics`, `iqQaSpeciesMetrics`, `dmLineResidualSummary`,
  `dmLineResidualMetrics`) into qadb's `image_quality_qa`, `image_quality_qa_species`, `dm_line_residual_qa` and
  `dm_line_residual_qa_metric` (`spt_qa_database` 0.2.0), the same columns in snake_case, keyed by the processing
  (collection and Butler RUN: `data_processing_pipe2d`, with the drp_qa that wrote it and the reducing pipeline's
  versions), the visit and the camera. The thresholds files the tasks judged with are registered by content in
  `qa_thresholds` and `qa_threshold_entry`, and `qa_gate` gets each image's worst verdict across the tasks, with the
  deciding task and metric, the mode and whether it is provisional. Every write is `INSERT ... ON CONFLICT DO
  UPDATE`, and a long table's rows of each loaded image are deleted before its reload, in the same transaction, so a
  collection can be loaded again after a re-judgement; a version a later load does not know keeps the one recorded.
  Thresholds are cited only on the images the task judged, as each image records them (below); a table that records
  none falls back on its RUN's stored config and the files this drp_qa ships under those names.
  `loadCollection` is the one entry point, for
  qaActor after a visit's pipetask (`loadVisit`, INSTRM-3040), comparison mode and backfill;
  `bin.src/loadQadb.py` runs it, with `--dry-run` writing parquet instead. `readMetrics` gains `withRun`, the
  Butler RUN of each row, and `log`, where its progress goes. `tests/qadb/` runs the statements on SQLite (and on PostgreSQL with `PFS_QADB_TEST_DSN`).

- **IIS frames judged on the engineering fibers** (PIPE2D-1954) — an IIS arc or quartz ("ImageQuality (Ne)",
  "(Kr)", "(Halogen)": the IIS lamps through the 16 engineering fibers per spectrograph) takes the regular arc or
  quartz path on those fibers, which drp_stella's `reduceExposure` measures lines and traces on: `litFibers(...,
  engineering=True)` gives the lit fibers, so `medFwhm`, `linesPerFiber` and `pctFlagged` are measured, and the
  calexp widths are fitted on the engineering fibers. Before, both IIS branches reported sparse, on the belief that
  the arc catalogue did not match those fibers; a Run27 IIS arc's `lines` holds about 160 lamp lines per
  engineering fiber on r. `iqQaMetrics` gains `illumination` (`full` or `iis`), and the gate treats it as a
  population column with a default (`gate.DEFAULT_POPULATION`): an entry that doesn't name it is for full-slit
  frames, so every existing threshold keeps its meaning, and an IIS frame is judged only by an entry naming
  `illumination: iis` (the IIS file below). The five Run27 unlit-spectrograph IIS arcs of the validation set name
  `linesPerFiber` and stay `unchecked`: their sequence name, "ImageQuality", names no lamp, so no entry keyed by
  sequence matches them, and their stored metrics predate the IIS measurement. The comparison report says "FWHM
  not measured (before PIPE2D-1954)" for IIS rows stored without one. The pfsConfig is a second witness of IIS, the one drp_stella
  goes by (`engineeringLit`: the spectrograph's engineering fibers all `GOOD`), since 7 n-arm calexps of Run30
  lack the lamp headers. `addSpecies` reads the lamp of an IIS sequence from its parentheses ("ImageQuality
  (Ne)" gives `Ne`), so IIS populations split by lamp like the PFI arcs.

- **IIS thresholds** (PIPE2D-1954) — `iqQaThresholds-iis-run30.yaml`, the default of the new `extraThresholdsFiles`
  config field (further files judged after `thresholdsFile`), derived and adopted by `makeIisThresholds.py` from
  Run30's nightly IIS frames (the IIS Ne and Kr arcs and halogen quartz, 15 nights) reduced afresh on one pipeline
  (`u/wtg/qa-iis/003b`; the metrics are `tests/metrics/data/iqQaMetrics-iis-run30.parquet`). Run30 joins the
  validation set's reference runs for the IIS frames alone: 42 known-good entries, less 148829 n4 (its IIS lamp
  header read off, so drp_stella fitted the sky line list; known bad on `medDxCenter`, 1.98 px) and the night of
  149593–149595 (SM2 and SM4 moved). Every entry names `illumination: iis`: `medFwhm` 3/5 % above each detector
  and lamp's median (not judged: the n-arm Ne arc, whose 15 faint lines per fiber scatter 2–4 %, and the m arm,
  taken one night), `linesPerFiber` 25/50 % (arcs) and 2.5/5 % (quartz) below each arm and sequence's median,
  `medDxCenter` at the config's 1/2 px, and no `pctFlagged`. The 14 known-good nights pass; the two faults warn.
  The per-arm percentile entries are not judged either: they would judge only an IIS lamp with no entry of its own,
  for which Ne and Kr pooled are no reference. The two files record different pipelines (obs_pfs w.2026.40 and
  w.2026.43), so comparison mode marks an image provisional against the pipeline of the layer that judged it
  (`gate.layerPipelineMismatch`, `findings.taskPipelines`); `taskPipeline` keeps returning the first file's.

- **`readAgcData` reads `camera_enabled`** (INSTRM-3057) — `agc_match.camera_enabled`, a nullable boolean: False for a
  spot from a camera that ics_agActor left out of its fit (INSTRM-2919), NA for rows written before the column.
  `selectEnabledCameras` selects the rest, taking NA (or no column) as enabled, and `selectFittedMatches` the valid
  matches among them. The fits that combine the cameras use only those, as the guider did: the boresight fit of
  `fitGuiderModel`, the exposure terms of `fitGlobalModel`, `guideErrorsByExposure`, the rates of `fitDriftRate` and
  the exposure focus errors of `estimateFocusErrors`, as do the visit means of
  `estimateGuideErrors(recenterPerVisit=True)`. Per-camera results keep them, with a `camera_enabled` column. Every
  guider plot draws a disabled camera's points as crosses, names it "AGn (disabled)" in labels, legends and titles,
  greys a panel of its own and strikes it out in the camera cartoon; the averages the plots take over the cameras
  (each exposure's guide error and pointing mean, the mean at the boresight, the exposures' focus errors, the FWHM
  medians, `plotFocusByAG`'s reference and zero point) leave it out, and the title says so.
  `docs/guider-plots.ipynb` has a sample. Needs the opdb migration `f3a8d61c2b57` (spt_operational_database) on the
  database read.

- **Known-bad coverage** (PIPE2D-1934) — `pfs.drp.qa.metrics.coverage.knownBadCoverage` reports, for each
  known-bad validation entry, whether every image it covers with its metric measured is judged and reaches its
  verdict under the thresholds the gate uses, per image (a `dmLineResiduals` table's rows per species count as one
  image, at their worst). Known-bad entries take `unchecked: <reason>` when no check can give their verdict;
  `tests/metrics/test_coverage.py` fails on a confirmed entry that is neither caught nor unchecked, or both. Before
  it, entries naming a metric that had stopped being judged (`nLines`, `pctFlagged`) went unnoticed. Unchecked: the
  16 b-arm `pctFlagged` baselines, the 5 Run27 unlit-spectrograph `ImageQuality` arcs (IIS frames, PIPE2D-1954) and
  the Run25 cloudy twilight, whose metric is now `skyFluxUniformity`, a check still to be written (PIPE2D-1973):
  nothing measured on a twilight sees cloud, and FWHM is not measured there. An `unchecked` entry is held to its
  reason: it fails once its metric judges any of its images, or once it matches no data. `lineResiduals.judgedRows`
  (the rows and metrics `dmLineResiduals` judges, shared by `residualVerdict` and coverage) and
  `lineResiduals.residualTaskThresholds` (the task's thresholds from a duck-typed config, which `DmLineResidualsTask`
  now uses) let stored tables be judged as the task judges them.

- **`dmLineResiduals` stores the frame type, and judges trace scatter on quartz frames** (PIPE2D-1956) —
  `dmLineResidualMetrics` and `dmLineResidualSummary` gain `obsType`, the observation type from the raw header's
  `W_SEQTYP` as `imageQualityQa` classifies it (`trace` for a quartz, `arc`, `twilight`, ...; the pfsConfig header
  stands in when the raw's lacks the card: Run25 and Run26 pfsConfigs lack it, which left those runs' first judge
  pass at `unknown`), a population column of the thresholds file: trace centroids scatter two to three times more on an arc's faint continuum than on
  a quartz, and one population with the quartz traces they failed 14–20 % of Runs 25–27's healthy arcs. The
  line-residual thresholds are derived per observation type as well, and the scatter metrics also get a tolerance
  per detector, species and observation type in the registry. `thresholdsFile` defaults to
  `dmLineResidualThresholds-run25.yaml`, made by `makeLineResidualThresholds.py` from the derivation over
  `u/wtg/qa-thresholds/010`: trace centroids on quartz frames and the Ar, Kr, Ne and Xe lines judged in x per
  detector, WARN 20 % and FAIL 50 % above the detector's known-good median, and the lamp lines in y at WARN 50 % and
  FAIL 150 % (y moves more between runs: Run26's arcs reach 2.4× Run25's medians at worst, Run27's faults 3–70×),
  136 of 168 entries. A detector's quartz trace scatter repeats to about 1 % within a run and differs 20 % between detectors, so a pooled percentile flagged
  regular trace sets 10 % above the reference maximum, and a percentile over one run's arcs does not transfer to the
  next (Run29's flagged 20–70 % of Runs 25–28's healthy arcs); against the per-detector median, Runs 25, 26 and
  28–30 fail at most one standard arc or trace set an image a run and warn on a few percent (b1 and r1 traces at the
  end of Run26, b-arm Xenon arcs), and Run27 fails the SM1 defocus (1.7–4×). The scatter derivation keeps the
  calibration's own input visits (zero against the calibration is the drift's concern). Not judged, with the reason
  in each entry's provenance: the mercury and cadmium lines, whose y scatter is intrinsically variable; trace
  centroids on arcs and twilights; and the sky-line species. A
  `known_good` entry takes `metrics`, the metrics it is a reference for, and `excludeMetrics`: Run29's trace sets are
  b2 and n4's image-quality reference but not their scatter one, which Run25 gives like every other camera's.
  `bin.src/judgeScatterThresholds.py` judges comparison mode's exported
  scatter with a thresholds file, run by run: the acceptance check an adoption must pass. Comparison mode's scatter
  table is by observation type, and tables stored before the column, or that stored `unknown`, take it from
  `iqQaMetrics`.

- **Run25's period ends on its last science night, 2025-11-30** (PIPE2D-1956) — the IIS trace sequence of
  2025-12-02 (135903–135904), post-run engineering with no sequence name, is no longer judged as Run25.

- **Engineering sequences are unvalidated in comparison mode** (PIPE2D-1956) — a bootstrap, an IIS `ImageQuality`
  frame, a health check, a `LineCheck` or a `DetectorMap test` (`ENGINEERING_SEQUENCES`, by sequence name) taken as a
  `scienceTrace` or `scienceArc` lights a handful of fibers or takes lamps off the calibration recipe, and its lines
  scatter like a fault's; they are judged and reported in the *Unvalidated* section, not gated.

- **b2 and n4 quartz take their reference from Run29** (PIPE2D-1938) — reduced with one pipeline, Runs 25–30 agree
  with Run25 in `medFwhm` to within 3 % everywhere but b2 quartz (SM2's slit refocused on 2026-03-11) and n4 quartz
  (Run25's width is the outlier). Run25's trace entries leave those two out, Run29's detectorMap set holds them alone,
  and `referenceRuns` is `[25, 29]`. The thresholds are re-derived from `u/wtg/qa-thresholds/010`, every validation
  visit reduced afresh with the comparison's pipeline, which the file now records (so the gate's provisional marking
  has a reference), and adopted by `makeRun25Thresholds.py`: b2 quartz WARN/FAIL 3.424/3.490 px and n4 quartz
  3.331/3.396 px from Run29; b-arm Argon `medFwhm` no longer judged (under a line per lit fiber, the known-good
  exposures scatter −4 to +2 %). Re-judged, Runs 28–30 drop from 41, 57 and 32 flagged images to 1, 3 and 3. The
  gate and drift fixtures are remade from 010 (`makeGateFixtures.py`, `makeDriftFixture.py`); the drift fixture now
  carries both references and the twilights' sky species.

- **Per-camera selectors in the validation set, and a guard on `--fresh`** (PIPE2D-1938) — entries take `cameras`
  and `excludeCameras` (`b2`, `n4`), so a detector's known-good values can come from another reference run; the
  thresholds notebook takes `EXTRA_COLLECTIONS`, read beside the run for such reference runs. `qaComparison.py run
  --fresh` stops when its pipeline label has no reductions of the period while another label has, since that would be
  the whole reduction again where a judge pass was meant (`--new-pipeline` overrides; `plan` warns):
  `butlerQueries.freshPipelines`, `cli.unexpectedPipeline`.

- **`dmLineResiduals` in the thresholds pipeline and comparison mode** (PIPE2D-1956) — `pipelines/qaThresholds.yaml`
  runs it beside `imageQualityQa`, and a judge-only comparison pass runs both (`plan.JUDGE_TASKS`). Comparison mode
  reads `dmLineResidualSummary` and `dmLineResidualMetrics`, writes them and `lineResidualFindings-<period>.csv` beside
  the report, and adds a *Line residuals* section: verdicts per detector and night, recommended actions, problems, and
  the scatter of the lines held back by arm and species against the reference run's
  (`pfs.drp.qa.comparison.residuals`). `lineResiduals.wideResiduals` pivots the long table to a column per metric,
  with the calibration's input visits and the sequence, for `calibrate` and the fixtures; the thresholds notebook
  reads the task's tables into its cache and derives `robustRmsDeltaX`/`robustRmsDeltaY` thresholds from the
  `RESERVED` lines against the visit's detectorMap, each calibration's own inputs left out, into
  `dmLineResidualThresholds-<run>.yaml`. `makeDriftFixture.py` reads that cache. `findings.describeImages` is the
  shared tail of the gate's and the residuals' findings.

- **`bin.src/exportMetrics.py`** (PIPE2D-1921, PIPE2D-1956) — per-detector QA tables from a Butler collection to parquet,
  for the validation visits or a visit range, with progress. `readers.readMetrics` gains `visitRange` and `progress`;
  `readers.exportMetrics` writes the files. `makeDriftFixture.py` is remade from its output.

- **Detector-map line residuals** (PIPE2D-1921, PIPE2D-1956) — new task `dmLineResiduals` (`drpQA.yaml`), per
  detector, measuring every line of `lines` against two references (`reference`): `detectorMap_calib` (`calib`),
  the drift, and the visit's own adjusted `detectorMap` (`visit`), whose `RESERVED` lines test how well it predicts
  lines it was not fitted to. Over the lines the visit's detectorMap fit marked `DETECTORMAP_USED` or
  `DETECTORMAP_RESERVED`, less `BAD` ones, with no re-selection or clipping and with trace centroids kept on arcs: per
  reference, line species and line set (`statusType` `BOTH`, `USED`, `RESERVED`), `medianDeltaX` and
  `robustRmsDeltaX` (trace centroids and lamp lines), `medianDeltaY` and `robustRmsDeltaY` (lamp lines), measured
  minus reference, `nLines` and `linesPerFiber`, in long format (`dmLineResidualMetrics`, with each metric's verdict
  and the visit's `cameraSet`, e.g. `brn`, `bm`); a detector whose fit marked no line is measured over all its good
  lines (`UNFITTED`, `fitted` false), being reduced against the calibration unadjusted. One row per detector
  (`dmLineResidualSummary`): `qaStatus`, `recommendedAction` (`NOMINAL`, `APPLY_SHIFT`, `RECALIBRATE`,
  `INSUFFICIENT_DATA`, `UNJUDGED`) and the calibration used (`calibId`, `calibRun`, its creation date and input
  visits); `readers.readCalibValidity` looks up its validity range. One row per line (`dmLineResidualData`), with its
  residuals against both references, for plots drawn afterwards; none is drawn as the task runs. `USED` trace rows
  are sampled there to `maxTraceRowsPerFiber` (100) per fiber, since a fit can keep millions. Judged: against
  `calib`, over `BOTH` (or `UNFITTED`) lines, the median x offset of traces and median y offset of lamp lines; a
  median at WARN (1 px) is `APPLY_SHIFT`, at FAIL (2 px, short of drp_stella's 3 px line-search radius)
  `RECALIBRATE`; lamp lines' x offset is judged only where a thresholds file names it. Against `visit`, the robust
  RMS of `RESERVED` lines (`xRmsWarnThreshold` and the like, `RECALIBRATE`), NaN and so not judged until derived
  from the validation set. A robust RMS against the calibration, judged only where a thresholds file names it, and
  any crossing on `UNFITTED` lines are `RECALIBRATE`. Run25 SM3 after its calibration block sits 1.4 px off in y:
  unconfirmed in the validation set for `medianDeltaY`; Run27 before 140477, reduced against a calibration built
  later, is known-bad (SM3 `medianDeltaX` WARN, SM2 `medianDeltaY` FAIL) in place of the missing stale-calibration
  case. Findings from the validation run are in `docs/qa-domain-notes.md`. The off-zenith Helium tests (150779,
  150782) leave the validation set: their expected flexure WARN does not hold.
  Logic in the stack-free `metrics.lineResiduals`.

- **Judging on the fibers lit** (PIPE2D-1935) — new `iqQaMetrics` columns `linesPerFiber` (unflagged lamp lines per
  lit fiber on an arc, unflagged trace centroids per lit fiber on a quartz), `nLitFibers` and `nFibers` (the
  detector's `GOOD` fibers, and those plus the ones hidden behind a black dot, from the pfsConfig; `litFibers`),
  and `nTraceRows`. On the arc-line path `pctFlagged` is now taken over the lamp lines of lit fibers, without the
  trace centroids an arc also records, and the quartz calexp trace width is measured on the lit fibers, so a quartz
  lighting one fiber group no longer falls back to `fiberProfiles`. Comparison mode judges daily arcs and traces
  measured this way; rows without `nLitFibers` still skip `nLines` and `pctFlagged` there. 149217 is dropped from
  the validation set: its pfsConfig lights every fiber. An IIS quartz (`DATA-TYP` `FLAT`, `W_IISQTH`), which
  `getLamps` reads as a science-fiber quartz (PIPE2D-1953), is now classified IIS and reported sparse, as IIS arcs
  are, rather than falling back to `fiberProfiles`; judging IIS frames is PIPE2D-1954.
  `iqQaThresholds-run25.yaml` judges `linesPerFiber` in place of `nLines`: 25 %/50 % (arcs) and 2.5 %/5 % (quartz)
  below each arm and sequence's Run25 known-good median, b Argon not judged (`makeRun25Thresholds.py`). The Run30
  one-group arcs (149398, 149881, 150367, 150413) are no longer known-bad and pass; the obstructed frames are
  known-bad for `linesPerFiber`. The validation fixture gains `linesPerFiber`, `nLitFibers` and `nFibers`,
  from `u/wtg/qa-thresholds/005` (004's reductions with `imageQualityQa` rerun).

- **Pipeline-version check** (PIPE2D-1938) — the thresholds file records the pipeline that reduced its visits
  (`pipelineVersions`: datamodel, obs_pfs, drp_stella; optional, so the schema stays at version 2), and
  `gate(..., pipeline=)` adds `qaProvisional` and `qaPipeline`, marking a verdict on a reduction made with another
  or an unknown pipeline provisional (`pipelineMismatch`). New `iqQaMetrics` column `calexpRun`, the RUN of the
  calexp judged: `readers.readReductionPipelines` reads the versions from the `pfsArm` in that RUN's header, `utils.provenance.pipelineVersions` parses them and `commonPipeline` checks
  a set was reduced with one pipeline. Comparison mode's report counts the provisional verdicts; the derivation
  notebook records the pipeline. README: re-baselining at each summit stack upgrade.

- **`qaComparison.py --cadence`** (PIPE2D-1938) — judge only the arcs and traces of a cadence (`set`, `daily`,
  `single`), e.g. the calibration sets, so a fresh reduction of a run's sets doesn't reduce its daily frames too.

- **Comparison mode** (PIPE2D-1929) — `bin.src/qaComparison.py` (`fetch`, `plan`, `run`, `report`) gates every
  image of an observing run against the Run25 thresholds. `pfs.drp.qa.comparison` lists a period's visits from
  the opdb (`queries`), says whether each is a calibration or science and whether the gate judges it
  (`classify`), plans the `pipetask` runs with `drpActor`'s per-sequence-type config (`plan`), writes a finding
  for each `WARN`/`FAIL` image (`findings`) and builds a self-contained HTML report (`report`). Daily
  single-exposure arcs and traces are reported apart from calibration sets, and not judged on `nLines` or
  `pctFlagged` until PIPE2D-1935. The observing
  runs and their pre-run periods are in `comparison/data/observingRuns.yaml`. New plots in
  `pfs.drp.qa.plotting.comparison`: `plotMetricComparison`, `plotNightlySeries`, `plotVerdictGrid`. The report leads with verdict tiles, a coverage chart and problems (findings grouped by
  metric, arm and setup, those the validation set expects folded away), with the detail collapsed. An image with
  nothing judged is `NOT JUDGED`, with the reason (no method for the type, IIS lamp, FWHM from `fiberProfiles`, no
  FLUXSTD FWHM, twilight), and `UNKNOWN` only when a measured metric has no threshold for its population.

- **GitHub Actions CI** — `.github/workflows/tests.yml` runs the stack-free test suite on Python 3.12 and
  3.13; `.github/workflows/lint.yml` runs `ruff check .` and `ruff format --check .` over the whole tree.
  Both are blocking.

- **Repository is now Ruff-clean** — `ruff check .` and `ruff format --check .` both pass, and CI gates
  on them. `examples/` is excluded (out-of-order imports and cross-cell names are inherent to notebooks);
  `E501` is ignored because `ruff format` already enforces `line-length` for code and what remains are
  long regexes and report strings the formatter will not split; `RUF001`–`RUF003` are ignored because
  Greek letters and typographic dashes are intentional in a scientific package.

- **`tests/conftest.py`** — skips test modules that import the LSST/PFS stack at module scope when the
  stack is unavailable, so the stack-free suite can be collected and run in CI. Add new stack-dependent
  modules to `_STACK_MODULES`.

- **Validation visit set and threshold derivation** (PIPE2D-1914) — `pfs.drp.qa.metrics.validationVisits`
  loads `data/validationVisits.yaml`, visits with known verdicts, each assigned to an observing run;
  `metrics.calibration.calibrate` derives WARN/FAIL from the reference run (Run25) per population (arm and `obsType`; flag rates per species) from the known-good `iqQaMetrics`,
  rounded outwards to a step set by the scatter, with a distribution-free interval on FAIL, and checks
  each known-bad visit against its expected verdict; `writeThresholds`/`readThresholds` keep them as a versioned YAML file for the
  judgement step; `metrics.readers.readMetrics` reads the metrics from
  a Butler; `plotting.plotThresholds` draws the result. `docs/qa-thresholds.ipynb` is the step-by-step
  procedure, from reducing the visits (`pipelines/qaThresholds.yaml`, with `drpActor`'s per-sequence-type
  config) to review; `docs/validation-visits.md` describes the set, and `docs/qa-principles.md` holds rules
  R1–R7 and the metric checklist. `pyyaml` is now a dependency.

- **Known-good validation visits are Run25 only** (PIPE2D-1933) — the loader rejects a `known_good` entry
  outside `referenceRuns`; other runs give `known_bad` entries only, as fault examples, and are compared
  with Run25 by comparison mode (PIPE2D-1929). `summarizeGood` describes the known-good values of a metric
  with no derived thresholds, per population.

- **One gating path for `imageQualityQa`** (PIPE2D-1915) — `pfs.drp.qa.metrics.gate.gate` judges `iqQaMetrics`
  rows against layered threshold tables: a `writeThresholds` file first, then the config. Each image gets
  `qaStatus` with the metric that decided it (`qaDecidedBy`, new column) and the reasons (`qaReason`, new
  column). A NaN value gets no verdict; an infinite one is judged. New config field `thresholdsFile`. `pfs.drp.qa.metrics.registry` declares each metric's direction, units,
  reference and populations once, for derivation and gating; `MetricSpec` and `METRIC_SPECS` moved there from
  `calibration`, which re-exports them.

- **`imageQualityQa` can fail a quartz, and says when it judged nothing** (PIPE2D-1917) — `qaStatus` is
  `UNKNOWN`, not `PASS`, when no metric was judged. A quartz whose calexp measurement is unusable falls back to
  the `fiberProfiles` widths, as one without a calexp did; such a FWHM (`traceOnly`) is not a measurement, so
  `MetricSpec.notMeasuredWhen` keeps it out of gating and derivation, and its `pctFlagged` (zero by construction)
  is `NaN`. `medFwhm` on a quartz measured from its calexp is judged per arm by a thresholds file's
  `obsType=trace` entries. `nLines` now counts the rows of `lines` on every path. New `obsType` values
  `twilight` and `dark` (were `science`), neither measured. `imageQualityLogQa.py` tells `UNKNOWN` from a
  missing result (`NOT_RUN`).

- **Run25 thresholds adopted** (PIPE2D-1917) — `thresholdsFile` defaults to `iqQaThresholds-run25.yaml`, shipped in
  `pfs/drp/qa/metrics/data` with the script that makes it from the PIPE2D-1914 derivation: `medFwhm` (arcs) and
  `nLines`, quartz `nLines` set by hand, twilight `nLines` not judged. A relative
  `thresholdsFile` is looked up there (`gate.thresholdsPath`). Changes verdicts.

- **`pfs.drp.qa.crossDispersion`** (PIPE2D-1918) — trace width on a calexp, each fiber fitted jointly with its
  neighbours (`measureImageWidths`), and `profileFwhm`, the half-maximum width of an oversampled fiber profile.
  FWHM includes the pixel response, as `SdssShape` and `fiberProfiles` widths do. `docs/trace-widths.ipynb`
  is the comparison behind the choice.

- **`pfs.drp.qa.utils.provenance`** (PIPE2D-1918) — the calibrations a dataset was made with, read from its
  Butler provenance rather than looked up again.

- **Quartz `medFwhm` is judged** (PIPE2D-1918) — `iqQaThresholds-run25.yaml` gains b, r and n quartz entries,
  derived from the Run25 validation visits rerun with the calexp width (`u/wtg/qa-thresholds/004`); m-arm quartz
  `medFwhm` is not judged, its derivation being below the sample floor. The gate fixtures now come from that run, and the
  config regression check keeps the `003` run (`iqQaMetrics-config.parquet`). Changes verdicts.

- **`medFwhm` is judged per detector and lamp** (PIPE2D-1942) — WARN 3 % and FAIL 5 % above the Run25 known-good
  median of each arm, spectrograph, `obsType` and lamp (`MetricSpec.tolerance`, `thresholds.deriveTolerance`); the
  per-arm percentiles judge only an image with no such median. `calibrate` adds these rows (`method` `tolerance`),
  thresholds files record each entry's `method` (schema version 2; version 1 still reads), and `plotting.plotTolerances` draws them. m-arm quartz is now
  judged. No Run25 known-good arc or quartz fails. Changes verdicts.

- **Obstructed Run30 frames are known-bad for `nLines`** (PIPE2D-1942) — 150115, 150116, 150641 and 150642
  named `pctFlagged`, which is no longer judged; `nLines` is what fails them, and now its known-bad check covers them.

- **`pctFlagged` is no longer judged** (PIPE2D-1929) — the shipped thresholds file has one entry for it with
  neither WARN nor FAIL, which overrides the `flagRate*Threshold` config fields: their n-arm 15/20 % sits below
  the known-good n-arm Neon sets of Run25 and Run30. Changes verdicts.

- **`iqQaSpeciesMetrics`** (PIPE2D-1915) — the per-species `fitDetectorMap` statistics, in long format
  (`pfs.drp.qa.metrics.longFormat`), replacing the `fitSpeciesXRms_<species>`/`fitSpeciesYRms_<species>`
  columns of `iqQaMetrics`, which are gone. `imageQualityLogQa.py` reads it.

- **`pfs.drp.qa.guiders`** — empty `coordinates`, `queries`, `analysis` and `plotting` modules for the
  guider tools moving from `pfs.drp.stella.utils.guiders`, and a `guiders` CI job that runs
  `tests/guiders/` with pfs-utils (installed `--no-deps`).
  `tests/guiders/conftest.py` provides a `makeAgcData` fixture for synthetic AG data (PIPE2D-1895).

- **`opaqueColorbar`** in `pfs.drp.qa.utils.plotting`, from `pfs.drp.stella.utils.quality`. Unlike the
  original, it restores an alpha of 0 or `None` (PIPE2D-1895).

- **`pfs.drp.qa.guiders.coordinates`** — the guider tools' frame, sign and unit conventions. Positions are
  in hardware coordinates, converted from the opdb once by `opdbToHardware`; offsets are center minus a
  named reference (`addOffsets`, columns `dx_<reference>_um`); columns carry their units; and unit
  helpers replace bare factors. Also the AG constants, `rotXY`, and the zenith-frame conversions
  (`pfiToZenith`, `zenithToPfi`) from drp_stella's `ag_to_zenith_offset`, which take hardware
  coordinates rather than negated y. Constants are renamed with their units (`agcCameraCenters` is
  `AGC_CAMERA_CENTERS_MM`, ...) (PIPE2D-1896).

- **`pfs.drp.qa.guiders.queries`** — the guider tools' opdb and butler readers. Each takes a
  `pfs.utils.database.opdb.OpDB` and binds its parameters. `readAgcData` replaces drp_stella's four AG
  readers: one query for all the visits, one row per matched spot (every match flag; `agc_match_flags`
  says which are valid), positions in hardware coordinates, a fresh index, and the columns listed in
  `AGC_DATA_COLUMNS`. INST-PA and, before 2025-03-21, `m2_off3` come from the raw headers through a Gen3
  butler (`readInstPa`, `find_W_M2OFF3`). Also `readAGCStars`, `readPfsDesign`, `readSpSInfo` and
  `readTelStatus`. Compared with drp_stella: `readAGCStars` has its missing comma, the schema's
  `*_designed` column names, and a qualified `guide_star_ra`, and reads only the visit's own config;
  nothing calls `pd.set_option`; an exposure without a tel_status row keeps its stars; `shutter_open`
  doesn't depend on spectrograph camera 1; `readSpSInfo` keeps visits in no sequence; NULL
  `agc_data` flags get RIGHT from the centroid, as ics_agActor reads them; and
  `find_W_M2OFF3` names the right visit in its error
  (PIPE2D-1897).

- **`pfs.drp.qa.guiders.compat`** — drp_stella's `readAGCPositionsForVisitByAgcExposureId`,
  `readAgcDataFromOpdb`, `readAGCStarsForVisitByPfsVisitId` and `readAGCStarsForVisitSetByPfsVisitId`,
  as wrappers of `readAgcData` that keep their arguments and columns and raise a `DeprecationWarning`
  (PIPE2D-1897).

- **`pfs.drp.qa.guiders.analysis`** — the guider tools' fits and statistics, taken out of drp_stella's
  plotting routines. They take DataFrames, return their results, and modify neither their inputs nor
  shared state: `fitGuiderModel` (`showGuiderErrors`'s boresight and per-camera fits, configured by
  `GuiderFitConfig` and returning a `GuiderFit` in place of `GuiderConfig`'s cache of transforms),
  `fitGlobalModel` (`ag_to_zenith_offset`'s fits, in hardware coordinates), `selectStars`,
  `smoothAgcData`, `estimateGuideErrors`, `fitDriftRate`, `comparePfsUtilsPositions`
  (`compareAGCPfsUtils`), `addImageSizes`, `estimateFocusErrors` (one left/right focus estimate for
  `plotFocus` and `plotFocusByAG`), `averageByFocusPosition` and `correctAgActorFocus`. Fits predict
  the new `model` reference. Fits and averages use only valid matches (`agc_match_flags == 1`, see
  `selectValidMatches`), keeping the others in their output. Compared with drp_stella: `MeasureXYRot` gets offsets in microns, not
  positions in mm; each camera's transform is fitted to its own stars; `solveForAGTransforms` refits;
  the guide error cut is matched to stars by exposure; smoothing follows each star and leaves IDs
  and flags alone; the per-visit references and closed-shutter data work in `estimateGuideErrors`;
  drift rates keep x and y apart; `compareAGCPfsUtils` averages over the first N exposures, gives
  pfs_utils UTC rather than the opdb's HST, and wraps `delta_theta` (whose sign flips, as it is now
  in hardware coordinates); focus positions round correctly; the INSTRM-2501 correction applies to
  each visit before 122129 whatever the others; and the zenith fits no longer append to
  `pandas.DataFrame._metadata` (PIPE2D-1898).

- **`boresight` and `model` references** in `pfs.drp.qa.guiders.coordinates`: `boresight` is
  `estimateGuideErrors`'s `nominal0` moved by each visit's shift, from the stars seen most often in
  that visit; `model` is where a fit in `analysis` puts each star (PIPE2D-1898).

- **Guider regression tests on real AG data** — `tests/guiders/test_realData.py` runs the guider
  analysis on engineering visits of Run 30 (a focus sweep, a raster scan, an all-sky exposure), read
  through the `realAgcData` and `realAgcStars` fixtures from `tests/guiders/data/` (0.63 MB of parquet,
  made by `makeGuiderFixtures.py` there) (PIPE2D-1900).

- **`pfs.drp.qa.guiders.plotting`** — drp_stella's guider plots: `showAgcErrorsForVisits`,
  `showAgcErrorsForVisitsByCamera`, `showGuiderErrors` and `showGuiderErrorsByParams` (drawing a `GuiderFit`, with
  the plotting options of `GuiderConfig` in `GuiderPlotConfig`), `showTelescopeErrors`, `plotDriftRate` (a
  `DriftFit`), `plotGuideErrors` (`estimateGuideErrors(plot=True)`), `plotPfsUtilsComparison` (`compareAGCPfsUtils`),
  `plotFocus`, `plotFocusByAG`, and the helpers `FormatCoord`, `ShowFocusFit` and `showAGCameraCartoon`. They take
  DataFrames or `analysis` results, never the opdb; draw on given axes or figure, without pyplot state; return a
  `GuiderPlot` of their artists; and update the colorbars they are given, as ics_pfsPlotActor needs. Cameras are
  `agcCameraIds` (0-5) rather than `AGC` (1-6), and `plotFocus`'s `mmToMicrons` is gone. Compared with drp_stella:
  `showAgcErrorsForVisits` plots center minus nominal (its signs were flipped); 2-D axes work in every helper; axes
  can be given without the figure; `plotFrac` subsets every array; per-visit means reach every panel; label colours
  match the cameras; float camera IDs work; per-camera XY panels take any number of cameras; closed-shutter points
  are plotted, and open-shutter ones once; `plotFocusByAG` applies `onlyGuideStars`; titles give the visit range and
  say "closed shutter"; `showTheta` and an axes-only `showTelescopeErrors` work; the arrows' legend works with
  matplotlib 3.9; FWHM points are drawn once; the cursor readout reads correctly and needs no database; and the
  averages use only valid matches. `plotFocus` joins each half's FWHM medians whatever `connectMedian`, as
  drp_stella did, and its focus-error legends name every camera, greying and striking out any with no data
  (INSTRM-3036). As in drp_stella, every plot titles the figure, also on given axes, and `plotFocus`'s colorbar
  sits beside the top focus-error panel, where a caller's `tight_layout` leaves it clear. `README.md` has a
  "Guider tools" section, and the notebook `docs/guider-plots.ipynb` describes each plot (what it shows, its data,
  how to read it, what to look for) beside
  an annotated sample drawn from the tests' AG data; with `USE_OPDB = True` it runs on the opdb and checks the
  readers and fits the plots don't use. `docs/guiders-migration.ipynb` runs each drp_stella guiders call beside its
  drp_qa replacement, on a real opdb (PIPE2D-1899).

- **`pfs.drp.qa.plotting`** — the QA plots, moved unchanged out of `dmResiduals`, `dmCombinedResiduals`,
  `iqQaPlots` and `utils.plotting` (into `plotting.dmResiduals`, `.dmCombined`, `.iqQa` and `.palettes`), which
  re-export them. The subpackage imports no Butler, stack or task module, so the plots can be drawn from stored
  data; `tests/plotting/` checks that and smoke-tests each plot. `plot_detectormap_residuals` takes a
  `DetectorGeometry` (a `DetectorMap` still works), and `dmCombinedResiduals.make_report` wraps the page
  generator `plotting.dmCombined.reportFigures`. `FitStat`/`FitStats` move to `pfs.drp.qa.metrics.fitStats`.
  Rendered output is unchanged (PIPE2D-1916).

### Changed

- **`iqQaData` is written only on request** (PIPE2D-1962) — `imageQualityQa` gains `doWriteLineData`, default off.
  The table holds every row of `lines` measured, with its width and centre offset, and nothing reads it back: about
  21 MB per detector for an arc, 2 MB for a quartz and 80 MB for a twilight, mostly unsampled trace centroids
  (1.18 GB for the 34 detectors of Run25 visits 140005, 140141 and 134336). Gating and threshold derivation read
  `iqQaMetrics`. The connection stays, so the `imageQualityQa_config` of earlier RUNs, which names it, can still be
  read (the qadb loader and `qaComparison report --version` read it). `run` returns the table as `lineData` (was
  `iqQaData`). Collections written before keep their `iqQaData`.

- **Validation set** (PIPE2D-1934) — the Run27 SM1 defocus is known-bad for the line scatter, `robustRmsDeltaX`,
  as well as `medFwhm`: the trace sets and the Ar, Ne, Kr and r/n Xe arcs, which fail at 1.7–4× each detector's
  Run25 median (not HgCd, whose scatter is not judged, nor b-arm Xenon, the one noisy population). Removed: the
  suspected faults 149883 ("Home"), which every metric passes, and 150661 (screen in the wrong position), whose
  b-arm trace scatter fails but for which no metric can be named; and the five unconfirmed Run25 SM3
  `medianDeltaY` entries on traces, which measure no y.

- **Comparison mode's scatter table splits the b arm by camera** (PIPE2D-1927) — the scatter of the lines held back
  has a `bReadWith` column, `m` or `r` for the camera the b arm was read with (from `cameraSet`) and empty for the
  other arms, so each run's report shows the b arm read with m beside the b arm read with r, and its heading names
  the groups the table has. The gate does not split b-arm populations by camera set: the b-arm trace scatter does
  not depend on it, and its one effect, the b arm's offset from `detectorMap_calib` when read with m, is
  `dmLineResiduals`' `medianDeltaX`, which supersedes `iqQaMetrics`' `medDxCenter`.

- **`dmLineResidualData` samples `RESERVED` trace rows too** (PIPE2D-1956) — `maxTraceRowsPerFiber` (100) now caps
  each fiber's `RESERVED` trace rows as well as its `USED` ones, evenly in y. `RESERVED` trace rows were kept whole
  and made up 77–79 % of the rows on a quartz or twilight visit (~350–400 per fiber; 140141 and 134336 in
  `u/wtg/qa-thresholds/010`, ~110 MB per visit). Lamp and sky lines and `UNFITTED` rows are still stored whole, and
  the statistics still use every line, so a trace statistic recomputed from the table is an estimate.

- **`iqQaSpeciesMetrics` holds the softening, and traces** (PIPE2D-1956) — per species, `fitXSoften` and
  `fitYSoften` beside `fitXRms` and `fitYRms`, read from the same `Stats for <species>` lines of the
  `reduceExposure` log, and a `Trace` species. `longFormat.speciesStats` still returns the lamp species' RMS pair.

- **`dxCenter` is measured minus calibration** (PIPE2D-1921), the sign of drp_stella's residuals and of the drift
  metrics, in `iqQaData` and `crossDispersion`; `medDxCenter` changes sign with it. Verdicts are unchanged (judged on
  `|medDxCenter|`), but `iqQaMetrics` stored before this change, the validation fixtures among them, hold the opposite
  sign.

- **Comparison mode reuses earlier versions' reductions** (PIPE2D-1918) — by default, a new drp_qa version now
  reuses the reductions an earlier version's comparison of the period made, as `--fresh` already did, and judges
  them again; it no longer reduces them a second time. A comparison's own verdicts are read, counted and skipped from
  the runs it wrote (`butlerQueries.ownRuns`), not from its output chain, which also holds those earlier
  collections: their verdicts were counted as judged, read into the report and skipped by `pipetask`.

- **`imageQualityQa` calexp and fallback widths** (PIPE2D-1918) — `iqQaData` gains `fwhmIntrinsic` (without the
  pixel response) and `snr`, and `fluxErr` is the fit's error, no longer 1. The `fiberProfiles` fallback reads
  each profile at half maximum, not drp_stella's second moment, which varied 2.3-3.7 px across detectors
  whose profiles agree; changes `medFwhm` where quartz falls back. `profileYStride` defaults to 100 (was 50);
  `profileHalfWidth` is deprecated and ignored; `minPeakSN` is now the significance of the fitted trace flux. The joint
  fit computes each pixel edge's Gaussian integral once, searches only near its first pass's width on the second,
  and on a science frame fits only the flux standards: about 1.7x faster on a quartz, ~10x on a science frame.

- **`pfs` and `pfs.drp` are PEP 420 namespace packages** — the `pkgutil`-style `python/pfs/__init__.py` and
  `python/pfs/drp/__init__.py` are removed (and no longer ship in the wheel), matching `drp_stella`, `pfs_utils` and
  `datamodel`. Module names are unchanged (PIPE2D-1904).

- **`FluxCalQA` takes the databases** — `FluxCalQA(butler, opdb, qadb, ...)` now requires a
  `pfs.utils.database` `OpDB` and `QaDB` and queries them with bound parameters, replacing its own
  `psycopg2.connect` calls. Needs `pfs_utils` 7.4.18 or later. `main()` still reads the opdb on `pfsa-db`
  (PIPE2D-1893).

- **`scipy` is a declared dependency** in `pyproject.toml`, for the guider fits (PIPE2D-1895).

- **matplotlib 3.10 or later is required** (`pyproject.toml`), for `Axes.bxp`'s `orientation` (PIPE2D-1916).

- **CI's `guiders` job is now `deps`** and runs every stack-free test, not only `tests/guiders/`. A test
  needing packages beyond the standard library goes in a `tests/` subdirectory listed in `_OPTIONAL_DIRS`
  (PIPE2D-1913).

- **`comparePfsUtilsPositions` uses the AG actor's model** — pfs_utils's positions of the guide stars
  come from the chain ics_agActor uses for its nominal positions (the new `agActorPositions`: pfs_utils's
  `Subaru_POPT2_PFS` with each AG exposure's field center, PA, ADC and M2 positions and detector half),
  and match the guider's to 0.2 µm on Run 30 data. drp_stella's `compareAGCPfsUtils`, and so this function
  until now, used `CoordinateTransform`'s `sky_pfi` mode, pfs_utils's model for the cobras, which is about
  550 µm off. `agcStars` needs only the stars' catalogue columns. It no longer fails under pandas 3, where
  pfs_utils clamped a read-only parallax array (PIPE2D-1900).

- **`smoothAgcData` smooths only valid matches** — each valid match is averaged with the star's other valid
  matches, and invalid ones are left as they are. Smoothing every row averaged invalid matches, hundreds of microns
  off, into the valid ones: on the tests' all-sky exposure (148258) the valid matches' x scatter went from 19.7 to
  89.4 µm, where it now falls to 15.9 µm (`testRealDataSmoothValidMatches`). `estimateGuideErrors` and
  `fitDriftRate` already gave it only valid matches (PIPE2D-1899).

### Deprecated

- **`dmResiduals` and `dmCombinedResiduals`** (PIPE2D-1956) — replaced by `dmLineResiduals`; they warn
  (`FutureWarning`) when constructed. Both run through the next observing run, so their statistics can be compared
  with `dmLineResiduals`' verdicts; then they are removed.

### Removed

- **`dmResiduals` and `dmCombinedResiduals`** (PIPE2D-1956) — replaced by `dmLineResiduals`, which measures the same
  lines against the calibration and the visit's detectorMap without re-selecting or clipping them. Retired after a
  comparison on Run30's fresh reductions: medians agree to under 0.002 px, robust RMS to 5–14 %, and the two tasks
  measure the same RMS on every image `dmLineResiduals` flagged. Their plots (`plotting.dmResiduals`,
  `plotting.dmCombined`) and `metrics.fitStats` go with them; `dmLineResidualData` is plotted after the fact.

- **`uv.lock`** — it had gone stale (`uv lock --check` failed) and nothing used it: CI installs its packages
  without it, and the code runs in the LSST stack. It is now in `.gitignore`; `uv sync` still works and writes a
  local lockfile (PIPE2D-1906).

- **Log-artifact tests** — the `TestRealLogs` class in `tests/test_fitDetectorMapLogQa.py` depended on
  `run28-dm-02.log` / `run28-dm-03.log`, which are not in the repository, so all eight tests always
  skipped and provided no coverage.

- **Unused `database` pytest marker** — the marker declaration and the `-m 'not database'` filter in
  `addopts` are removed from `pyproject.toml`. No test in the repository was ever marked with it, so the
  filter was a no-op.

### Fixed

- **`loadQadb.py` names a missing collection** (PIPE2D-1385) — `pfs.drp.qa.qadb.collectionExists` is checked before
  anything is read, so a mistyped collection is one line, not daf_butler's traceback from the first query.

- **`showTelescopeErrors` plots the azimuth offset on-sky** (PIPE2D-1971) — `agc_guide_offset.guide_delta_az` is a
  coordinate offset, the difference of two azimuths, where `guide_delta_el` is on-sky (likewise `guide_delta_ra`
  and `guide_delta_dec`, INSTRM-2923). Plotted as read against δalt with equal aspect, as drp_stella did, the δaz
  axis was stretched by 1/cos(alt), 1.3-2.6 at Run30's altitudes. The panels now show δaz·cos(alt), and the plot's
  `data` carries it as `daz_cosalt_arcsec` beside `daz_arcsec` as read; `readAgcData`'s columns are unchanged, and
  `queries.AGC_DATA_COLUMNS` describes both conventions. On the real-data fixtures hypot(δaz·cos(alt), δalt) matches
  hypot(δRA·cos(dec), δdec) per AG exposure to 0.1%.

- **Task logs at INFO** (PIPE2D-1938) — `docs/qa-thresholds.ipynb` and comparison mode's fresh reductions ran
  `pipetask --log-level PFS=INFO`, but the tasks log as `pfs.<task>`, lowercase, so their INFO lines (the fit
  statistics `imageQualityQa` parses among them) were missing from the stored logs; a bare `INFO` sets only
  `lsst`. They now run with `--log-level pfs=INFO`, as drpActor sets it.

- **`imageQualityQa` measures quartz from the calexp** (PIPE2D-1918) — the calexp trace width used a
  `profileHalfWidth` 7 aperture, wider than the 6.17 px fiber pitch, so it took neighbouring traces as
  background, flagged nearly every sample, and every Run25 quartz fell back to `fiberProfiles`. Each fiber is
  now fitted jointly with its neighbours (`crossDispersion.measureImageWidths`), on every calexp path (trace,
  arc fallback, FLUXSTD). Changes `medFwhm` on quartz and on those paths.

- **`dmResiduals` import** — `getDescriptionCounts` is now imported from
  `pfs.drp.stella.fitDetectorMap`. The former `pfs.drp.stella.fitDistortedDetectorMap` module no longer
  exists in `drp_stella`, so `DetectorMapResidualsTask` failed to import and the `dmResiduals` pipeline
  task could not run.

- **`drpQA.yaml` builds as a whole** — `imageQualityQa` declared `pfsConfig` as a plain input while
  `extractionQa` and `extractionQaCombined` declare it as a prerequisite, so `pipetask build` of the whole
  pipeline failed with `ConnectionTypeConsistencyError`; running one task at a time with `#label` hid it. It
  is now a prerequisite there too, still optional (`minimum=0`), and in `skyArmSubtractionQa`, so a pipeline
  combining it with `extractionQa` or `fluxCalQa` builds as well. `tests/test_connections.py` reads every
  task's connections from source, without the stack, and checks that no dataset type is declared both
  ways (PIPE2D-1913).

- **`fluxCalQa` import** — `FilterCurve` and `TransmissionCurve` are imported from
  `pfs.drp.stella.fitFluxReference`; `pfs.drp.stella.fitReference` no longer exists (PIPE2D-1913).

- **`plot_residual` with pandas 3** — the binned wavelength panel called `.agg("median", robustRms)`.
  Older pandas took `robustRms` as `numeric_only` and computed the median; pandas 3 raises, which left both
  residual-by-wavelength panels of `plot_detectormap_residuals` empty. It now calls `.agg("median")`. Its
  per-fiber `groupby().apply()` no longer warns about operating on the grouping columns (PIPE2D-1916).

- **`get_fit_stats` at zero dof** — with zero degrees of freedom and zero residuals, the softening solve
  raised from `scipy.optimize.bisect` and `dmResiduals` wrote nothing for the quantum. `softenFit` is now NaN
  there, as it already was at zero dof with nonzero residuals (PIPE2D-1916).

- **`plot_detector_summary_per_desc` on matplotlib ≥ 3.10** — seaborn 0.13 passes `vert` to `Axes.bxp`,
  which matplotlib 3.10 pending-deprecates and 3.11 deprecates for removal in 3.13. The plot now passes
  `vert=None`, so matplotlib uses `orientation`, whose default is vertical. The output is pixel-identical.
  This needs matplotlib 3.10, now the minimum in `pyproject.toml` (PIPE2D-1916).

## [w.2026.35] - 2026-08-31

### Added

- Added a new `imageQualityQa` workflow that writes `iqQaData`/`iqQaMetrics` with per-quantum status and supports
  post-hoc time-series plotting via `iqQaPlots` and `bin.src/plotIqQaTimeSeries.py`.

- Added stack-free log QA/report tools (`bin.src/fitDetectorMapLogQa.py`, `bin.src/imageQualityLogQa.py`) and associated
  tests/documentation for the image-quality pipeline.

- **`AGENTS.md`** — single source of instructions for AI coding assistants, with
  `CLAUDE.md`, `GEMINI.md`, and `.github/copilot-instructions.md` as symlinks to it.

### Changed

- **Build and packaging** — `pyproject.toml` is now the single source of build, lint, and test configuration. Ruff
  replaces Black, isort, and Flake8. EUPS `setup -r .` still works via
  `ups/drp_qa.table`, but there is no longer a build step.

- **Lint and format sweep** — every pre-existing QA module reformatted under Ruff (`line-length = 110`,
  `target-version = "py312"`), including `typing.Union`/`Optional`
  → PEP 604 unions and `typing.Iterable` → `collections.abc.Iterable`. No behaviour changes. LSST camelCase naming is
  preserved; the corresponding pep8-naming rules are in the ignore list.

### Removed

- **SCons build** — `SConstruct`, `bin.src/SConscript`, `tests/SConscript` and `ups/drp_qa.cfg`. The `bin/`
  directory is no longer generated; scripts are run as `python bin.src/<name>.py` (`tests/SConscript`:
  PIPE2D-1913).

- **`setup.cfg`** and **`mypy.ini`** — superseded by `pyproject.toml`. No static type checker is configured for this
  repository.
