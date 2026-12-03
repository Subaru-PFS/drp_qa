r"""``drpQa.py calib biasDark``: check a candidate master bias or dark before it is certified.

``measure`` does the work that needs the Butler, in three stages, and stores tables in the output
directory; ``report`` writes the Markdown report and its figures from them, without the stack.

    drpQa.py calib biasDark measure --bias bias=u/me/bias.new --dark run31=u/me/dark.new \\
        --prefix u/me/masters --heldout 153799 153952 154075 154221 \\
        --reference 155810 155811 155812 -o masters-run31
    drpQa.py calib biasDark report -o masters-run31

A candidate is ``LABEL=COLLECTION``: ``--bias``, ``--dark``, or a dark with the bias it was built
with. The label names its collections under ``--prefix``, so a rebuilt candidate takes a new one.

``halves``
    Each candidate's input frames, read from its header, are reduced again as its build reduced
    them and combined in four halves: alternate frames, and early against late. One detector at a
    time, its four halves combined at once, and the reduced frames (205 MB each) are removed
    before the next. A detector whose
    halves are already under the prefix is not built again without ``--rebuild``, which builds
    them anew beside the old ones; the newest are read. A dark of 120 frames takes about 2 h, and
    a bias of 270 about 2.5 h. The noise of each master is then measured from its halves.
``heldout``
    ``--heldout`` names dark frames that are in no master, of the run the candidates are for and
    of the length of a science exposure. They are reduced with the candidates and with the
    masters in force, the variance each pair shares and what is left of each frame are measured,
    and the reduced frames are removed. Name at least two of one length; four give six pairs.
``reference``
    ``--reference`` names reduced science exposures (``--reference-collection``): the variance on
    their sky-fiber traces is what the masters' noise is a share of.

A stage with nothing to do is skipped; ``--stages`` picks some. Everything is written under
``--prefix``; the shared collections are only read.
"""

import argparse
import datetime
import itertools
import json
import shlex
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from pfs.drp.qa.comparison import calibMasters as cm
from pfs.drp.qa.metrics import masterNoise as mn
from pfs.drp.qa.utils.cliOptions import Words, addButler, addInput

__all__ = ["candidates", "main"]

#: The CCD detectors, by arm.
ARMS = {"b": (1, 2, 3, 4), "r": (1, 2, 3, 4)}

STAGES = ("halves", "heldout", "reference")

#: What each of `calibMasters.removeCommands` does, for the log.
REMOVALS = ("remove the reduced frames", "remove their collection")

#: The collection the held-out frames reduced with the masters in force go to, under the prefix.
IN_FORCE = "inForce"

# What a worker process needs: set by `_start` in each.
_state: dict = {}


def candidates(args) -> dict[str, dict[str, str]]:
    """Return the candidates given, by kind: each one's ``label`` and ``collection``.

    Raises
    ------
    SystemExit
        Neither is given, or one is not ``LABEL=COLLECTION``.
    """
    out = {}
    for kind in cm.KINDS:
        item = getattr(args, kind)
        if item is None:
            continue
        label, equals, collection = item.partition("=")
        if not equals or not label or not collection:
            raise SystemExit(f"--{kind} {item}: give LABEL=COLLECTION")
        if label == IN_FORCE:
            raise SystemExit(
                f"--{kind} {item}: the label {IN_FORCE} names the masters in force; choose another"
            )
        out[kind] = {"label": label, "collection": collection}
    if not out:
        raise SystemExit("give a candidate: --bias LABEL=COLLECTION, --dark LABEL=COLLECTION, or both")
    return out


def detectorsOf(args) -> list[tuple[str, int]]:
    """Return the detectors to work on: every CCD, or those of ``--detectors``."""
    if not args.detectors:
        return [(arm, spectrograph) for arm, each in ARMS.items() for spectrograph in each]
    out = []
    for name in args.detectors:
        if (
            len(name) != 2
            or name[0] not in ARMS
            or not name[1].isdigit()
            or int(name[1]) not in ARMS[name[0]]
        ):
            raise SystemExit(f"--detectors {name}: a CCD is b1 to b4 or r1 to r4")
        out.append((name[0], int(name[1])))
    return out


def reduceInputs(args, cands: dict, kind: str) -> list[str]:
    """Return the inputs a candidate's frames are reduced with: a dark's bias goes first."""
    first = [cands["bias"]["collection"]] if kind == "dark" and "bias" in cands else []
    return first + list(args.inputs)


def heldOutInputs(args, cands: dict) -> list[str]:
    """Return the inputs the held-out frames are reduced with for the candidates: theirs first."""
    return [cands[kind]["collection"] for kind in reversed(cm.KINDS) if kind in cands] + list(args.inputs)


def heldOutLabel(cands: dict) -> str:
    """Return the label of the candidates' held-out collection: the dark's, or else the bias's."""
    return cands["dark" if "dark" in cands else "bias"]["label"]


class _Runner:
    """Runs the commands of a stage, each into its own log, and counts them."""

    def __init__(self, args, total: int):
        self.args = args
        self.total = total
        self.done = 0
        self.started = time.time()
        self.logs = Path(args.output) / "logs"

    def __call__(self, name: str, command: list[str]) -> int:
        """Run one command and return its exit status."""
        return self.together([(name, command)])

    def together(self, commands: list[tuple[str, list[str]]]) -> int:
        """Run commands at the same time, each into its own log; return the first exit status that is not 0."""
        for name, command in commands:
            self.done += 1
            print(f"\n# {name} ({self.done} of {self.total})\n{shlex.join(command)}", flush=True)
        if self.args.dry_run:
            return 0
        self.logs.mkdir(parents=True, exist_ok=True)
        running = []
        for name, command in commands:
            safe = "".join(char if char.isalnum() or char in ".-" else "_" for char in name)
            log = self.logs / f"{datetime.datetime.now():%Y%m%dT%H%M%S}-{safe}.log"
            stream = log.open("w")
            running.append(
                (name, log, stream, subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT))
            )
        worst = 0
        for name, log, stream, process in running:
            status = process.wait()
            stream.close()
            worst = worst or status
            print(f"{name}: exit {status}; log: {log}", flush=True)
        elapsed = time.time() - self.started
        left = elapsed / self.done * (self.total - self.done)
        print(
            f"{self.done} of {self.total} commands, {elapsed / 60:.0f} min elapsed, about {left / 60:.0f} min left",
            flush=True,
        )
        return worst


def _halvesBuilt(butler, args, kind: str, label: str, arm: str, spectrograph: int) -> bool:
    from pfs.drp.qa.comparison.butlerQueries import findHalfMaster

    return all(
        findHalfMaster(
            butler, kind, arm, spectrograph, cm.halfCollection(args.prefix, kind, label, half, arm)
        )
        is not None
        for half in cm.HALVES
    )


def readCandidates(butler, args, cands: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the candidates' masters and their input frames, per detector.

    Returns
    -------
    masters : `pandas.DataFrame`
        Per kind and detector: ``id``, ``config`` (``candidate``), ``run``, ``nInputs``,
        ``frameTime`` (the median exposure time of the inputs) and ``variancePlane``.
    inputs : `pandas.DataFrame`
        Per kind, detector and input frame: ``visit``, ``date`` and ``expTime``.
    """
    from pfs.drp.qa.comparison.butlerQueries import findMaster, readMaster

    masters, inputs = [], []
    jobs = [(kind, arm, spectrograph) for kind in cands for arm, spectrograph in detectorsOf(args)]
    print(f"reading {len(jobs)} candidate masters", flush=True)
    for kind, arm, spectrograph in jobs:
        collection = cands[kind]["collection"]
        ref = findMaster(butler, kind, arm, spectrograph, collection)
        if ref is None:
            raise SystemExit(f"{collection} holds no {kind} for {arm}{spectrograph}")
        master = readMaster(butler, ref, image=False)
        frames = cm.masterInputs(master["metadata"])
        masters.append(_masterRow(master, "candidate", kind, arm, spectrograph, frames))
        inputs.append(frames.assign(kind=kind, arm=arm, spectrograph=spectrograph))
    return pd.DataFrame(masters), pd.concat(inputs, ignore_index=True)


def _masterRow(
    master: dict, config: str, kind: str, arm: str, spectrograph: int, frames: pd.DataFrame
) -> dict:
    return {
        "id": master["id"],
        "config": config,
        "kind": kind,
        "arm": arm,
        "spectrograph": int(spectrograph),
        "run": master["run"],
        "nInputs": len(frames),
        "frameTime": float(frames["expTime"].median()) if len(frames) else float("nan"),
        "variancePlane": master["variancePlane"],
    }


def buildHalves(butler, args, cands: dict, inputs: pd.DataFrame) -> int:
    """Build the half-masters that are not under the prefix yet; return the exit status."""
    todo = []
    for kind in cands:
        label = cands[kind]["label"]
        for arm, spectrograph in detectorsOf(args):
            if args.rebuild or not _halvesBuilt(butler, args, kind, label, arm, spectrograph):
                todo.append((kind, arm, spectrograph))
            else:
                print(f"{kind} {arm}{spectrograph}: half-masters found under {args.prefix}, not built again")
    if not todo:
        return 0
    run = _Runner(args, total=7 * len(todo))
    quanta = 0
    for kind, arm, spectrograph in todo:
        mine = inputs[
            (inputs["kind"] == kind) & (inputs["arm"] == arm) & (inputs["spectrograph"] == spectrograph)
        ]
        quanta += len(mine) * (2 if kind == "dark" else 1)
    print(
        f"building half-masters for {len(todo)} detectors: {quanta} frame reductions at -j {args.jobs}, "
        "one detector at a time",
        flush=True,
    )
    for kind, arm, spectrograph in todo:
        label = cands[kind]["label"]
        name = f"{kind} {arm}{spectrograph}"
        mine = inputs[
            (inputs["kind"] == kind) & (inputs["arm"] == arm) & (inputs["spectrograph"] == spectrograph)
        ]
        try:
            halves = cm.splitHalves(mine["visit"])
        except ValueError as error:
            raise SystemExit(f"{name}: {error}") from None
        tmp = cm.tmpCollection(args.prefix, label, arm)
        stamp = f"{datetime.datetime.now(datetime.UTC):%Y%m%dT%H%M%SZ}"
        status = run(
            f"{name}: reduce {len(mine)} frames",
            cm.reduceCommand(
                args.butler,
                kind,
                reduceInputs(args, cands, kind),
                tmp,
                mine["visit"],
                arm,
                [spectrograph],
                args.jobs,
            ),
        )
        combines = []
        for half in cm.HALVES:
            collection = cm.halfCollection(args.prefix, kind, label, half, arm)
            output = cm.halfRun(collection, stamp, arm, spectrograph)
            command = cm.combineCommand(
                args.butler, kind, tmp, output, halves[half], arm, [spectrograph], jobs=1
            )
            combines.append((f"{name}: combine {half}", command))
        # The four halves are combined at once: each is one quantum that reads half of the frames.
        if status:
            run.done += len(combines)
        else:
            status = run.together(combines)
        # The reduced frames go whether or not the build worked: they are 205 MB each.
        removed = 0
        for what, command in zip(REMOVALS, cm.removeCommands(args.butler, tmp), strict=True):
            removed = run(f"{name}: {what}", command) or removed
        if status or removed:
            what = "the build failed" if status else "the reduced frames were not removed"
            print(f"{name}: {what}; stopping before the next detector", file=sys.stderr, flush=True)
            return 1
    return 0


def measureHalves(butler, args, cands: dict, masters: pd.DataFrame, inputs: pd.DataFrame) -> pd.DataFrame:
    """Return the noise of each candidate from its half-masters, per kind and detector."""
    from pfs.drp.qa.comparison.butlerQueries import findHalfMaster, findMaster, readMaster

    rows = []
    jobs = [(kind, arm, spectrograph) for kind in cands for arm, spectrograph in detectorsOf(args)]
    print(f"measuring {len(jobs)} masters from their halves", flush=True)
    started = time.time()
    for number, (kind, arm, spectrograph) in enumerate(jobs, start=1):
        label = cands[kind]["label"]
        refs = {
            half: findHalfMaster(
                butler, kind, arm, spectrograph, cm.halfCollection(args.prefix, kind, label, half, arm)
            )
            for half in cm.HALVES
        }
        missing = [half for half, ref in refs.items() if ref is None]
        if missing:
            print(
                f"  {kind} {arm}{spectrograph}: no half-master {' '.join(missing)}; not measured", flush=True
            )
            continue
        halves = {}
        for half, ref in refs.items():
            master = readMaster(butler, ref)
            halves[half] = (master["image"].astype(np.float64), master["good"])
        candidate = readMaster(butler, findMaster(butler, kind, arm, spectrograph, cands[kind]["collection"]))
        mine = inputs[
            (inputs["kind"] == kind) & (inputs["arm"] == arm) & (inputs["spectrograph"] == spectrograph)
        ]
        counts = {half: len(visits) for half, visits in cm.splitHalves(mine["visit"]).items()}
        row = mn.halfMasterNoise(
            halves, (candidate["image"].astype(np.float64), candidate["good"]), frames=counts
        )
        known = masters[
            (masters["kind"] == kind) & (masters["arm"] == arm) & (masters["spectrograph"] == spectrograph)
        ].iloc[0]
        rows.append(
            {
                "kind": kind,
                "label": label,
                "arm": arm,
                "spectrograph": spectrograph,
                "frameTime": known["frameTime"],
                "nInputs": known["nInputs"],
                "variancePlane": known["variancePlane"],
                **row,
            }
        )
        elapsed = time.time() - started
        print(
            f"  {number} of {len(jobs)}: {kind} {arm}{spectrograph}; {elapsed:.0f} s elapsed, "
            f"about {elapsed / number * (len(jobs) - number):.0f} s left",
            flush=True,
        )
    return pd.DataFrame(rows)


def _start(butlerPath: str, collections, state: dict) -> None:
    """Open a read-only Butler in a worker process."""
    from lsst.daf.butler import Butler

    _state.update(state)
    _state["butler"] = Butler(butlerPath, collections=collections, writeable=False)


def _measureHeldOut(job: tuple[str, int]) -> tuple[list, list, dict, list]:
    """Measure one detector's held-out frames: the frames, their pairs, the maps and the masters in force."""
    from pfs.drp.qa.comparison.butlerQueries import findMaster, readDarkScale, readFrame, readMaster

    arm, spectrograph = job
    butler, detector = _state["butler"], f"{job[0]}{job[1]}"
    frames, pairs, maps, masters = [], [], {}, {}
    differences, keys, builtFrom = {}, {}, {}
    for visit in _state["visits"]:
        inForce = {}
        for kind in cm.KINDS:
            ref = findMaster(butler, kind, arm, spectrograph, _state["inputs"], visit=visit)
            inForce[kind] = "" if ref is None else str(ref.id)
            if ref is not None and str(ref.id) not in masters:
                master = readMaster(butler, ref, image=False)
                inputs = cm.masterInputs(master["metadata"])
                masters[str(ref.id)] = _masterRow(master, "inForce", kind, arm, spectrograph, inputs)
                builtFrom[str(ref.id)] = set(inputs["visit"])
        # A frame the masters in force were built from is not held out of them: with those it
        # would be reduced with itself. It is measured with the candidates only.
        inForceInput = any(visit in builtFrom.get(inForce[kind], ()) for kind in cm.KINDS)
        for config, collection in _state["collections"].items():
            if config == IN_FORCE and inForceInput:
                continue
            try:
                frame = readFrame(butler, "postISRCCD", visit, arm, spectrograph, collection)
            except LookupError:
                continue
            image = frame["image"].astype(np.float64)
            difference, usable = mn.highPass(image, frame["good"])
            flat = mn.residualFlatness(image, frame["good"])
            scale = readDarkScale(butler, visit, arm, spectrograph, collection)
            frames.append(
                {
                    "config": config,
                    "arm": arm,
                    "spectrograph": spectrograph,
                    "visit": int(visit),
                    "darkTime": frame["darkTime"],
                    "scaleTime": frame["darkTime"] if scale is None else scale,
                    "fitted": scale is not None,
                    "level": flat["level"],
                    "blockSigma": flat["blockSigma"],
                    "blockLow": flat["blockLow"],
                    "blockHigh": flat["blockHigh"],
                    "ownVariance": mn.frameVariance(difference, usable),
                    "variancePlane": float(np.median(frame["variance"][frame["good"]])),
                    "inForceBias": inForce["bias"],
                    "inForceDark": inForce["dark"],
                    "inForceInput": inForceInput,
                }
            )
            differences[config, visit] = (difference.astype(np.float32), usable)
            keys[visit] = (round(frame["darkTime"]), inForce["bias"], inForce["dark"])
            maps[f"residual:{config}:{detector}:{visit}"] = flat["map"].astype(np.float32)

    def together(first, second):
        return keys.get(first) is not None and keys.get(first) == keys.get(second)

    todo = [
        (config, first, second, config, config)
        for config in _state["collections"]
        for first, second in itertools.combinations(_state["visits"], 2)
    ]
    todo += [
        ("control", first, second, "candidate", IN_FORCE)
        for first, second in itertools.permutations(_state["visits"], 2)
    ]
    for config, first, second, one, other in todo:
        if (
            not together(first, second)
            or (one, first) not in differences
            or (other, second) not in differences
        ):
            continue
        result = mn.pairCovariance(*differences[one, first], *differences[other, second])
        maps[f"regions:{config}:{detector}:{first}:{second}"] = result.pop("regions").astype(np.float32)
        pairs.append(
            {
                "config": config,
                "arm": arm,
                "spectrograph": spectrograph,
                "visit1": first,
                "visit2": second,
                **result,
            }
        )
    return frames, pairs, maps, list(masters.values())


def _measureReference(job: tuple[int, str, int]) -> dict | None:
    """Measure one reduced science detector image: the variance on its sky-fiber traces."""
    from pfs.drp.qa.comparison.butlerQueries import (
        mastersUsed,
        readDarkScale,
        readFrame,
        readMaster,
        readSkyTraces,
    )

    visit, arm, spectrograph = job
    butler, collections = _state["butler"], _state["reference"]
    try:
        frame = readFrame(butler, "calexp", visit, arm, spectrograph, collections)
        centers = readSkyTraces(butler, visit, arm, spectrograph, collections)
    except LookupError:
        return None
    row = {"visit": int(visit), "arm": arm, "spectrograph": int(spectrograph), "nSky": len(centers)}
    row.update(mn.traceVariance(frame["variance"], frame["good"], centers))
    scale = readDarkScale(butler, visit, arm, spectrograph, collections)
    row.update(
        exposureTime=frame["exposureTime"],
        darkTime=frame["darkTime"],
        scaleTime=frame["darkTime"] if scale is None else scale,
        biasPlane=float("nan"),
        darkPlane=float("nan"),
        source="",
    )
    planes = _state.setdefault("planes", {})
    for kind, (identifier, source) in mastersUsed(butler, visit, arm, spectrograph, collections).items():
        if identifier not in planes:
            planes[identifier] = readMaster(butler, identifier, image=False)["variancePlane"]
        row[f"{kind}Plane"] = planes[identifier]
        row["source"] = source
    return row


def _pooled(function, jobs: list, processes: int, initargs: tuple, what: str) -> list:
    """Run ``function`` over ``jobs`` in worker processes, printing progress."""
    print(f"{what}: {len(jobs)} to do, {processes} processes", flush=True)
    started, results = time.time(), []
    with Pool(processes, initializer=_start, initargs=initargs) as pool:
        for number, result in enumerate(pool.imap_unordered(function, jobs), start=1):
            results.append(result)
            elapsed = time.time() - started
            print(
                f"  {number} of {len(jobs)}; {elapsed:.0f} s elapsed, "
                f"about {elapsed / number * (len(jobs) - number):.0f} s left",
                flush=True,
            )
    return results


def inputsInForce(butler, args, visits: list[int]) -> list[int]:
    """Return the visits that went into the bias or dark in force for them, on the first detector."""
    from pfs.drp.qa.comparison.butlerQueries import findMaster, readMaster

    arm, spectrograph = detectorsOf(args)[0]
    builtFrom, found = {}, []
    for visit in visits:
        for kind in cm.KINDS:
            ref = findMaster(butler, kind, arm, spectrograph, args.inputs, visit=visit)
            if ref is None:
                continue
            if ref.id not in builtFrom:
                metadata = readMaster(butler, ref, image=False)["metadata"]
                builtFrom[ref.id] = set(cm.masterInputs(metadata)["visit"])
            if visit in builtFrom[ref.id] and visit not in found:
                found.append(visit)
    return found


def heldOut(butler, args, cands: dict, out: Path) -> int:
    """Reduce the held-out frames both ways, measure them, and remove them; return the exit status."""
    visits = sorted({int(visit) for visit in args.heldout})
    collections = {
        "candidate": cm.isrCollection(args.prefix, heldOutLabel(cands)),
        IN_FORCE: cm.isrCollection(args.prefix, IN_FORCE),
    }
    reduceWith = {"candidate": heldOutInputs(args, cands), IN_FORCE: list(args.inputs)}
    used = inputsInForce(butler, args, visits)
    toReduce = {"candidate": visits, IN_FORCE: [visit for visit in visits if visit not in used]}
    if used:
        print(
            f"{len(used)} of the {len(visits)} held-out frames went into the masters in force for them "
            f"({' '.join(map(str, used))}): reduced with the candidates only",
            flush=True,
        )
    collections = {config: collection for config, collection in collections.items() if toReduce[config]}
    run = _Runner(args, total=3 * len(collections))
    detectors = args.detectors or None
    status = 0
    for config, collection in collections.items():
        command = cm.isrCommand(
            args.butler, reduceWith[config], collection, toReduce[config], detectors, args.jobs
        )
        if status:
            run.done += 1  # not run: the first reduction failed
            continue
        status = run(f"held-out frames, {config}: reduce {len(toReduce[config])}", command)
    try:
        if not status and not args.dry_run:
            state = {"visits": visits, "inputs": list(args.inputs), "collections": collections}
            jobs = detectorsOf(args)
            results = _pooled(
                _measureHeldOut,
                jobs,
                min(args.jobs, len(jobs)),
                (args.butler, None, state),
                "measuring held-out frames, by detector",
            )
            frames = pd.DataFrame([row for result in results for row in result[0]])
            pairs = pd.DataFrame([row for result in results for row in result[1]])
            maps = {key: value for result in results for key, value in result[2].items()}
            _store(out, "frames", frames, jobs)
            _store(out, "pairs", pairs, jobs)
            _store(out, "inForce", pd.DataFrame([row for result in results for row in result[3]]), jobs)
            _storeMaps(out, maps, jobs)
            print(f"{len(frames)} reduced frames and {len(pairs)} pairs measured", flush=True)
            if frames.empty:
                status = 1
    finally:
        # The reduced frames go whether or not they could be measured: they are 205 MB each.
        for config, collection in collections.items():
            for what, command in zip(REMOVALS, cm.removeCommands(args.butler, collection), strict=True):
                status = run(f"held-out frames, {config}: {what}", command) or status
    return status


def reference(args, out: Path) -> int:
    """Measure the variance on the sky-fiber traces of the reference exposures; return the exit status."""
    visits = sorted({int(visit) for visit in args.reference})
    jobs = [(visit, arm, spectrograph) for visit in visits for arm in "brm" for spectrograph in (1, 2, 3, 4)]
    if args.detectors:
        ccds = {(arm, spectrograph) for arm, spectrograph in detectorsOf(args)}
        jobs = [job for job in jobs if ("r" if job[1] == "m" else job[1], job[2]) in ccds]
    if args.dry_run:
        print(f"reference: would read up to {len(jobs)} calexps from {', '.join(args.reference_collection)}")
        return 0
    collections = list(args.reference_collection)
    results = _pooled(
        _measureReference,
        jobs,
        min(args.jobs, len(jobs)),
        (args.butler, collections, {"reference": collections}),
        "measuring reference exposures, by detector image",
    )
    table = pd.DataFrame([row for row in results if row is not None])
    if table.empty:
        print(
            f"no calexp of visits {' '.join(map(str, visits))} in {', '.join(collections)}", file=sys.stderr
        )
        return 1
    _store(out, "reference", table, detectorsOf(args))
    unknown = table[table["biasPlane"].isna() | table["darkPlane"].isna()]
    print(f"{len(table)} detector images of {table['visit'].nunique()} exposures measured", flush=True)
    if len(unknown):
        print(
            f"WARNING: the masters of {len(unknown)} of them were not found; they give no reference",
            flush=True,
        )
    return 0


def _ccd(arm: str, spectrograph: int) -> tuple[str, int]:
    """Return the detector an arm is read with: the m arm is the r detector."""
    return ("r" if arm == "m" else arm, int(spectrograph))


def _store(out: Path, name: str, table: pd.DataFrame, detectors: list[tuple[str, int]]) -> None:
    """Write a table, keeping what an earlier run stored for the detectors this one did not do.

    A run narrowed with ``--detectors`` replaces those detectors' rows and leaves the others'.
    """
    path = out / f"{name}.parquet"
    if path.exists():
        earlier = pd.read_parquet(path)
        if len(earlier):
            done = set(detectors)
            others = [
                _ccd(arm, spec) not in done
                for arm, spec in zip(earlier["arm"], earlier["spectrograph"], strict=True)
            ]
            table = pd.concat([earlier[others], table], ignore_index=True)
    table.to_parquet(path)


def _storeMaps(out: Path, maps: dict, detectors: list[tuple[str, int]]) -> None:
    """Write the maps, keeping an earlier run's for the detectors this one did not do."""
    path = out / "maps.npz"
    done = {f"{arm}{spectrograph}" for arm, spectrograph in detectors}
    if path.exists():
        with np.load(path) as earlier:
            # A key is ``<what>:<config>:<detector>:...``.
            maps = {**{key: earlier[key] for key in earlier.files if key.split(":")[2] not in done}, **maps}
    np.savez_compressed(path, **maps)


def _read(out: Path, name: str) -> pd.DataFrame:
    path = out / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def report(args, out: Path) -> int:
    """Write the report and its figures from the tables ``measure`` stored."""
    settings = out / "run.json"
    if not settings.exists():
        raise SystemExit(f"{settings} does not exist: measure first")
    stored = json.loads(settings.read_text())
    exposureTime = float(stored["exposureTime"] if args.exposure_time is None else args.exposure_time)
    halves, frames, pairs = _read(out, "halves"), _read(out, "frames"), _read(out, "pairs")
    masters = pd.concat([_read(out, "candidates"), _read(out, "inForce")], ignore_index=True)
    measured, inputs = _read(out, "reference"), _read(out, "inputs")

    import matplotlib

    matplotlib.use("Agg")
    from pfs.drp.qa.plotting import masterNoise as plots

    figures = {}

    def save(name: str, figure) -> None:
        path = out / f"{name}.png"
        figure.savefig(path, dpi=130, bbox_inches="tight")
        figures[name] = path.name

    grouped = cm.groupFrames(frames) if len(frames) else frames
    predicted = cm.predictPairs(pairs, frames, halves, masters)
    added = cm.addedTable(halves, masters, grouped, predicted, cm.referenceVariance(measured), exposureTime)
    if len(added):
        save("added", plots.plotAdded(added, exposureTime))
    if len(predicted):
        save("shared", plots.plotShared(predicted))
    path = out / "maps.npz"
    if len(grouped) and path.exists():
        storedMaps = np.load(path)
        residuals = {}
        for (config, group, detector), members in grouped.groupby(
            ["config", "group", "detector"], sort=False
        ):
            each = [storedMaps[f"residual:{config}:{detector}:{visit}"] for visit in members["visit"]]
            residuals.setdefault(config, {})[group, detector] = np.nanmean(each, axis=0)
        # One color scale for both ways of reducing the frames, so that the two figures compare.
        values = np.concatenate(
            [np.abs(each[np.isfinite(each)]) for maps in residuals.values() for each in maps.values()]
        )
        limit = float(np.percentile(values, 99))
        for config, name in (("candidate", "candidates"), ("inForce", "masters in force")):
            if config in residuals:
                save(f"residual-{config}", plots.plotResiduals(residuals[config], name, limit))
        fitted = sorted(set(grouped.loc[grouped["fitted"], "detector"]))
        regions = {}
        chosen = predicted.iloc[:0]
        if len(predicted):
            chosen = predicted[predicted["detector"].isin(fitted) & (predicted["config"] != "control")]
        for (detector, group, config), members in chosen.groupby(["detector", "group", "config"], sort=False):
            each = [
                storedMaps[f"regions:{config}:{detector}:{pair.visit1}:{pair.visit2}"]
                for pair in members.itertuples()
            ]
            regions[detector, group, config] = np.nanmean(each, axis=0)
        if regions:
            save("regions", plots.plotRegions(regions))
    text = cm.buildMasterReport(
        stored["candidates"], exposureTime, halves, masters, frames, pairs, measured, inputs, figures
    )
    target = out / "report.md"
    target.write_text(text)
    print(f"wrote {target}", flush=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["measure", "report"], help="the step to run")
    parser.add_argument("-o", "--output", required=True, help="the directory of the tables, logs and report")
    parser.add_argument(
        "--bias", metavar="LABEL=COLLECTION", help="the candidate bias, or the bias --dark was built with"
    )
    parser.add_argument("--dark", metavar="LABEL=COLLECTION", help="the candidate dark")
    parser.add_argument("--prefix", help="measure: half-masters and reduced frames go under this collection")
    parser.add_argument(
        "--heldout",
        type=int,
        nargs="+",
        default=[],
        metavar="VISIT",
        help="dark frames that are in no master",
    )
    parser.add_argument(
        "--reference", type=int, nargs="+", default=[], metavar="VISIT", help="reduced science exposures"
    )
    parser.add_argument(
        "--reference-collection",
        nargs="+",
        default=["drpActor/reductions", "PFS/raw/pfsConfig"],
        help="where the reference exposures' calexp, detectorMap and pfsConfig are",
    )
    parser.add_argument(
        "--exposure-time",
        type=float,
        default=None,
        help="the exposure time darks are quoted for (s); 900 by default, and report keeps what measure was given",
    )
    parser.add_argument(
        "--stages",
        action=Words,
        allowed=STAGES,
        extend=True,
        default=[],
        metavar="STAGE",
        help=f"measure: only these stages ({', '.join(STAGES)}; default: all)",
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="measure: build the half-masters again where they exist"
    )
    parser.add_argument("--detectors", nargs="+", default=None, help="e.g. b1 r3; default every CCD")
    addButler(parser)
    addInput(parser, "the inputs after the candidates")
    parser.add_argument("-j", "--jobs", type=int, default=12, help="processes (default 12)")
    parser.add_argument("--dry-run", action="store_true", help="measure: print the commands and run none")
    args = parser.parse_args(argv)

    out = Path(args.output).expanduser()
    if args.command == "report":
        return report(args, out)

    cands = candidates(args)
    if not args.prefix:
        raise SystemExit("measure needs --prefix")
    detectorsOf(args)
    stages = [stage for stage in STAGES if stage in (args.stages or STAGES)]
    for stage, given in (("heldout", args.heldout), ("reference", args.reference)):
        if stage in stages and not given:
            print(f"{stage}: no --{stage} visits, skipped", flush=True)
            stages.remove(stage)
    if "heldout" in stages and len(args.heldout) < 2:
        raise SystemExit("--heldout: name at least two frames; a pair is what is measured")

    from lsst.daf.butler import Butler

    butler = Butler(args.butler, writeable=False)
    masters, inputs = readCandidates(butler, args, cands)
    inMaster = (
        sorted({int(visit) for visit in args.heldout} & set(inputs["visit"])) if "heldout" in stages else []
    )
    if inMaster:
        raise SystemExit(
            f"--heldout: {' '.join(map(str, inMaster))} went into a candidate; a held-out frame is in no master"
        )
    if (out / "run.json").exists() and json.loads((out / "run.json").read_text())["candidates"] != cands:
        raise SystemExit(f"{out} holds the tables of other candidates: give this run its own -o")
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        _store(out, "candidates", masters, detectorsOf(args))
        _store(out, "inputs", inputs, detectorsOf(args))
        settings = {
            "candidates": cands,
            "prefix": args.prefix,
            "inputs": list(args.inputs),
            "exposureTime": 900.0 if args.exposure_time is None else args.exposure_time,
        }
        (out / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
    status = 0
    if "halves" in stages:
        status = buildHalves(butler, args, cands, inputs)
        if not args.dry_run:
            _store(out, "halves", measureHalves(butler, args, cands, masters, inputs), detectorsOf(args))
    if "heldout" in stages and not status:
        status = heldOut(butler, args, cands, out)
    if "reference" in stages and not status:
        status = reference(args, out)
    return status
