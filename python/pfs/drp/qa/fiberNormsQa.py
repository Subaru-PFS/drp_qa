import argparse
import contextlib
import dataclasses
import datetime
import enum
import functools
import json
import logging
import logging.handlers
import multiprocessing
import os
import random
import re
import shutil
import signal
import sys
import textwrap
import traceback
import typing
import warnings
from collections.abc import Callable, Generator, Iterable, Sequence
from typing import (  # These won't be necessary in future pythons.
    Any,
    Literal,
    NotRequired,
    ParamSpec,
    TypeVar,
)

import eups
import matplotlib
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytz
from lsst.daf.butler import Butler, DatasetRef
from matplotlib.font_manager import FontProperties
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.signal import medfilt

from pfs.datamodel import FiberStatus, TargetType
from pfs.drp.stella.datamodel import PfsArm, PfsConfig
from pfs.drp.stella.utils.math import robustRms
from pfs.utils.fiberids import FiberIds

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")
U = TypeVar("U")


SpectrographId = Literal[1, 2, 3, 4]
"""Spectrograph ID in PFS.
"""

ArmId = Literal["b", "r", "m", "n"]
"""Arm ID in PFS
"""

SM_COLORS: dict[int, str] = {
    1: "#2a78d6",
    2: "#008300",
    3: "#e87ba4",
    4: "#eda100",
}
"""Colour of each spectrograph in the plots.

These four hues stay apart from one another under protanopia and deuteranopia,
as well as under normal vision. ``SM_COLOR_NAMES`` names them for the caption.
"""

SM_COLOR_NAMES: dict[int, str] = {
    1: "blue",
    2: "green",
    3: "pink",
    4: "orange",
}
"""Name of the colour of each spectrograph, as written in the caption."""


def percentile_column(q: float) -> str:
    """Get the name of the column that holds the ``q``-th percentile.

    Parameters
    ----------
    q : `float`
        Percentile, in [0, 100].

    Returns
    -------
    name : `str`
        Column name, like "p25" or "p99.5".
    """
    return f"p{q:g}"


def over_suffix(ref_visit: int | None) -> str:
    """Get the part of output file names that names the reference visit.

    Parameters
    ----------
    ref_visit : `int` | `None`
        Reference visit, or `None` if there is none.

    Returns
    -------
    suffix : `str`
        ``"_over_{ref_visit}"``, or ``""`` if there is no reference.
    """
    return "" if ref_visit is None else f"_over_{ref_visit}"


QUARTZ_RATIO_KINDS: dict[str, str] = {
    "flux": "ratio",
    "fluxOverNorm": "flux_over_norm_ratio",
}
"""The quartz ratios whose trend across visits is tracked.

Maps the name used in the output file names to the `PfsArmRatio` property.
"flux" is the ratio of the fluxes alone, which still carries the
fiber-to-fiber throughput; "fluxOverNorm" divides each flux by its norm first,
taking that throughput out. Each gets its own figure and CSV.
Without a reference visit, there is no denominator: "flux" is pfsArm.flux and
"fluxOverNorm" pfsArm.flux/pfsArm.norm, each normalized as configured.
"""

QUARTZ_RATIO_TITLES: dict[str, str] = {
    "flux": "pfsArm.flux",
    "fluxOverNorm": "pfsArm.flux/pfsArm.norm",
}
"""What each of ``QUARTZ_RATIO_KINDS`` is a ratio of, for the plot titles."""


def main(argv: Sequence[str] | None = None) -> int:
    """FiberNorms QA.

    This QA monitors fiber-to-fiber and visit-to-visit throughput variation.
    Though index-matching gel has been applied to all fibers by run20,
    it is still crucial to monitor such variation in MTP/fiber units.

    Without a reference visit (the default), each quartz is looked at by
    itself, as pfsArm.flux/pfsArm.norm: how flat it is once the
    calibrations folded into pfsArm.norm (fiberNorms_calib among them) are
    taken out. With a reference visit (-r), each quartz is divided by the
    reference quartz, to show how the spectra change relative to it.
    """
    parser = argparse.ArgumentParser(
        description=layout_paragraphs(typing.cast(str, main.__doc__)),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparser = parser.add_argument_group("Input/output options")
    subparser.add_argument(
        "-b",
        "--butler-config",
        metavar="PATH",
        required=True,
        help="""
        Path to a butler config file or its parent directory.
        """,
    )
    subparser.add_argument(
        "-i",
        "--input",
        metavar="COLLECTION[,...]",
        required=True,
        type=argtype_comma_separated(str, nargs="+"),
        help="""
        Input collections.
        """,
    )
    subparser.add_argument(
        "-o",
        "--output",
        metavar="DIR",
        required=True,
        help="""
        Output directory.
        """,
    )
    subparser.add_argument(
        "-d",
        "--data-query",
        metavar="QUERY",
        default="",
        help="""
        Data selection expression.
        """,
    )
    subparser.add_argument(
        "-r",
        "--reference",
        metavar="VISIT",
        type=int,
        help="""
        Reference visit. Each quartz is divided by this visit's quartz.
        (default: no reference; each quartz is looked at by itself, as
        pfsArm.flux/pfsArm.norm)
        """,
    )

    subparser = parser.add_argument_group("Execution options")
    subparser.add_argument(
        "--fail-fast",
        action="store_true",
        help="""
        Stop processing at first error.
        """,
    )
    subparser.add_argument(
        "-j",
        "--jobs",
        metavar="NUM",
        type=int,
        help="""
        Number of parallel jobs. (default: use all cores)
        """,
    )
    subparser.add_argument(
        "--log-level",
        metavar="LEVEL",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
        help="""
        Logging level.
        Messages are shown if their importance is higher than or equal to this level.
        """,
    )

    subparser = parser.add_argument_group("Config options")
    config = FiberNormsQaConfig()
    add_dataclass_to_argparser(config, subparser, prefix="config")

    args = parser.parse_args(argv)
    try:
        _ = config.trend_band_pairs  # Only to validate --config-trend-bands.
    except ValueError as e:
        parser.error(f"--config-trend-bands: {e}")

    logging.basicConfig(
        level=getattr(logging, args.log_level), format="%(levelname)s:%(process)d:%(name)s:%(message)s"
    )
    logging.captureWarnings(True)
    log = logging.getLogger("main")

    log.info("Querying datasets...")

    butler = Butler.from_config(args.butler_config, collections=args.input)
    dataset_groups = typing.cast(
        list[FiberNormsQaInput],
        get_datasets(
            butler,
            args.data_query,
            ["instrument", "visit", "arm"],
            [
                ("pfsConfig", Multiplicity.SIMPLE),
                ("pfsArm", Multiplicity.MULTIPLE),
            ],
        ),
    )

    ref_visit: int | None = args.reference
    if ref_visit is None:
        log.info("No reference visit: each quartz is looked at by itself, as pfsArm.flux/pfsArm.norm.")
    else:
        log.info("Use visit=%d as the reference.", ref_visit)
        dataset_groups = attach_reference(butler, dataset_groups, ref_visit)

    if not dataset_groups:
        raise RuntimeError(
            'No matching pairs of "pfsConfig" and "pfsArm"'
            + (" have reference pfsArm." if ref_visit is not None else " are found.")
        )

    num_groups = len(dataset_groups)
    log.info("%d dataset group(s) found.", num_groups)

    arglist: list[_ThreadProcArgs] = [
        {
            "job_id": i,
            "num_jobs": num_groups,
            "butler": butler,
            "output": args.output,
            "input": group,
            "config": config,
            "log": log,
        }
        for i, group in enumerate(dataset_groups, start=1)
    ]

    success_count = 0
    error_count = 0
    percentiles: list[QuartzPercentiles] = []

    with unordered_parallel_map(args.jobs, _main_threadproc, arglist) as results:
        for result in results:
            if result.status == _ThreadProcStatus.SUCCESS:
                success_count += 1
                percentiles.extend(result.percentiles)
            else:
                error_count += 1
            if result.status == _ThreadProcStatus.FATAL:
                break
            if args.fail_fast and result.status == _ThreadProcStatus.ERROR:
                break

    if percentiles:
        log.info("Writing trend plots...")
        write_percentile_trend(percentiles, args.output, config, log)

    num_remainders = num_groups - success_count - error_count

    if error_count == 0 and num_remainders == 0:
        log.info("%d jobs all succeeded.", success_count)
        return 0
    else:
        log.warning(
            "%d jobs succeeded, %d jobs failed, %d jobs were interrupted or not executed.",
            success_count,
            error_count,
            num_remainders,
        )
        return 1


def attach_reference(
    butler: Butler, dataset_groups: list["FiberNormsQaInput"], ref_visit: int
) -> list["FiberNormsQaInput"]:
    """Equip each dataset group with the pfsArms of the reference visit.

    Parameters
    ----------
    butler : `Butler`
        Butler.
    dataset_groups : `list` [`FiberNormsQaInput`]
        Dataset groups, without ``refArm``. Modified in place.
    ref_visit : `int`
        Reference visit.

    Returns
    -------
    dataset_groups : `list` [`FiberNormsQaInput`]
        Those groups that have got ``refArm``. The group of ``ref_visit``
        itself is left out, as are spectrographs that the reference lacks.
    """
    for group in dataset_groups:
        if ref_visit == group["pfsArm"][0].dataId["visit"]:
            continue

        refArmRefs: list[list[DatasetRef]] = [
            butler.query_datasets(
                "pfsArm",
                data_id={
                    "instrument": ref.dataId["instrument"],
                    "visit": ref_visit,
                    "arm": ref.dataId["arm"],
                    "spectrograph": ref.dataId["spectrograph"],
                },
                find_first=True,
                limit=None,
                explain=False,
            )
            for ref in group["pfsArm"]
        ]
        if any(len(refs) > 1 for refs in refArmRefs):
            raise RuntimeError(
                "multiple pfsArms (for reference) are found for a group"
                " (maybe database is broken hopelessly)."
            )

        # Redefine `group["pfsArm"]` so that it will contain
        # only those spectrographs for which references exist.
        pfsArmRefs = [arm for arm, refs in zip(group["pfsArm"], refArmRefs, strict=False) if refs]
        if not pfsArmRefs:
            continue

        group["pfsArm"] = pfsArmRefs
        group["refArm"] = [refs[0] for refs in refArmRefs if refs]

    return [group for group in dataset_groups if "refArm" in group]


def write_percentile_trend(
    percentiles: list["QuartzPercentiles"],
    output: str,
    config: "FiberNormsQaConfig",
    log: logging.Logger,
) -> None:
    """Plot how the spread of the quartz ratio moves from visit to visit.

    Two figures per kind of ratio per arm, with one panel per spectrograph:
    one against the visit number, and one against the observation date. A
    CSV of the plotted numbers is written next to them.

    Parameters
    ----------
    percentiles : `list` [`QuartzPercentiles`]
        Percentiles of every (visit, arm, spectrograph) to plot.
    output : `str`
        Output directory.
    config : `FiberNormsQaConfig`
        Configuration.
    log : `logging.Logger`
        Logger.
    """
    matplotlib.use("agg")

    df = pd.DataFrame([p.to_row() for p in percentiles])
    df["obstime"] = pd.to_datetime(df["obstime"], errors="coerce")
    os.makedirs(output, exist_ok=True)

    for (kind, arm), arm_df in df.groupby(["kind", "arm"]):
        spectrographs = sorted(arm_df["spectrograph"].unique())
        ref_visit = arm_df["ref_visit"].iloc[0]
        ref_visit = None if pd.isna(ref_visit) else int(ref_visit)
        stem = f"quartzPercentiles_{kind}_{arm}{over_suffix(ref_visit)}"

        csv_path = os.path.join(output, f"{stem}.csv")
        log.info("Writing %s...", csv_path)
        arm_df.sort_values(["spectrograph", "visit"]).to_csv(csv_path, index=False)

        for x_column, x_label, suffix in [
            ("visit", "visit", ""),
            ("obstime", "Observation date (HST)", "_datetime"),
        ]:
            if arm_df[x_column].isna().all():
                log.warning("No %s available: skipping %s%s.png", x_column, stem, suffix)
                continue

            figure_path = os.path.join(output, f"{stem}{suffix}.png")
            log.info("Writing %s...", figure_path)
            fig = make_percentile_trend_figure(
                arm_df, spectrographs, kind, arm, ref_visit, x_column, x_label, config
            )
            try:
                fig.savefig(figure_path, bbox_inches="tight", dpi=150)
            finally:
                plt.close(fig)


def make_percentile_trend_figure(
    arm_df: pd.DataFrame,
    spectrographs: list[int],
    kind: str,
    arm: str,
    ref_visit: int | None,
    x_column: str,
    x_label: str,
    config: "FiberNormsQaConfig",
) -> plt.Figure:
    """Make one trend figure, with one panel per spectrograph.

    Parameters
    ----------
    arm_df : `pd.DataFrame`
        Percentiles of a single (kind, arm), as made by
        ``write_percentile_trend()``.
    spectrographs : `list` [`int`]
        Spectrographs to plot, one panel each.
    kind : `str`
        Which ratio is plotted. A key of ``QUARTZ_RATIO_KINDS``.
    arm : `ArmId`
        Arm name.
    ref_visit : `int` | `None`
        Visit of the reference quartz, or `None` if there is none.
    x_column : `str`
        Column of ``arm_df`` to put on the abscissa. "visit" or "obstime".
    x_label : `str`
        Label of the abscissa.
    config : `FiberNormsQaConfig`
        Configuration.

    Returns
    -------
    fig : `plt.Figure`
        The figure. The caller is responsible for closing it.
    """
    is_date_axis = x_column == "obstime"

    bands = sorted(config.trend_band_pairs, key=lambda b: b[1] - b[0], reverse=True)
    # Opacity steps evenly from 0.2 (widest) to 0.8 (narrowest).
    # The default three bands thus get 0.2, 0.5, 0.8.
    alphas = np.linspace(0.2, 0.8, len(bands)) if len(bands) > 1 else np.array([0.5])

    fig, axes = plt.subplots(
        len(spectrographs),
        1,
        figsize=(10, 2.5 * len(spectrographs)),
        sharex=True,
        layout="constrained",
        squeeze=False,
        facecolor="white",
    )
    for i, spectrograph in enumerate(spectrographs):
        ax = axes[i][0]
        spec_df = arm_df[arm_df["spectrograph"] == spectrograph].sort_values(x_column)
        x = spec_df[x_column]

        # Widest band first, so the narrower (darker) ones sit on top of it.
        for (lo, hi), alpha in zip(bands, alphas, strict=True):
            ax.fill_between(
                x,
                spec_df[percentile_column(lo)],
                spec_df[percentile_column(hi)],
                color="C0",
                alpha=alpha,
                lw=0,
                label=f"{lo:g}-{hi:g}%",
            )
        ax.plot(x, spec_df[percentile_column(50)], ls="dashed", lw=1, color="k", alpha=1.0, label="50%")
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel("Normalized ratio", fontsize=12)
        title = f"Quartz {QUARTZ_RATIO_TITLES[kind]}"
        if ref_visit is not None:
            title += f" normalized to visit={ref_visit}"
        ax.set_title(f"{title} ({arm}{spectrograph})", fontsize=12)
        ax.set_ylim(config.trend_vmin, config.trend_vmax)

        ax.minorticks_on()
        if is_date_axis:
            # minorticks_on() puts an AutoMinorLocator on the abscissa, which
            # knows nothing of dates. Replace both locators with date ones.
            major_locator = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(major_locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(major_locator))
            ax.xaxis.set_minor_locator(mdates.AutoDateLocator(minticks=10, maxticks=40))
        ax.tick_params(
            axis="both",
            which="major",
            direction="in",
            top=True,
            bottom=True,
            left=True,
            right=True,
            length=8.0,
            width=1.0,
            labelsize=12,
        )
        ax.tick_params(
            axis="both",
            which="minor",
            direction="in",
            top=True,
            bottom=True,
            left=True,
            right=True,
            length=4.0,
            width=0.7,
        )
        if i == 0:
            ax.legend(loc="upper left", fontsize=10)

    return fig


class _ThreadProcArgs(typing.TypedDict):
    """Argument of ``_main_threadproc()``.

    Keys
    ----
    job_id :  `int`
        Job ID. 1 <= job_id <= num_jobs.
    num_jobs : `int`
        Total number of jobs.
    butler : `Butler`
        Read-only butler.
    output : `str`
        Output directory.
    input : `FiberNormsQaInput`
        Input to ``FiberNormsQa``.
    config : `FiberNormsQaConfig`
        Config of ``FiberNormsQa``.
    log : `logging.Logger`
        Parent logger.
    """

    job_id: int
    num_jobs: int
    butler: Butler
    output: str
    input: "FiberNormsQaInput"
    config: "FiberNormsQaConfig"
    log: logging.Logger


class _ThreadProcStatus(enum.Enum):
    """Status of ``_main_threadproc()``."""

    SUCCESS = 0
    ERROR = 1
    FATAL = 2


class _ThreadProcResult(typing.NamedTuple):
    """Return value of ``_main_threadproc()``.

    Attributes
    ----------
    status : `_ThreadProcStatus`
        ``SUCCESS`` on success, and ``ERROR`` on error.
        ``FATAL`` if the main function should exit immediately.
    percentiles : `list` [`QuartzPercentiles`]
        Percentiles of this job, to be collected by ``main()`` into the trend
        plot. Empty unless ``status`` is ``SUCCESS``.
    """

    status: _ThreadProcStatus
    percentiles: list["QuartzPercentiles"]


def _main_threadproc(args: _ThreadProcArgs) -> _ThreadProcResult:
    """Threading part of ``main()`` function.

    This function runs a single ``FiberNormsQa``.
    with the given arguments.

    Parameters
    ----------
    args : `_ThreadProcArgs`
        Arguments.

    Returns
    -------
    result : `_ThreadProcResult`
        Status of the job, and the percentiles it measured.
    """
    log = args.get("log") or logging.getLogger()
    job_id = args.get("job_id", 0)
    num_jobs = args.get("num_jobs", 0)

    status = _ThreadProcStatus.SUCCESS
    percentiles: list[QuartzPercentiles] = []

    try:
        butler = args["butler"]
        output = args["output"]
        input = args["input"]
        config = args["config"]

        log.info("[%d/%d] Starting a new job...", job_id, num_jobs)
        task = FiberNormsQa(butler, output, input, config=config, log=log)
        task.run()
        percentiles = task.get_percentiles()
        log.info("[%d/%d] Job done", job_id, num_jobs)
    except Exception:
        log.error("[%d/%d] %s", job_id, num_jobs, traceback.format_exc())
        status = _ThreadProcStatus.ERROR
    except BaseException:
        log.error("[%d/%d] %s", job_id, num_jobs, traceback.format_exc())
        status = _ThreadProcStatus.FATAL

    return _ThreadProcResult(status, percentiles)


def argtype_comma_separated[T](
    type: Callable[[str], T], *, nargs: int | Literal["*", "+"], restype: type = list
) -> Callable[[str], Iterable[T]]:
    """Comma-separated list.

    The return value of this function is intended to be used as the ``type``
    argument of `argtype.ArgumentParser.add_argument`

    Parameters
    ----------
    type : `Callable` [[`str`], `T`]
        Type of elements, or converter to the type.
    nargs : `int` | `Literal` ["*", "+"]
        Number of elements.
        Special values are accepted: "*" (zero or more), "+" (one or more).
    restype : `type`
        Result type (default: `list`)

    Returns
    -------
    func : `Callable`
        This function takes a string and returns a list of elements of type
        ``typ``.
    """

    def _argtype_comma_separated(s: str) -> Iterable[T]:
        """Comma-separated list.

        This function is intended to be used as the ``type`` argument of
        `argtype.ArgumentParser.add_argument`

        Parameters
        ----------
        s : `str`
            Comma-separated list.

        Returns
        -------
        elements : `restype`
            List of elements.
        """
        elements: list[T] = []
        for elem in s.split(","):
            elem = elem.strip()
            if not elem:
                continue
            try:
                t = type(elem)
            except Exception:
                typename = getattr(type, "__name__", "")
                if typename:
                    typename += " "
                raise argparse.ArgumentTypeError(f"invalid {typename}value: '{elem}'.") from None

            elements.append(t)

        if isinstance(nargs, str) and nargs == "*":
            pass
        if isinstance(nargs, str) and nargs == "+" and not elements:
            raise argparse.ArgumentTypeError("one or more values required.")
        if isinstance(nargs, int) and nargs != len(elements):
            raise argparse.ArgumentTypeError(f"number of values must be {nargs}")

        return restype(elements)

    return _argtype_comma_separated


class DataclassStoreAction(argparse.Action):
    """A variant of "store" action for `argparse.ArgumentParser`.

    This action stores values not in a given `argparse.Namespace`
    but in another object (dataclass).

    Though all subclasses of `argparse.Action` must have the same constructor
    signature, this class has a signature different from that of
    `argparse.Action.` Users must use lambda like:

        parser.add_argument(
            ...,
            action=(
                lambda *args, **kwargs:
                    DataclassStoreAction(dataclass, "", *args, **kwargs)
            )
        )

    Parameters
    ----------
    dataclass : `Any`
        Dataclass instance in which to store an argument.
    prefix : `str`
        Prefix of destination to be removed. For example, if prefix == "config"
        and dest == "config_x", then an argument is stored in `dataclass.x`.
    *args
        Positional arguments passed to `argparse.Action`
    **kwargs
        Keyword arguments passed to `argparse.Action`
    """

    def __init__(self, dataclass: Any, prefix: str, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.__dataclass = dataclass
        self.__prefix = prefix

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        dest = self.dest[len(self.__prefix) + 1 :] if self.__prefix else self.dest
        if not hasattr(self.__dataclass, dest):
            raise RuntimeError(f"dataclass does not have a member named '{dest}'")
        setattr(self.__dataclass, dest, values)


def add_dataclass_to_argparser(
    dataclass: Any, parser: argparse._ActionsContainer, *, prefix: str = ""
) -> None:
    """Add members of a dataclass to argparser.

    The types of the members of ``dataclass`` must be `str`, `int`, `float`,
    `tuple` [`str`, ...], `tuple` [`int`, ...], or `tuple` [`float`, ...].
    A tuple is either of fixed length, e.g. ``tuple[float, float]``, or of
    variable length, ``tuple[float, ...]``, which takes one or more values.

    If the definition of a member of the ``dataclass`` is like
    ``member: int = dataclasses.field(default=0, metadata={...})``
    and the metadata has "doc" member, the help message will contain
    ``metadata["doc"]``.

    Parameters
    ----------
    dataclass : `Any`
        Dataclass object.
    parser : `argparse._ActionsContainer`
        Command line parser
    prefix : `str`
        String to be prefixed to member names. For example, if prefix="config",
        then member "x" is exposed as a command line option "--config-x".
    """
    store_in_dataclass = typing.cast(
        type[argparse.Action],
        lambda *args, **kwargs: DataclassStoreAction(dataclass, prefix, *args, **kwargs),
    )

    def str_to_bool(value: str) -> bool:
        if value.lower() in ("yes", "true", "t", "1"):
            return True
        elif value.lower() in ("no", "false", "f", "0"):
            return False
        raise argparse.ArgumentTypeError(f"Boolean value expected, got '{value}'")

    for field in dataclasses.fields(dataclass):
        hyphened = field.name.replace("_", "-")
        optionname = f"--{prefix}-{hyphened}" if prefix else f"--{hyphened}"
        fieldtype = typing.cast(type, field.type)
        doc = field.metadata.get("doc", "")
        if fieldtype is str or fieldtype is int or fieldtype is float or fieldtype is bool:
            type_func = str_to_bool if fieldtype is bool else fieldtype
            parser.add_argument(
                optionname,
                metavar=fieldtype.__name__.upper(),
                type=type_func,
                action=store_in_dataclass,
                help=f"""
                {doc} (default: {getattr(dataclass, field.name)})
                """,
            )
            continue
        if typing.get_origin(fieldtype) is tuple:
            argtypes = typing.get_args(fieldtype)
            if len(argtypes) == 2 and argtypes[1] is Ellipsis and argtypes[0] in (str, int, float):
                elemtype = argtypes[0]
                default = ",".join(
                    f"{x:g}" if isinstance(x, float) else str(x) for x in getattr(dataclass, field.name)
                )
                parser.add_argument(
                    optionname,
                    metavar=f"{elemtype.__name__.upper()},...",
                    type=argtype_comma_separated(elemtype, nargs="+", restype=tuple),
                    action=store_in_dataclass,
                    help=f"""
                    {doc} (default: {default})
                    """,
                )
                continue
            nargs = len(argtypes)
            if nargs >= 1 and (
                all(t is str for t in argtypes)
                or all(t is int for t in argtypes)
                or all(t is float for t in argtypes)
            ):
                parser.add_argument(
                    optionname,
                    metavar=",".join(t.__name__.upper() for t in argtypes),
                    type=argtype_comma_separated(argtypes[0], nargs=nargs, restype=tuple),
                    action=store_in_dataclass,
                    help=f"""
                    {doc} (default: {",".join(str(x) for x in getattr(dataclass, field.name))})
                    """,
                )
                continue

        raise RuntimeError(f"dataclass member {field.name} cannot be made a command line option.")


def layout_paragraphs(text: str) -> str:
    """Lay out paragraphs so that they will fill the columns of the terminal.

    Parameters
    ----------
    text : `str`
        Text consisting of paragraphs separated by two linebreaks.

    Returns
    -------
    newtext : `str`
        Layed-out text.
    """
    width = max(1, shutil.get_terminal_size().columns - 2)
    return (
        "\n\n".join(
            textwrap.fill(re.sub(r"\s+", " ", paragraph.strip()), width=width)
            for paragraph in text.strip().split("\n\n")
        )
        + "\n"
    )


def unordered_parallel_map(
    processes: int | None, func: Callable[[T], U], arglist: Iterable[T]
) -> contextlib.AbstractContextManager[Iterable[U]]:
    """Unordered, parallel version of ``map``.

    This is a wrapper of ``multiprocessing.Pool.imap_unordered``.

    Parameters
    ----------
    processes : `int` | None
        Number of worker processes. If ``None``, all cores are used.
    func : `Callable` [[`T`], `U`]
        Function that maps `T` to `U`.
    arglist : `Iterable` [`T`]
        List of `T`.

    Returns
    -------
    results : `contextlib.AbstractContextManager` [`Iterable` [`U`]]
        Equivalent to iterable ``(func(t) for t in arglist)``, except that
        the order of the elements is unpredictable.
    """

    def _generator() -> Generator[U, None, None]:
        """Yield ``func(t)`` for ``t`` in ``arglist``.

        Yields
        ------
        result : `U`
            Result of ``func(t)``, where ``t`` belongs to ``arglist``.
        """
        if processes is not None and processes <= 1:
            yield from map(func, arglist)
        else:
            with (
                install_centralized_logger(),
                multiprocessing.Pool(processes, initializer=_poolworker_ignore_signal) as pool,
            ):
                yield from pool.imap_unordered(func, arglist)

    # `pool` variable in _generator() is closed only if the return value of
    # _generator() is iterated thoroughly or is closed. If it were not for
    # `contextlib.closing`, `pool` might stay alive after iteration is
    # interrupted by `break` or an exception.
    return contextlib.closing(_generator())


@contextlib.contextmanager
def install_centralized_logger() -> Generator[None, None, None]:
    """Install a centralized logger.

    This context manager installs a centralized logger in place of the current
    root logger. Centralizing the logger prevents concurrent log messages by
    multiple processes from interleaving in the middle of a line.
    """
    log = logging.getLogger()
    oldhandlers = list(log.handlers)
    newhandler: logging.handlers.QueueHandler | None = None
    listener: logging.handlers.QueueListener | None = None
    try:
        if oldhandlers:
            q: multiprocessing.Queue = multiprocessing.Queue()
            newhandler = logging.handlers.QueueHandler(q)
            listener = logging.handlers.QueueListener(q, *oldhandlers)
            log.addHandler(newhandler)
            for handler in oldhandlers:
                log.removeHandler(handler)

            listener.start()

        try:
            yield
        finally:
            if listener is not None:
                listener.stop()

    finally:
        while log.handlers:
            log.removeHandler(log.handlers[-1])
        for handler in oldhandlers:
            log.addHandler(handler)


def _poolworker_ignore_signal() -> None:
    """Ignore SIGINT.

    A worker process of `multiprocessing.Pool` must not die abruptly even if
    it receives a signal. We cannot avoid such a death by catching
    `KeyboardInterrupt` exceptions in a mapper function, because the worker
    process may be asleep outside the mapper function, having nothing to do.
    An exception handler in the mapper function cannot catch
    `KeyboardInterrupt` raised outside the function. If the worker process die
    abruptly, the main process will wait a reply from the dead worker,
    forever.

    Fortunately, all we have to do is to set signal handlers to SIG_IGN in
    worker processes. Worker processes do not have to kill themselves because
    the main process will kill workers if it wants to die, receiving a signal.
    """
    # It seems that signals other than SIGINT should not be ignored:
    # for example, if we were to ignore SIGTERM in addition to SIGINT,
    # the behavior of `multiprocessing.Pool` on Ctrl+C would be buggy again
    # (python-3.11).
    signal.signal(signal.SIGINT, signal.SIG_IGN)


class Multiplicity(enum.Enum):
    """Multiplicity: either SIMPLE or MULTIPLE."""

    SIMPLE = 0
    MULTIPLE = 1


def get_datasets(
    butler: Butler, where: str, dimensions: list[str], dataset_types: list[tuple[str, Multiplicity]]
) -> list[dict[str, DatasetRef | list[DatasetRef]]]:
    """Get datasets grouped by ``dimensions``.

    At least one group is returned.
    If no group is found, this function raises an exception.

    Parameters
    ----------
    butler : `Butler`
        Read-only butler.
    where : `str`
        Query string.
    dimensions : `list` [`str`]
        Dimensions by which to group datasets.
    dataset_types : `list` [tuple[`str`, `Multiplicity`]]
        Dataset types to get. If the second element in a tuple is
        ``Multiplicity.SIMPLE``, only one dataset per group is allowed.
        If it is ``Multiplicity.MULTIPLE``, multiple datasets per group are
        allowed.

    Returns
    -------
    datasets : `list` [`dict` [`str`, `DatasetRef` | `list` [`DatasetRef`]]]
        Dataset groups. Each element is a mapping from dataset type to either
        `DatasetRef` (when ``Multiplicity.SIMPLE``) or `list` [`DatasetRef`]
        (when ``Multiplicity.MULTIPLE``).
    """
    refsdict: dict[str, list[DatasetRef]] = {
        dataset_type: list(
            set(
                butler.query_datasets(
                    dataset_type,
                    where=where,
                    find_first=True,
                    limit=None,
                )
            )
        )
        for dataset_type, multiplicity in dataset_types
    }

    groupkeys = set[DatasetCoord]()
    for refs in refsdict.values():
        groupkeys = {coordinates_get(ref, dimensions) for ref in refs}
        break
    for refs in refsdict.values():
        groupkeys = coordinates_intersect(groupkeys, {coordinates_get(ref, dimensions) for ref in refs})

    groups = [
        {
            dataset_type: [
                ref for ref in refs if coordinates_iscompat(groupkey, coordinates_get(ref, dimensions))
            ]
            for dataset_type, refs in refsdict.items()
        }
        for groupkey in groupkeys
    ]

    groups = [group for group in groups if all(len(refs) > 0 for refs in group.values())]
    if not groups:
        raise RuntimeError(f'no dataset group matching the query ("{where}") is found.')

    for dataset_type, multiplicity in dataset_types:
        if multiplicity == Multiplicity.SIMPLE and any(len(group[dataset_type]) > 1 for group in groups):
            raise RuntimeError(
                f"multiple '{dataset_type}' are found (maybe database or program is broken hopelessly)."
            )

    multiplicities = dict(dataset_types)

    return [
        {
            dataset_type: (refs[0] if multiplicities[dataset_type] == Multiplicity.SIMPLE else refs)
            for dataset_type, refs in group.items()
        }
        for group in groups
    ]


DatasetCoord = frozenset[tuple[str, Any]]


def coordinates_get(ref: DatasetRef, dimensions: list[str]) -> DatasetCoord:
    """Get coordinates spanned by ``dimensions``.

    The returned value is like ``{("instrument", "PFS"), ("visit", 1000)}``.

    Parameters
    ----------
    ref : `DatasetRef`
        Dataset reference.
    dimensions : `list` [`str`]
        List of dimension names.

    Returns
    -------
    coordinates : DatasetCoord
        Coordinates.
    """
    return DatasetCoord((dim, ref.dataId[dim]) for dim in dimensions if dim in ref.dataId)


def coordinates_iscompat(coord1: DatasetCoord, coord2: DatasetCoord) -> bool:
    """Compare ``coord1`` and ``coord2`` not strictly.

    For example,
        coord1 = {("visit", 1000)}
        coord2 = {("visit", 1000), (arm, "b")}
    are considered compatible with each other.

    Parameters
    ----------
    coord1 : `DatasetCoord`
        Left-hand side of the comparison.
    coord2 : `DatasetCoord`
        Right-hand side of the comparison.

    Returns
    -------
    compat : bool
        True if two `DatasetCoord` are compatible.
    """
    return coord1 <= coord2 or coord2 <= coord1


def coordinates_intersect(coords1: set[DatasetCoord], coords2: set[DatasetCoord]) -> set[DatasetCoord]:
    """Take the intersection between two sets of `DatasetCoord`.

    Comparison between two `DatasetCoord` is based on ``coordinates_iscompat``.
    All `DatasetCoord` in ``coords1`` are assumed to have the same set of
    dimensions. So are all `DatasetCoord` in ``coords2``.

    Parameters
    ----------
    coords1 : `set` [`DatasetCoord`]
        Left-hand side of the intersection.
    coords2 : `set` [`DatasetCoord`]
        Right-hand side of the intersection.

    Returns
    -------
    intersection : `set` [`DatasetCoord`]
        Intersection of the two sets.
    """
    for coord in coords1:
        dims1 = {key for key, value in coord}
        break
    else:
        return set()

    for coord in coords2:
        dims2 = {key for key, value in coord}
        break
    else:
        return set()

    if dims1 == dims2:
        return coords1 & coords2

    if dims1 < dims2:
        pass
    elif dims2 < dims1:
        dims1, dims2 = dims2, dims1
        coords1, coords2 = coords2, coords1
    else:
        return set()

    # Note: lifting[y] = {x : P(x) = y},
    # where P is the projection from dim2 to dim1.
    lifting: dict[DatasetCoord, list[DatasetCoord]] = {}
    for coord in coords2:
        proj = DatasetCoord((key, value) for key, value in coord if key in dims1)
        lifted = lifting.get(proj)
        if lifted is None:
            lifted = lifting[proj] = []
        lifted.append(coord)

    intersection: set[DatasetCoord] = set()
    for coord in coords1 & set(lifting.keys()):
        intersection.update(lifting[coord])

    return intersection


def ignore_numpy_warnings[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Ignore numpy warnings caused by NaN and division by zero.

    This is a function decorator.

    Parameters
    ----------
    func : `Callable`
        A function.

    Returns
    -------
    func : `Callable`
        The same function as the argument, except that the function body is
        executed in an  environment where warnings are suppressed.
    """

    @functools.wraps(func)
    def with_numpy_warnings_ignored(*args: P.args, **kwargs: P.kwargs) -> R:
        """Run ``func`` in an  environment where warnings are suppressed."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r".*(?:NaN|invalid value encountered|divide by zero)")
            return func(*args, **kwargs)

    return with_numpy_warnings_ignored


@dataclasses.dataclass
class QuartzPercentiles:
    """Spread of the quartz ratio over the fibers of one spectrograph.

    Each fiber is reduced to the median over wavelength of its ratio to the
    reference quartz (or its pfsArm.flux/pfsArm.norm, if there is no
    reference). The fields below are percentiles of that quantity over
    the fibers.

    One instance describes a single (kind, visit, arm, spectrograph). Collected
    over the visits of a run, they make the trend plot.

    Parameters
    ----------
    kind : `str`
        Which ratio this measures. A key of ``QUARTZ_RATIO_KINDS``.
    arm : `ArmId`
        Arm name.
    spectrograph : `SpectrographId`
        Spectrograph ID.
    visit : `int`
        Visit of the target quartz.
    ref_visit : `int` | `None`
        Visit of the reference quartz, or `None` if there is none.
    obstime : `str`
        Date of observation of the target quartz, Hawaii standard time,
        in ISO format (``YYYY-mm-ddTHH:MM:SS.S``).
    values : `dict` [`float`, `float`]
        Percentiles of the per-fiber median quartz ratio, over the fibers,
        keyed by the percentile (e.g. 25 for the 25th percentile).
        Which percentiles are here is set by
        ``FiberNormsQaConfig.trend_percentiles``.
    """

    kind: str
    arm: str
    spectrograph: int
    visit: int
    ref_visit: int | None
    obstime: str
    values: dict[float, float]

    def to_row(self) -> dict[str, Any]:
        """Flatten into a row of a table.

        Returns
        -------
        row : `dict` [`str`, `Any`]
            The fields, with ``values`` spread over columns named by
            `percentile_column`.
        """
        row: dict[str, Any] = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
            if field.name != "values"
        }
        row.update({percentile_column(q): v for q, v in sorted(self.values.items())})
        return row


@dataclasses.dataclass
class FiberNormsQaStat:
    """Statistics.

    Parameters
    ----------
    hst : `str`
        Date of observation, Hawaii standard time.
    insrot : `float`
        Instrument rotation.
    azimuth : `float`
        Azimuthal angle of the telescope.
    sigma_std_median : `float`
        median of per-fiber standard deviations of normalized flux ratios.
    sigma_std_95 : `float`
        95 percentile of per-fiber standard deviations of normalized flux ratios.
    twosigma_std : `float`
        2 times ``sigma_std_median``
    twosigma_std_95 : `float`
        2 times ``sigma_std_95``
    sigma_iqr : `float`
        median of per-fiber scaled interquartile ranges of normalized flux ratios.
    df : `pd.DataFrame`
        Data frame. The following columns exist:

        - fiberId : `int`
            Fiber ID.
        - mtp_A : `str`
            MTP ID on Spectrograph System
        - mtpGroup : `str`
            MTP group.
        - arm : `ArmId`
            Arm name.
        - SM : `SpectrographId` | `Literal` [0]
            Spectrograph name. (Invalid if zero)
        - sigma : `float`
            Per-fiber standard deviation with respect to wavelength.
    """

    hst: str
    insrot: float
    azimuth: float
    sigma_std_median: float
    sigma_std_95: float
    twosigma_std: float
    twosigma_std_95: float
    sigma_iqr: float
    df: pd.DataFrame


class FiberNormsQaInput(typing.TypedDict):
    """Input dataset references for `FiberNormsQa`.

    Keys
    ----
    pfsConfig : `DatasetRef` (pointing to `PfsConfig`)
        Top-end fiber configuration.
    pfsArm : `list` [`DatasetRef`] (pointing to `PfsConfig`)
        PfsArm for assessment.
        All elements in the list must be equal up to "spectrograph".
    refArm : `list` [`DatasetRef`] (pointing to `PfsArm`), optional
        PfsArm for reference.
        All elements in the list must be equal up to "spectrograph".
        Absent if there is no reference: each pfsArm is then looked at by
        itself, as flux/norm.
    """

    pfsConfig: DatasetRef
    pfsArm: list[DatasetRef]
    refArm: NotRequired[list[DatasetRef]]


@dataclasses.dataclass
class FiberNormsQaConfig:
    """Config for `FiberNormsQa`."""

    fontsize: float = dataclasses.field(
        default=20,
        metadata={"doc": "Font size in points."},
    )
    figsize: tuple[float, float] = dataclasses.field(
        default=(30, 55), metadata={"doc": "Figure size (width, height) in inches."}
    )

    random_seed: str = dataclasses.field(
        default="FiberNormsQa random seed",
        metadata={"doc": "Random seed. This can be any text string."},
    )
    vmin: float = dataclasses.field(
        default=0.98, metadata={"doc": "min limit of normalized flux value in plots"}
    )
    vmax: float = dataclasses.field(
        default=1.02, metadata={"doc": "max limit of normalized flux value in plots"}
    )
    vmin2: float = dataclasses.field(default=0.0, metadata={"doc": "min limit of sigma in plots"})
    vmax2: float = dataclasses.field(default=0.02, metadata={"doc": "max limit of sigma in plots"})

    trend_vmin: float = dataclasses.field(
        default=0.971, metadata={"doc": "min limit of normalized ratio in the visit trend plot"}
    )
    trend_vmax: float = dataclasses.field(
        default=1.029, metadata={"doc": "max limit of normalized ratio in the visit trend plot"}
    )

    trend_bands: tuple[float, ...] = dataclasses.field(
        default=(25, 75, 10, 90, 1, 99),
        metadata={
            "doc": "percentile bands shaded in the visit trend plot, as pairs of lower and upper"
            " percentiles: e.g. 25,75,10,90,1,99,0.5,99.5 shades 25-75%%, 10-90%%, 1-99%% and"
            " 0.5-99.5%%. Narrower bands are drawn darker"
        },
    )

    wavelength_range_b: tuple[float, float] = dataclasses.field(
        default=(450, 650), metadata={"doc": "Wavelength range to use (b-arm)"}
    )
    wavelength_range_r: tuple[float, float] = dataclasses.field(
        default=(650, 950), metadata={"doc": "Wavelength range to use (r-arm)"}
    )
    wavelength_range_m: tuple[float, float] = dataclasses.field(
        default=(650, 950), metadata={"doc": "Wavelength range to use (m-arm)"}
    )
    wavelength_range_n: tuple[float, float] = dataclasses.field(
        default=(950, 1250), metadata={"doc": "Wavelength range to use (n-arm)"}
    )

    sigma_flag_threshold_b: float = dataclasses.field(
        default=0.009,
        metadata={"doc": "Fibers are flagged if stddev over wavelength is above this threshold (b-arm)"},
    )
    sigma_flag_threshold_r: float = dataclasses.field(
        default=0.0055,
        metadata={"doc": "Fibers are flagged if stddev over wavelength is above this threshold (r-arm)"},
    )
    sigma_flag_threshold_m: float = dataclasses.field(
        default=0.0055,
        metadata={"doc": "Fibers are flagged if stddev over wavelength is above this threshold (m-arm)"},
    )
    sigma_flag_threshold_n: float = dataclasses.field(
        default=0.0120,
        metadata={"doc": "Fibers are flagged if stddev over wavelength is above this threshold (n-arm)"},
    )
    subtract_error: bool = dataclasses.field(
        default=True,
        metadata={"doc": "subtract pfsArm variance in sigma calculation"},
    )
    normalize_2d: bool = dataclasses.field(
        default=True,
        metadata={
            "doc": "normalize every quartz ratio. Turning this off leaves the raw ratio, which"
            " need not sit near 1, so vmin/vmax and trend-vmin/trend-vmax will want re-setting."
            " This is the master switch over normalize-over-fiber and normalize-over-wavelength"
        },
    )
    normalize_over_fiber: bool = dataclasses.field(
        default=True,
        metadata={
            "doc": "when normalizing, divide by the median over the fibers, taken at each"
            " wavelength. This is what takes out a pattern common to every fiber"
        },
    )
    normalize_over_wavelength: bool = dataclasses.field(
        default=False,
        metadata={
            "doc": "when normalizing, divide by the median over the wavelengths, taken for each"
            " fiber. This takes out each fiber's overall throughput relative to the reference"
            " quartz, which is the very thing this QA watches, so it is off by default"
        },
    )

    @functools.cached_property
    def fontsize_large(self) -> float:
        """Get large font size.

        Returns
        -------
        large : `float`
            Large font size in points.
        """
        return self.fontsize * 1.25

    @functools.cached_property
    def fontsize_small(self) -> float:
        """Get small font size.

        Returns
        -------
        small : `float`
            Small font size in points.
        """
        return self.fontsize * 0.85

    @functools.cached_property
    def fontsize_x_small(self) -> float:
        """Get extra-small font size.

        Returns
        -------
        x_small : `float`
            Extra-small font size in points.
        """
        return self.fontsize * 0.75

    @functools.cached_property
    def fontsize_xx_small(self) -> float:
        """Get extra-extra-small font size.

        Returns
        -------
        xx_small : `float`
            Extra-extra-small font size in points.
        """
        return self.fontsize * 0.7

    @property
    def trend_band_pairs(self) -> list[tuple[float, float]]:
        """Get ``trend_bands`` as (lower, upper) pairs.

        Returns
        -------
        pairs : `list` [`tuple` [`float`, `float`]]
            Percentile bands, in the order given.

        Raises
        ------
        ValueError
            Raised if ``trend_bands`` is not a list of pairs with
            ``0 <= lower < upper <= 100``.
        """
        bands = tuple(float(x) for x in self.trend_bands)
        if not bands or len(bands) % 2 != 0:
            raise ValueError(f"need an even, positive number of values, got {len(bands)}")
        pairs = list(zip(bands[0::2], bands[1::2], strict=True))
        for lo, hi in pairs:
            if not 0 <= lo < hi <= 100:
                raise ValueError(f"band ({lo:g}, {hi:g}) must satisfy 0 <= lower < upper <= 100")
        return pairs

    @property
    def trend_percentiles(self) -> list[float]:
        """Get the percentiles to measure for the visit trend.

        Returns
        -------
        percentiles : `list` [`float`]
            The median and the edges of ``trend_bands``, sorted, unique.
        """
        return sorted({50.0, *(q for pair in self.trend_band_pairs for q in pair)})

    @functools.cached_property
    def wavelength_ranges(self) -> dict[ArmId, tuple[float, float]]:
        """Get a mapping from arm name to wavelength range.

        Returns
        -------
        wavelength_ranges : `dict` [`ArmId`, `tuple` [`float`, `float`]]
            Mapping from arm name to wavelength range.
        """
        return {
            "b": self.wavelength_range_b,
            "r": self.wavelength_range_r,
            "m": self.wavelength_range_m,
            "n": self.wavelength_range_n,
        }

    @functools.cached_property
    def sigma_flag_thresholds(self) -> dict[ArmId, float]:
        """Get a mapping from arm name to ``sigma_flag_threshold``.

        Returns
        -------
        sigma_flag_thresholds : `dict` [`ArmId`, `float`]
            Mapping from arm name to wavelength range.
        """
        return {
            "b": self.sigma_flag_threshold_b,
            "r": self.sigma_flag_threshold_r,
            "m": self.sigma_flag_threshold_m,
            "n": self.sigma_flag_threshold_n,
        }


@dataclasses.dataclass
class FluxOverNorm:
    """pfsArm.flux/pfsArm.norm of a quartz, over every spectrograph.

    This stands in for the visit's ``fiberNorms``, whose ``values`` it equals.

    Parameters
    ----------
    fiberId : `np.ndarray` of `int`, shape ``(num_fibers,)``
        Fiber IDs, sorted.
    wavelength : `np.ndarray` of `float`, shape ``(num_fibers, num_wavelengths)``
        Wavelengths.
    values : `np.ndarray` of `float`, shape ``(num_fibers, num_wavelengths)``
        pfsArm.flux/pfsArm.norm.
    """

    fiberId: np.ndarray
    wavelength: np.ndarray
    values: np.ndarray


class FiberNormsQa:
    """FiberNorms QA.

    Parameters
    ----------
    butler : `Butler`
        Read-only butler.
    output : `str`
        Output directory path.
    input : `FiberNormsQaInput`
        Input dataset references.
    config : `FiberNormsQaConfig`
        Configuration.
    log : `logging.Logger` | None
        Parent logger.
    """

    def __init__(
        self,
        butler: Butler,
        output: str,
        input: FiberNormsQaInput,
        *,
        config: FiberNormsQaConfig | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        # Constructed per call rather than in the signature: a default built at
        # import time would be shared by every instance.
        if config is None:
            config = FiberNormsQaConfig()
        if log is not None:
            self.log = log.getChild(type(self).__qualname__)
        else:
            self.log = logging.getLogger(type(self).__qualname__)

        self._validate_input(input)

        self.log = self.log.getChild(
            f"[visit={input['pfsArm'][0].dataId['visit']} arm={input['pfsArm'][0].dataId['arm']}]"
        )

        self.log.info("Reading datasets...")

        self.output = output
        refArmRefs = input.get("refArm")
        self.ref_visit: int | None = (
            typing.cast(int, refArmRefs[0].dataId["visit"]) if refArmRefs is not None else None
        )
        self.visit = typing.cast(int, input["pfsArm"][0].dataId["visit"])
        self.arm = typing.cast(str, input["pfsArm"][0].dataId["arm"])
        self.config = config

        self.pfsConfig: PfsConfig = butler.get(input["pfsConfig"])
        self.pfsArmDict = typing.cast(
            dict[SpectrographId, PfsArm],
            {ref.dataId["spectrograph"]: butler.get(ref) for ref in input["pfsArm"]},
        )
        self.refArmDict: dict[SpectrographId, PfsArm] | None = (
            typing.cast(
                dict[SpectrographId, PfsArm],
                {ref.dataId["spectrograph"]: butler.get(ref) for ref in refArmRefs},
            )
            if refArmRefs is not None
            else None
        )

        self.spectrographs = sorted(self.pfsArmDict.keys())

        self.wavelength_range = self.config.wavelength_ranges[self.arm]

        # Threshold for odd fiber
        self.sigma_flag_entire = self.config.sigma_flag_thresholds[self.arm]

        self.random = random.Random(f"{self.visit} {self.ref_visit} {self.arm} {self.config.random_seed}")

        # These two are used in captions of figures.
        self.datastore = str(butler._config.configDir)
        self.collections = str(butler.collections.defaults)

        self._cache_pfsArmRatio: dict[SpectrographId, PfsArmRatio] = {}
        self._cache_flux_over_norm: FluxOverNorm | None = None

    def run(self) -> None:
        """Do the task."""
        self.log.info("Computing statistics...")

        dataframe_path = os.path.join(
            self.output, f"sigma_perFiber_{self.arm}_{self.visit}{over_suffix(self.ref_visit)}.csv"
        )
        stat_path = os.path.join(
            self.output, f"sigma_perFiber_{self.arm}_{self.visit}{over_suffix(self.ref_visit)}.json"
        )
        figure_path = os.path.join(
            self.output, f"fiberNormsQa_{self.arm}_{self.visit}{over_suffix(self.ref_visit)}.png"
        )

        stat = self.get_stat()

        os.makedirs(self.output, exist_ok=True)
        self.log.info("Writing %s...", dataframe_path)
        stat.df.to_csv(dataframe_path, index=False)

        # save estimated value
        jsonobj = dataclasses.asdict(stat)
        jsonobj.pop("df")
        self.log.info("Writing %s...", stat_path)
        with open(stat_path, "w") as fcomp:
            json.dump(jsonobj, fcomp, indent="  ", ensure_ascii=False)

        try:
            matplotlib.use("agg")
            fig = self.make_plot(stat.df)
            self.log.info("Writing %s...", figure_path)
            fig.savefig(figure_path, bbox_inches="tight")
        finally:
            plt.close()

        self.log.info("Done.")

    def get_stat(self) -> FiberNormsQaStat:
        """Get statistics.

        Returns
        -------
        stat : `FiberNormsQaStat`
            statistics.
        """
        df = pd.DataFrame(FiberIds().data)[["fiberId", "mtp_A"]]
        # MTP group of, say, mtp_A="D3-3-4-28-26" is ""D3-3-4" (first 6 chars)
        df["mtpGroup"] = df["mtp_A"].apply(lambda mtp_A: mtp_A[0:6])
        df["arm"] = self.arm
        df["SM"] = 0
        df["sigma"] = np.nan

        sigma_list: list[np.ndarray[tuple[int], np.dtype[np.floating]]] = []

        for spec in self.spectrographs:
            pfsArmRatio = self._get_pfsArmRatio(spec)

            pfsArm = pfsArmRatio.pfsArm
            ratio = pfsArmRatio.flux_over_norm_ratio

            df.loc[df["fiberId"].isin(pfsArm.fiberId), "SM"] = spec

            # per-fiber standard deviation with respect to wavelength.
            sigma = np.nanstd(ratio, axis=1)
            sigma_list.append(sigma)

            q3, q1 = np.nanpercentile(ratio, [75, 25], axis=1)
            sigma_iqr = 0.741 * (q3 - q1)

            # subtract statistical noise
            if self.config.subtract_error:
                self.log.info("Subtracting noise...")
                # A ratio of two spectra carries the noise of both.
                num_spectra = 1 if self.ref_visit is None else 2
                var_stat = num_spectra / np.nanmedian(pfsArm.variance, axis=1)
                sigma_iqr = np.sqrt(np.maximum(sigma_iqr**2 - var_stat, 0))

            # mineo: Is it guaranteed that the orders of fiberId on both sides of "=" are equal?
            df.loc[df["fiberId"].isin(pfsArm.fiberId), ["sigma"]] = sigma_iqr

        arr = np.concatenate(sigma_list)

        return FiberNormsQaStat(
            hst=self._get_metadata("HST"),
            insrot=self._get_metadata("INSROT"),
            azimuth=self._get_metadata("AZIMUTH"),
            sigma_std_median=float(np.median(arr)),
            sigma_std_95=float(np.nanpercentile(arr, 95)),
            twosigma_std=float(np.median(arr * 2)),
            twosigma_std_95=float(np.nanpercentile(arr * 2, 95)),
            sigma_iqr=float(np.nanmedian(df["sigma"])),
            df=df,
        )

    @ignore_numpy_warnings
    def get_percentiles(self) -> list[QuartzPercentiles]:
        """Get the spread of the quartz ratio over the fibers.

        One element per spectrograph per kind of ratio.
        See `QuartzPercentiles` and ``QUARTZ_RATIO_KINDS``.

        Returns
        -------
        percentiles : `list` [`QuartzPercentiles`]
            Percentiles.
        """
        percentiles: list[QuartzPercentiles] = []
        obstime = utc2hst(self._get_obstime())

        for spec in self.spectrographs:
            pfsArmRatio = self._get_pfsArmRatio(spec)
            for kind, attribute in QUARTZ_RATIO_KINDS.items():
                ratio = getattr(pfsArmRatio, attribute)
                median_per_fiber = np.nanmedian(ratio, axis=1)
                qs = self.config.trend_percentiles
                values = np.nanpercentile(median_per_fiber, qs)
                percentiles.append(
                    QuartzPercentiles(
                        kind=kind,
                        arm=self.arm,
                        spectrograph=spec,
                        visit=self.visit,
                        ref_visit=self.ref_visit,
                        obstime=obstime,
                        values={q: float(v) for q, v in zip(qs, values, strict=True)},
                    )
                )

        return percentiles

    def _get_metadata(self, key: str) -> Any:
        """Get pfsArm's metadata.

        It is assumed that all ``pfsArm`` in ``self.pfsArmDict``
        have the same value for ``key``.

        Parameters
        ----------
        key : `str`
            Name of the metadata to get.

        Returns
        -------
        value : `Any`
            Metadata value.
        """
        for pfsArm in self.pfsArmDict.values():
            if key == "EXPTIME":
                return pfsArm.identity._expTime
            else:
                # Any pfsArm will do.
                return pfsArm.metadata[key]
        raise RuntimeError("self.pfsArmDict is empty.")

    def _get_obstime(self) -> str:
        """Get the time of observation of the target quartz.

        This is what ``fiberNorms.metadata["DATEOBS"]`` held: the drp_stella
        task that makes ``fiberNorms`` copies it from the pfsArm of the first
        spectrograph. The spectrographs differ by a few seconds.

        Returns
        -------
        obstime : `str`
            Time of observation, UTC, in ISO format.
        """
        if not self.spectrographs:
            raise RuntimeError("self.pfsArmDict is empty.")
        return self.pfsArmDict[self.spectrographs[0]].identity.obsTime

    def _get_pfsArmRatio(self, spec: SpectrographId) -> "PfsArmRatio":
        """Get an instance of `PfsArmRatio`.

        The return value will be cached.

        Returns
        -------
        pfsArmRatio : `PfsArmRatio`
            Ratio of a pfsArm to another pfsArm (or the pfsArm alone, if
            there is no reference).
        """
        pfsArmRatio = self._cache_pfsArmRatio.get(spec)
        if pfsArmRatio is None:
            pfsArmRatio = self._cache_pfsArmRatio[spec] = PfsArmRatio(
                self.refArmDict[spec] if self.refArmDict is not None else None,
                self.pfsArmDict[spec],
                self.pfsConfig,
                self.wavelength_range,
                normalize=self.config.normalize_2d,
                normalize_over_fiber=self.config.normalize_over_fiber,
                normalize_over_wavelength=self.config.normalize_over_wavelength,
            )

        return pfsArmRatio

    def _get_flux_over_norm(self) -> "FluxOverNorm":
        """Get pfsArm.flux/pfsArm.norm of the target quartz.

        This is what the target's ``fiberNorms.values`` is: the drp_stella
        task that makes ``fiberNorms`` computes it from the very same pfsArm.
        Fibers are those that are GOOD in pfsConfig, from every spectrograph,
        sorted by fiberId. Outside the wavelength range in use, and where the
        ratio is infinite, values are NaN.

        The return value will be cached.

        Returns
        -------
        fluxOverNorm : `FluxOverNorm`
            pfsArm.flux/pfsArm.norm.
        """
        cache = self._cache_flux_over_norm
        if cache is not None:
            return cache

        wmin, wmax = self.wavelength_range
        pfsConfig = self.pfsConfig.select(fiberStatus=FiberStatus.GOOD)

        fiberId: list[np.ndarray] = []
        wavelength: list[np.ndarray] = []
        values: list[np.ndarray] = []
        for spec in self.spectrographs:
            pfsArm = self.pfsArmDict[spec]
            pfsArm = pfsArm[np.isin(pfsArm.fiberId, pfsConfig.fiberId)]
            with np.errstate(invalid="ignore", divide="ignore"):
                value = pfsArm.flux / pfsArm.norm
            value = np.where((wmin <= pfsArm.wavelength) & (pfsArm.wavelength <= wmax), value, np.nan)
            value = np.where(np.isinf(value), np.nan, value)
            fiberId.append(pfsArm.fiberId)
            wavelength.append(pfsArm.wavelength)
            values.append(value)

        fiberIdArray = np.concatenate(fiberId)
        indices = np.argsort(fiberIdArray)
        fluxOverNorm = FluxOverNorm(
            fiberId=fiberIdArray[indices],
            wavelength=np.concatenate(wavelength)[indices],
            values=np.concatenate(values)[indices],
        )

        self._cache_flux_over_norm = fluxOverNorm
        return fluxOverNorm

    @staticmethod
    def _validate_input(input: FiberNormsQaInput) -> None:
        """Check the consistency of input dataset references.

        Parameters
        ----------
        input : `FiberNormsQaInput`
            Input dataset references.

        Raises
        ------
        RuntimeError
            If ``input`` is inconsistent.
        """
        refArm = input.get("refArm", [])
        if "refArm" in input and len(input["pfsArm"]) != len(refArm):
            raise RuntimeError("number of input pfsArms is different from that of refArms.")
        if not input["pfsArm"]:
            raise RuntimeError("number of input pfsArms is zero.")

        instrument = input["pfsArm"][0].dataId["instrument"]
        visit = input["pfsArm"][0].dataId["visit"]
        arm = input["pfsArm"][0].dataId["arm"]

        if (
            any(instrument != ref.dataId["instrument"] for ref in input["pfsArm"])
            or any(instrument != ref.dataId["instrument"] for ref in refArm)
            or instrument != input["pfsConfig"].dataId["instrument"]
        ):
            raise RuntimeError("instruments of input datasets are not unique.")

        if (
            any(visit != ref.dataId["visit"] for ref in input["pfsArm"])
            or visit != input["pfsConfig"].dataId["visit"]
        ):
            raise RuntimeError("visits of input datasets are not unique.")

        if any(arm != ref.dataId["arm"] for ref in input["pfsArm"]) or any(
            arm != ref.dataId["arm"] for ref in refArm
        ):
            raise RuntimeError("arms of input datasets are not unique.")

        specs = {ref.dataId["spectrograph"] for ref in input["pfsArm"]}
        if len(specs) != len(input["pfsArm"]):
            raise RuntimeError("there are duplicate pfsArms in the input.")

        if "refArm" in input:
            ref_visit = refArm[0].dataId["visit"]
            if any(ref_visit != ref.dataId["visit"] for ref in refArm):
                raise RuntimeError("reference visits of input datasets are not unique.")

            ref_specs = {ref.dataId["spectrograph"] for ref in refArm}
            if specs != ref_specs:
                raise RuntimeError("set of spectrographs of pfsArms is different from that of refArms.")

    def make_plot(self, df: pd.DataFrame) -> plt.Figure:
        """Make a figure with matplotlib.

        Parameters
        ----------
        df : `pd.DataFrame`
            Data frame. The following columns must exist:

            - fiberId : `int`
                Fiber ID.
            - mtp_A : `str`
                MTP ID on Spectrograph System
            - mtpGroup : `str`
                MTP group.
            - arm : `ArmId`
                Arm name.
            - SM : `SpectrographId` | `Literal` [0]
                Spectrograph name. (Invalid if zero)
            - sigma : `float`
                Per-fiber standard deviation with respect to wavelength.

        Returns
        -------
        figure : `plt.Figure`
            Figure.
        """
        df = df[df["mtpGroup"].str.contains("U") | df["mtpGroup"].str.contains("D")]
        # Every MTP group, whether or not any of its fibers is used by this
        # dataset. [4] shows them all, so that a missing group is visible as
        # an empty column rather than by its absence.
        mtp_groups = df["mtpGroup"].drop_duplicates().tolist()
        df = df[df["SM"] != 0]
        df = df.reset_index()
        ins = self._get_metadata("INSROT")
        azi = np.round(self._get_metadata("AZIMUTH"), 2)
        tex = np.round(self._get_metadata("EXPTIME"))

        fig = plt.figure(
            num="fiberNormsQA", figsize=self.config.figsize, clear=True, facecolor="w", edgecolor="k"
        )

        # Number of columns of odd fibers shown.
        ncols_odd = 5
        # Number of rows of odd fibers shown.
        nrows_odd = 2

        # extract odd MTPs/fibers
        df_odd = df[df["sigma"] > self.sigma_flag_entire]
        # select a number of odd fibers with the largest sigma.
        df_odd = df_odd.sort_values("sigma", ascending=False)
        df_odd = df_odd[0 : ncols_odd * nrows_odd]
        df_odd = df_odd.reset_index()
        n_odd = len(df_odd)

        nrows = 4 + 4  # last four rows are for showing spectra

        gs_master = gridspec.GridSpec(
            nrows=nrows, ncols=6, height_ratios=np.full(nrows, 1), wspace=0.7, hspace=0.5
        )

        ax5 = fig.add_subplot(gs_master[1, 0], aspect="equal")  # --For PFI image with pfsArm
        ax6 = fig.add_subplot(gs_master[1, 1], aspect="equal")  # --For PFI image with pfsArm
        ax7 = fig.add_subplot(gs_master[2, 0], aspect="equal")  # --For PFI image with pfsArm
        ax8 = fig.add_subplot(gs_master[2, 1], aspect="equal")  # --For PFI image with pfsArm
        ax9 = fig.add_subplot(gs_master[3, 0], aspect="equal")  # --For PFI image with flux/norm
        ax10 = fig.add_subplot(gs_master[3, 1])  # --For 2D spectrum of flux/norm
        # For 2D spectral image
        ax13 = fig.add_subplot(gs_master[1:3, 2:6])
        # The cell is much wider than it is tall. Keep the plot itself square:
        # its height is what limits it, so this costs no size, only the margin
        # either side.
        ax13.set_box_aspect(1)
        # For sigma per fiber
        ax14 = fig.add_subplot(gs_master[3, 2:6])

        # [4] Measured sigma for each fiber.
        self._make_plot_sigma_per_fiber(ax14, df, mtp_groups)

        # [2] 2D spectrum of quartz ratio.
        self._make_plot_quartz_ratio_by_wavelength(ax13, df)

        # [1] PFI IMAGES (pfsArm.flux/pfsArm.norm)
        fig.text(
            0.15,
            0.78,
            "[1] Quartz ratio measured from pfsArm.flux / pfsArm.norm"
            if self.ref_visit is not None
            else "[1] Quartz pfsArm.flux / pfsArm.norm, normalized",
            fontsize=self.config.fontsize,
        )
        self._make_plot_quartz_ratio_by_position_n_sigma(ax5, df, n=2)
        self._make_plot_quartz_ratio_by_position_median(ax6)
        self._make_plot_quartz_ratio_by_position_at_pixel(ax7, pixel_index=1500)
        self._make_plot_quartz_ratio_by_position_at_pixel(ax8, pixel_index=3500)

        # [3] PFI IMAGES (flux/norm of the target, not normalized)
        fig.text(0.15, 0.59, "[3] pfsArm.flux/pfsArm.norm of target quartz", fontsize=self.config.fontsize)
        self._make_plot_flux_over_norm_by_position(ax9)
        self._make_plot_flux_over_norm_by_wavelength(ax10)

        is_dirty = (self.visit != self.ref_visit) and (len(df_odd) > 0)

        if is_dirty:
            # [5] 1D spectra measured from pfsArm
            gs_spec = gridspec.GridSpecFromSubplotSpec(
                nrows=nrows_odd, ncols=ncols_odd, subplot_spec=gs_master[4:6, :], wspace=0.3, hspace=0.5
            )
            fig.text(
                0.35,
                0.49,
                "[5] Example spectra for flagged fibers with large flux scatters (red marked in [2])",
                fontsize=self.config.fontsize,
            )
            for i in range(n_odd):
                axs = fig.add_subplot(gs_spec[i // ncols_odd, i % ncols_odd])
                self._make_plot_1d_spectra(axs, df_odd.iloc[i])

            # [6] 1D spectra of flux/norm, for the fibers of [5],
            # panel for panel.
            gs_spec2 = gridspec.GridSpecFromSubplotSpec(
                nrows=nrows_odd, ncols=ncols_odd, subplot_spec=gs_master[6:8, :], wspace=0.3, hspace=0.5
            )
            fig.text(
                0.35,
                0.29,
                "[6] pfsArm.flux/pfsArm.norm of the same fibers as [5], in the same order",
                fontsize=self.config.fontsize,
            )
            for i in range(n_odd):
                axs = fig.add_subplot(gs_spec2[i // ncols_odd, i % ncols_odd])
                self._make_plot_example_flux_over_norm(axs, df, df_odd.iloc[i]["fiberId"])

        sigma_typ = np.nanmedian(df["sigma"])

        if sigma_typ >= self.sigma_flag_entire:
            flag = "Yes"
            strcolor = "red"
        else:
            flag = "No"
            strcolor = "black"

        obsdate = utc2hst(self._get_obstime())

        fig.text(0.1, 0.85, "fiberNormsQA ver. 1.0", fontsize=self.config.fontsize_x_small)
        fig.text(
            0.7,
            0.85,
            f"Flag for fiber throughput variation={flag}",
            color=strcolor,
            fontsize=self.config.fontsize_large,
            bbox={"facecolor": "yellow", "alpha": 1.0},
        )
        fig.text(
            0.1,
            0.83,
            f"visit_target={self.visit}",
            fontweight="bold",
            fontsize=self.config.fontsize_large,
        )
        fig.text(
            0.1,
            0.82,
            f"visit_reference={self.ref_visit if self.ref_visit is not None else 'none'},"
            + f" arm={self.arm}, obsdate={obsdate},"
            + f" insrot={ins}deg, azimuth={azi}deg, exptime={tex}sec",
            fontsize=self.config.fontsize_large,
        )
        pfs_pipe2d = eups.getSetupVersion("pfs_pipe2d")
        fig.text(
            0.1,
            0.81,
            f"datastore={self.datastore}, collections={self.collections}, pfs_pipe2d={pfs_pipe2d}",
            fontsize=self.config.fontsize_large,
        )

        # A ratio of two spectra carries the noise of both.
        num_spectra = 1 if self.ref_visit is None else 2
        sub_text = (
            f", where sqrt({num_spectra}/pfsArm.variance) is subtracted in quadrature."
            if self.config.subtract_error
            else "."
        )
        if self.ref_visit is not None:
            intro = (
                "fiberNormsQA is to monitor fiber throughput variation. "
                "We took quartz flux ratios for some of the figures "
                "to investigate how much quartz flux varies with time, "
                "i.e., quartz ratio = (pfsArm.flux/pfsArm.norm)(visit_target)"
                "/(pfsArm.flux/pfsArm.norm)(visit_reference). "
                "The reference quartz is given in the command line (see visit number above)."
            )
        else:
            intro = (
                "fiberNormsQA is to monitor fiber throughput variation. "
                "No reference quartz is given, so the target quartz is looked at by itself: "
                "quartz ratio = (pfsArm.flux/pfsArm.norm)(visit_target), normalized as configured. "
                "It shows what pfsArm.norm, which fiberNorms_calib is folded into, leaves in the quartz."
            )
        paragraphs: list[str] = [
            intro,
            f"Sigma is measured from 0.741*(Q75-Q25){sub_text}",
            "Descriptions for each sub-fig component are as follows.",
            "[1] PFI image of quartz ratios. "
            "2 sigma per fiber and median flux ratio per fiber are represented "
            "in the upper left and in the upper right figure, respectively. "
            "We also represent median flux ratios at two different wavelength points via PFI images.",
            "[2] 2D spectrum of quartz ratio. If the measured sigma of a fiber is larger than "
            f"{self.sigma_flag_entire}, a red cross marks its fiberId on the left side.",
            "[3] pfsArm.flux/pfsArm.norm of target quartz, not normalized. Plotting bounds are 2.5$\\sigma$.",
            "[4] Measured sigma for each fiber. "
            f"Each fiber is coloured by its spectrograph: {self._get_sm_colour_caption()}. "
            "Every MTP group is shown, so a group none of whose fibers is used "
            "appears as an empty column. "
            "The median values in all MTP groups are represented by the blue dashed line "
            "and 4 sigma by the red dashed line. "
            "This figure is to check flux variation with MTP unit: "
            "an MTP group above the red dashed line has a large flux variation.",
        ]

        if is_dirty:
            quartz_ratio = (
                "pfsArm.flux(target)/pfsArm.norm(target)/pfsArm.flux(reference)/pfsArm.norm(reference)"
                if self.ref_visit is not None
                else "pfsArm.flux(target)/pfsArm.norm(target)"
            )
            paragraphs += [
                f"[5] Spectra of fibers with large sigma, with a maximum of {ncols_odd * nrows_odd}. "
                "Blue plots represent normalized spectra obtained by quartz ratio "
                f"(i.e. {quartz_ratio}) "
                "and light green plots represent median filtered spectra. "
                "FiberIds are shown in the upper left. "
                "Measured sigma per fiber is shown in the lower left. "
                "Red dashed lines represent 2sigma lines of median filtered spectra.",
                "[6] pfsArm.flux/pfsArm.norm of target quartz, not normalized, for the same fibers as [5] "
                "and in the same order, so each panel sits below its counterpart.",
            ]

        fig.tight_layout()
        self._add_footnote(fig, paragraphs)
        return fig

    def _add_footnote(self, fig: plt.Figure, paragraphs: list[str]) -> None:
        """Add a footnote below everything drawn, as wide as it.

        The footnote starts at the left edge of what is drawn so far, and each
        paragraph is wrapped so that no line is wider than that. Call this
        after the layout is final.

        Parameters
        ----------
        fig : `plt.Figure`
            Figure.
        paragraphs : `list` [`str`]
            Paragraphs of the footnote. Each starts on a new line.
        """
        renderer = fig.canvas.get_renderer()
        drawn = fig.get_tightbbox(renderer)  # in inches
        fig_width, fig_height = fig.get_size_inches()
        max_width = drawn.width * fig.dpi  # in pixels, as the renderer measures

        prop = FontProperties(size=self.config.fontsize_large)

        def width_of(line: str) -> float:
            width, _height, _descent = renderer.get_text_width_height_descent(line, prop, ismath="$" in line)
            return width

        lines: list[str] = []
        for paragraph in paragraphs:
            line = ""
            for word in paragraph.split():
                candidate = f"{line} {word}" if line else word
                if line and width_of(candidate) > max_width:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)

        fig.text(
            drawn.x0 / fig_width,
            # A little below the lowest of what is drawn.
            (drawn.y0 - 0.3) / fig_height,
            "\n".join(lines),
            fontsize=self.config.fontsize_large,
            ha="left",
            va="top",
        )

    def _get_sm_colour_caption(self) -> str:
        """Describe the colour given to each spectrograph, for the caption.

        Only the spectrographs present in this dataset are described.

        Returns
        -------
        caption : `str`
            Text like ``"SM1 blue, SM2 green"``.
        """
        return ", ".join(f"SM{spec} {SM_COLOR_NAMES[spec]}" for spec in self.spectrographs)

    def _make_plot_sigma_per_fiber(
        self, ax: matplotlib.axes.Axes, df: pd.DataFrame, mtp_groups: list[str]
    ) -> None:
        """Plot measured sigma for each fiber.

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        df : `pd.DataFrame`
            Data frame. The following columns must exist:

            - fiberId : `int`
                Fiber ID.
            - mtpGroup : `str`
                MTP group.
            - SM : `SpectrographId` | `Literal` [0]
                Spectrograph name. (Invalid if zero)
            - sigma : `float`
                Per-fiber standard deviation with respect to wavelength.
        mtp_groups : `list` [`str`]
            Every MTP group to show on the x axis, in the order to show them.
            Groups without any fiber in ``df`` are shown as empty columns.
        """
        ax.set_title("[4] Sigma per fiber", fontsize=self.config.fontsize)
        # Register the whole list as the categories of the x axis, so that the
        # groups missing from `df` still get a tick.
        ax.xaxis.update_units(mtp_groups)
        # One call per spectrograph, so that each gets its own colour. The
        # caption tells the reader which colour is which.
        for spec in self.spectrographs:
            selected = df["SM"] == spec
            ax.scatter(
                df["mtpGroup"][selected],
                df["sigma"][selected],
                c=SM_COLORS[spec],
                label=f"SM{spec}",
                rasterized=True,
            )
        ax.set_xlim(-0.5, len(mtp_groups) - 0.5)

        sigma_median = np.nanmedian(df["sigma"])
        ax.axhline(sigma_median, ls="dashed", c="blue", zorder=0)
        ax.annotate(
            "median",
            (0.9, 0.1),
            c="blue",
            fontsize=self.config.fontsize_xx_small,
            xycoords="axes fraction",
        )
        clip = 4
        sigma_of_sigma = sigma_median + clip * np.std(df["sigma"])
        ax.axhline(sigma_of_sigma, ls="dashed", c="red", zorder=0)
        ax.text("D2-1-4", 1.2 * sigma_of_sigma, "4 sigma", c="red", fontsize=self.config.fontsize_xx_small)
        ax.text(
            0.85,
            0.9,
            rf"${clip}\sigma$ = {sigma_of_sigma:.4f}",
            color="red",
            transform=ax.transAxes,
            fontsize=self.config.fontsize_small,
            bbox={"facecolor": "white", "alpha": 0.5},
        )
        ax.text(
            0.85,
            0.8,
            f"median = {sigma_median:.4f}",
            color="blue",
            transform=ax.transAxes,
            fontsize=self.config.fontsize_small,
            bbox={"facecolor": "white", "alpha": 0.5},
        )

        ax.grid(axis="both", which="both", linestyle="--", linewidth=0.5)
        ax.set_xlabel("MTP group", fontsize=self.config.fontsize_x_small)
        ax.set_ylabel(r"$\sigma$ (0.741*(Q75-Q25))", fontsize=self.config.fontsize_x_small)
        ax.tick_params("x", labelrotation=90)

    def _make_plot_quartz_ratio_by_wavelength(self, ax: matplotlib.axes.Axes, df: pd.DataFrame) -> None:
        """Plot 2D spectrum of quartz ratio.

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        df : `pd.DataFrame`
            Data frame. The following columns must exist:

            - fiberId : `int`
                Fiber ID.
            - SM : `SpectrographId` | `Literal` [0]
                Spectrograph name. (Invalid if zero)
            - sigma : `float`
                Per-fiber standard deviation with respect to wavelength.
        """
        # [2] 2D spec of quartz ratio
        ax.set_title(
            "[2] 2D spectrum of quartz ratio measured from pfsArm.flux/pfsArm.norm",
            fontsize=self.config.fontsize,
        )
        ax.set_xlabel("wavelength [nm]", fontsize=self.config.fontsize_large)
        ax.set_ylabel("fiberId", fontsize=self.config.fontsize_large)

        wmin, _wmax = self.wavelength_range

        for spec in self.spectrographs:
            pfsArmRatio = self._get_pfsArmRatio(spec)
            pfsArm = pfsArmRatio.pfsArm
            ratio = pfsArmRatio.flux_over_norm_ratio
            fibs = np.array(
                [
                    np.full_like(pfsArm.wavelength[np.where(pfsArm.fiberId == f)[0][0]], f)
                    for f in pfsArm.fiberId
                ]
            )

            # plot quartz ratio as contour (fiberId vs wavelength)
            sc = ax.scatter(
                pfsArm.wavelength,
                fibs,
                c=ratio,
                vmin=self.config.vmin,
                vmax=self.config.vmax,
                s=0.6,
                # Without this, every marker is stroked with a 1.5pt edge,
                # which is wider than the marker itself and dominates the
                # rendering time of the millions of points plotted here.
                linewidths=0,
                alpha=1.0,
                label="quartz",
                rasterized=True,
            )

            oddfib = df["fiberId"][(df["SM"] == spec) & (df["sigma"] > self.sigma_flag_entire)].values
            for i_fib in oddfib:
                ax.scatter(wmin, i_fib, marker="+", color="red", s=150, alpha=0.8)

        # Placed in axes fractions, so that it follows the box of `ax`, which set_box_aspect squares
        # and thereby makes narrower than its cell. An AxesDivider would measure from the cell
        # instead, leaving the colorbar detached from the plot.
        cax = ax.inset_axes((1.01, 0.0, 0.02, 1.0))

        fig = ax.figure
        if fig is not None:
            fig.colorbar(sc, cax=cax)

    def _attach_colorbar(self, ax: matplotlib.axes.Axes, mappable: Any) -> Any:
        """Attach a colorbar to the right of ``ax``.

        The colorbar is anchored to the drawn box of ``ax``, so that it keeps
        the height of the box even when ``ax`` has a fixed aspect ratio.

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        mappable : `Any`
            Mappable (typically the return value of ``ax.scatter``).

        Returns
        -------
        colorbar : `matplotlib.colorbar.Colorbar` | `None`
            The colorbar, or `None` if ``ax`` belongs to no figure.
        """
        fig = ax.figure
        if fig is None:
            return None

        cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.1)
        colorbar = fig.colorbar(mappable, cax=cax)
        colorbar.ax.tick_params(labelsize=self.config.fontsize_xx_small)
        return colorbar

    def _set_pfi_axes_decorations(self, ax: matplotlib.axes.Axes, title: str) -> None:
        """Set the title, the axis labels and the axis ranges of a PFI image.

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        title : `str`
            Title of the axes.
        """
        ax.set_xlim(xmin=-250, xmax=250)
        ax.set_ylim(ymin=-250, ymax=250)
        ax.yaxis.set_ticks_position("left")
        ax.set_title(title, fontsize=self.config.fontsize_small)
        ax.set_xlabel("X(PFI) [mm]", fontsize=self.config.fontsize_x_small)
        ax.set_ylabel("Y(PFI) [mm]", fontsize=self.config.fontsize_x_small)
        ax.tick_params(labelsize=self.config.fontsize_xx_small)

    def _make_plot_quartz_ratio_by_position_n_sigma(
        self, ax: matplotlib.axes.Axes, df: pd.DataFrame, n: float
    ) -> None:
        """Plot PFI image of quartz ratios (2 sigma per fiber).

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        df : `pd.DataFrame`
            Data frame. The following columns must exist:

            - fiberId : `int`
                Fiber ID.
            - SM : `SpectrographId` | `Literal` [0]
                Spectrograph name. (Invalid if zero)
            - sigma : `float`
                Per-fiber standard deviation with respect to wavelength.
        n : `float`
            ``n`` of ``n * sigma``.
        """
        for spec in self.spectrographs:
            pfsconfig = self._get_pfsArmRatio(spec).pfsConfig
            sc = ax.scatter(
                pfsconfig.pfiCenter[:, 0],
                pfsconfig.pfiCenter[:, 1],
                c=np.array(df["sigma"][df["SM"] == spec]) * n,
                vmin=self.config.vmin2,
                vmax=self.config.vmax2,
                s=5.0,
                alpha=1.0,
                label=f"{n}sigma",
                rasterized=True,
            )
            self._set_pfi_axes_decorations(ax, f"{n}sigma")

        self._attach_colorbar(ax, sc)

    def _make_plot_quartz_ratio_by_position_median(self, ax: matplotlib.axes.Axes) -> None:
        """Plot PFI image of quartz ratios (median flux ratio per fiber).

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        """
        for spec in self.spectrographs:
            pfsArmRatio = self._get_pfsArmRatio(spec)
            ratio = pfsArmRatio.flux_over_norm_ratio
            pfsconfig = pfsArmRatio.pfsConfig

            # Plot median
            median_array = np.array([np.nanmedian(ratio[i_fiber]) for i_fiber in range(len(ratio))])
            sc = ax.scatter(
                pfsconfig.pfiCenter[:, 0],
                pfsconfig.pfiCenter[:, 1],
                c=median_array,
                vmin=self.config.vmin,
                vmax=self.config.vmax,
                s=5.0,
                alpha=1.0,
                label="median per fiber",
                rasterized=True,
            )
            self._set_pfi_axes_decorations(ax, "median per fiber")

        self._attach_colorbar(ax, sc)

    def _make_plot_quartz_ratio_by_position_at_pixel(
        self, ax: matplotlib.axes.Axes, pixel_index: int
    ) -> None:
        """Plot PFI image of quartz ratios (specific wavelength).

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        pixel_index : `int`
            Index in the wavelength array.
        """
        for spec in self.spectrographs:
            pfsArmRatio = self._get_pfsArmRatio(spec)
            ratio = pfsArmRatio.flux_over_norm_ratio
            pfsconfig = pfsArmRatio.pfsConfig
            pfsArm = pfsArmRatio.pfsArm

            ratio_lam = np.array([ratio[i_fiber][pixel_index] for i_fiber in range(len(ratio))])
            sc = ax.scatter(
                pfsconfig.pfiCenter[:, 0],
                pfsconfig.pfiCenter[:, 1],
                c=ratio_lam,
                vmin=self.config.vmin,
                vmax=self.config.vmax,
                s=5.0,
                alpha=1.0,
                rasterized=True,
            )
            lam_point = np.round(pfsArm.wavelength[0][pixel_index], 3)
            self._set_pfi_axes_decorations(ax, f"at {lam_point} [nm]")

        self._attach_colorbar(ax, sc)

    def _make_plot_flux_over_norm_by_position(self, ax: matplotlib.axes.Axes) -> None:
        """Plot pfsArm.flux/pfsArm.norm of the target quartz (median per fiber).

        The colour range is the median plus and minus 2.5 robust RMS, as
        ``PfsFiberNorms.plot`` drew it for ``fiberNorms``.

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        """
        fluxOverNorm = self._get_flux_over_norm()
        pfsConfig = self.pfsConfig.select(fiberId=fluxOverNorm.fiberId)
        indices = np.argsort(pfsConfig.fiberId)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r"All-NaN (slice|axis) encountered")
            values = np.nanmedian(fluxOverNorm.values, axis=1)
        good = np.isfinite(values)
        median = np.median(values[good])
        rms = robustRms(values[good])
        n_sigma = 2.5
        sc = ax.scatter(
            pfsConfig.pfiCenter[indices, 0],
            pfsConfig.pfiCenter[indices, 1],
            c=values,
            cmap="coolwarm",
            vmin=max(median - n_sigma * rms, np.nanmin(values)),
            vmax=min(median + n_sigma * rms, np.nanmax(values)),
            s=10,
            rasterized=True,
        )
        ax.set_aspect("equal")
        colorbar = self._attach_colorbar(ax, sc)
        if colorbar is not None:
            # The range is narrow around ~1: an offset ("+1.01") would sit on the title.
            colorbar.formatter.set_useOffset(False)
            colorbar.update_ticks()

        ax.set_title("median per fiber", fontsize=self.config.fontsize)
        ax.set_xlabel("X(PFI) [mm]", fontsize=self.config.fontsize)
        ax.set_ylabel("Y(PFI) [mm]", fontsize=self.config.fontsize)

    def _make_plot_flux_over_norm_by_wavelength(self, ax: matplotlib.axes.Axes) -> None:
        """Plot pfsArm.flux/pfsArm.norm of the target quartz (2D spectrum).

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        """
        # [3] 2D image of flux/norm
        fluxOverNorm = self._get_flux_over_norm()

        values = np.nanmedian(fluxOverNorm.values, axis=1)
        good = np.isfinite(values)
        median = np.median(values[good])
        lower = median - 2.5 * np.std(values)
        upper = median + 2.5 * np.std(values)
        fib_norm = np.array(
            [
                np.full_like(fluxOverNorm.wavelength[np.where(fluxOverNorm.fiberId == f)[0][0]], f)
                for f in fluxOverNorm.fiberId
            ]
        )
        sc = ax.scatter(
            fluxOverNorm.wavelength,
            fib_norm,
            c=fluxOverNorm.values,
            vmin=lower,
            vmax=upper,
            s=10,
            cmap="coolwarm",
            rasterized=True,
        )
        divider = make_axes_locatable(ax)  # AxesDivider related to ax
        cax = divider.append_axes("right", size="5%", pad=0.1)  # create new axes

        ax.set_ylabel("fiber index", fontsize=self.config.fontsize_small)
        ax.set_xlabel("wavelength", fontsize=self.config.fontsize_small)
        ax.set_title("2D spectrum", fontsize=self.config.fontsize)

        fig = ax.figure
        if fig is not None:
            fig.colorbar(sc, cax=cax)

    def _make_plot_1d_spectra(self, ax: matplotlib.axes.Axes, df_row: pd.Series) -> None:
        """Plot a normalized spectra.

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        df_row : `pd.Series`
            A row of an data frame. The following fields must exist:

            - fiberId : `int`
                Fiber ID.
            - mtp_A : `str`
                MTP ID on Spectrograph System
            - SM : `SpectrographId` | `Literal` [0]
                Spectrograph name. (Invalid if zero)
            - sigma : `float`
                Per-fiber standard deviation with respect to wavelength.
        """
        spec = df_row["SM"]

        pfsArmRatio = self._get_pfsArmRatio(spec)
        pfsArm = pfsArmRatio.pfsArm

        ratio = pfsArmRatio.flux_over_norm_ratio
        ratio_mf = pfsArmRatio.filtered_flux_over_norm_ratio

        fib = df_row["fiberId"]
        inx = np.where(pfsArm.fiberId == fib)[0]
        n_sigma = 2

        xdata = pfsArm.wavelength[inx]
        ydata = ratio[inx]
        ax.scatter(xdata, ydata, color="royalblue", s=10, label=f"{fib}", rasterized=True)

        xdata_m = pfsArm.wavelength[inx]
        ydata_m = ratio_mf[inx]
        std = np.nanstd(ydata_m)
        ax.scatter(xdata_m, ydata_m, color="limegreen", s=10, label=f"{fib}(mf)", rasterized=True)

        ax.text(
            0.02,
            0.03,
            f"median ={np.nanmedian(ydata):.4f}\n"
            rf"$\sigma$ ={df_row['sigma']:.4f}",
            transform=ax.transAxes,
            fontsize=self.config.fontsize_small,
            bbox={"facecolor": "yellow", "alpha": 1.0},
        )
        ax.axhline(
            y=np.nanmedian(ydata_m) + n_sigma * df_row["sigma"],
            color="tomato",
            linestyle="dashed",
        )
        ax.axhline(
            y=np.nanmedian(ydata_m) - n_sigma * df_row["sigma"],
            color="tomato",
            linestyle="dashed",
        )

        ax.set(xlabel="wavelength [nm]", ylabel="Normalized Flux Ratio")

        ax.set_ylim(
            ymin=np.nanmedian(ydata_m) - (n_sigma + 6) * std,
            ymax=np.nanmedian(ydata_m) + (n_sigma + 6) * std,
        )
        ax.legend(loc="upper left", fontsize=self.config.fontsize_x_small)
        ax.grid(axis="y", which="both", linestyle="--", linewidth=0.5)

        ax.set_title(f"{df_row['mtp_A']}", fontsize=self.config.fontsize)

    def _make_plot_example_flux_over_norm(
        self, ax: matplotlib.axes.Axes, df: pd.DataFrame, fiber_id: int
    ) -> None:
        """Plot pfsArm.flux/pfsArm.norm of the target quartz for a fiber.

        Parameters
        ----------
        ax : `matplotlib.axes.Axes`
            Axes.
        df : `pd.DataFrame`
            Data frame. The following columns must exist:

            - fiberId : `int`
                Fiber ID.
            - mtp_A : `str`
                MTP ID on Spectrograph System
        fiber_id : `int`
            Fiber ID.
        """
        fluxOverNorm = self._get_flux_over_norm()

        inx_nrm = np.where(fluxOverNorm.fiberId == fiber_id)[0]
        ax.scatter(
            fluxOverNorm.wavelength[inx_nrm],
            fluxOverNorm.values[inx_nrm],
            color="navy",
            s=10,
            label=f"{fiber_id}",
            rasterized=True,
        )

        xdata_m = fluxOverNorm.wavelength[inx_nrm]
        xdata_m = xdata_m[~np.isnan(fluxOverNorm.values[inx_nrm])]
        ydata_m = medfilt(
            fluxOverNorm.values[inx_nrm][~np.isnan(fluxOverNorm.values[inx_nrm])], kernel_size=15
        )

        std = np.nanstd(ydata_m)
        ax.scatter(xdata_m, ydata_m, color="limegreen", s=10, label=f"{fiber_id}(mf)", rasterized=True)

        ax.text(
            0.02,
            0.03,
            f"median ={np.nanmedian(fluxOverNorm.values[inx_nrm]):.4f}\n"
            rf"$\sigma$ ={std:.4f}",
            transform=ax.transAxes,
            fontsize=self.config.fontsize_small,
            bbox={"facecolor": "yellow", "alpha": 1.0},
        )

        n_sigma = 2

        ax.axhline(y=np.nanmedian(ydata_m) + n_sigma * std, color="red", linestyle="dashed")
        ax.axhline(y=np.nanmedian(ydata_m) - n_sigma * std, color="red", linestyle="dashed")

        ax.set(xlabel="wavelength [nm]", ylabel="normalized flux")
        ax.set_ylim(
            ymin=np.nanmedian(ydata_m) - (n_sigma + 2) * std,
            ymax=np.nanmedian(ydata_m) + (n_sigma + 2) * std,
        )
        ax.legend(loc="upper left", fontsize=self.config.fontsize_x_small)
        ax.grid(axis="y", which="both", linestyle="--", linewidth=0.5)

        ax.set_title(
            f"{df['mtp_A'][df['fiberId'] == fiber_id].to_string(index=False)}",
            fontsize=self.config.fontsize,
        )


class PfsArmRatio:
    """Ratio of a pfsArm to another pfsArm.

    Without a reference, the "ratio" is the pfsArm alone: ``ratio`` is
    ``pfsArm.flux`` and ``flux_over_norm_ratio`` is ``pfsArm.flux/pfsArm.norm``,
    normalized all the same.

    Parameters
    ----------
    refArm : `PfsArm` | `None`
        Reference, or denominator. `None` if there is no reference.
    pfsArm : `PfsArm`
        Numerator.
    pfsConfig : `PfsConfig`
        Top-end fiber configuration.
    wavelength_range : `tuple` [`float`, `float`]
        Wavelength range to use.
    normalize : `bool`
        Whether to normalize each ratio at all. If False, ``ratio``,
        ``flux_over_norm_ratio`` and ``filtered_flux_over_norm_ratio`` are the naive
        ratios, which need not sit near 1. Overrides the two arguments below.
    normalize_over_fiber : `bool`
        When normalizing, divide by the median over the fibers, taken at each
        wavelength.
    normalize_over_wavelength : `bool`
        When normalizing, divide by the median over the wavelengths, taken for
        each fiber.

    Attributes
    ----------
    refArm : `PfsArm` | `None`
        Reference pfsArm (denominator), or `None` if there is none.
        Only those fibers present in ``pfsConfig`` are retained.
    pfsArm : `PfsArm`
        pfsArm (numerator).
        Only those fibers present in ``pfsConfig`` are retained.
    pfsConfig : `PfsConfig`
        Top-end fiber configuration.
        Only those fibers belonging to the same spectrograph as that of
        ``pfsArm`` are retained.
    """

    def __init__(
        self,
        refArm: PfsArm | None,
        pfsArm: PfsArm,
        pfsConfig: PfsConfig,
        wavelength_range: tuple[float, float],
        normalize: bool = True,
        normalize_over_fiber: bool = True,
        normalize_over_wavelength: bool = True,
    ) -> None:
        pfsConfig = pfsConfig.select(targetType=~TargetType.ENGINEERING)
        pfsConfig = pfsConfig.select(fiberStatus=FiberStatus.GOOD)
        pfsConfig = pfsConfig.select(spectrograph=pfsArm.identity.spectrograph)

        if refArm is not None:
            refArm = refArm[np.isin(refArm.fiberId, pfsConfig.fiberId)]
        pfsArm = pfsArm[np.isin(pfsArm.fiberId, pfsConfig.fiberId)]

        wmin, wmax = wavelength_range

        self.pfsConfig = pfsConfig
        self.refArm = refArm
        self.pfsArm = pfsArm
        self._wmin = wmin
        self._wmax = wmax
        self._normalize = normalize
        self._normalize_over_fiber = normalize_over_fiber
        self._normalize_over_wavelength = normalize_over_wavelength

    @functools.cached_property
    @ignore_numpy_warnings
    def ratio(self) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        """Ratio of a pfsArm to another pfsArm.

        The return value is not a naive ratio but is:

            naive[fiber][lam] * mean(naive)
                / (mean_over_fiber(naive)[lam] * mean_over_lam(naive)[fiber])

        for every fiber and lam; where

            naive[fiber][lam]
                = pfsArm.flux[fiber][lam] / refArm.flux[fiber][lam]
                  (pfsArm.flux[fiber][lam] alone if there is no reference).

        If the ``normalize`` argument of the constructor was False, the naive
        ratio is returned as it is.

        Returns
        -------
        ratio : `np.ndarray` [`tuple` [`int`, `int`], `np.dtype` [`np.floating`]]
            Normalized flux ratio. Shape (``num_fibers``, ``num_wavelengths``).
        """
        return self._normalize_if_enabled(self._naive_ratio)

    @functools.cached_property
    @ignore_numpy_warnings
    def flux_over_norm_ratio(self) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        """Ratio of a pfsArm to another pfsArm, each divided by norm.

        The return value is not a naive ratio but is:

            naive[fiber][lam] * mean(naive)
                / (mean_over_fiber(naive)[lam] * mean_over_lam(naive)[fiber])

        for every fiber and lam; where

            naive[fiber][lam]
                = (pfsArm.flux[fiber][lam] / norm)
                    / (refArm.flux[fiber][lam] / norm)
                  (pfsArm.flux[fiber][lam] / norm alone if there is no reference).

        If the ``normalize`` argument of the constructor was False, the naive
        ratio is returned as it is.

        Returns
        -------
        flux_over_norm_ratio : `np.ndarray` [`tuple` [`int`, `int`], `np.dtype` [`np.floating`]]
            Normalized ratio of (flux / norm).
            Shape (``num_fibers``, ``num_wavelengths``).
        """
        return self._normalize_if_enabled(self._naive_flux_over_norm_ratio)

    @functools.cached_property
    @ignore_numpy_warnings
    def filtered_flux_over_norm_ratio(self) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        """Ratio of a pfsArm to another pfsArm, each divided by norm.

        A median filter is applied.

        The return value is not a naive ratio but is:

            naive[fiber][lam] * mean(naive)
                / (mean_over_fiber(naive)[lam] * mean_over_lam(naive)[fiber])

        for every fiber and lam; where

            naive[fiber][lam]
                = (pfsArm.flux[fiber][lam] / norm)
                    / (refArm.flux[fiber][lam] / norm),

        with median filter applied.

        If the ``normalize`` argument of the constructor was False, the naive
        ratio is returned with only the median filter applied.

        Returns
        -------
        filtered_flux_over_norm_ratio : `np.ndarray` [`tuple` [`int`, `int`], `np.dtype` [`np.floating`]]
            Normalized ratio of (flux / norm), filtered.
            Shape (``num_fibers``, ``num_wavelengths``).
        """
        ratio = medfilt(self._naive_flux_over_norm_ratio, kernel_size=(1, 15))
        return self._normalize_if_enabled(ratio)

    @functools.cached_property
    @ignore_numpy_warnings
    def _naive_ratio(self) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        """Naive ratio of a pfsArm to another pfsArm.

        Returns
        -------
        ratio : `np.ndarray` [`tuple` [`int`, `int`], `np.dtype` [`np.floating`]]
            Flux ratio.
            Shape (``num_fibers``, ``num_wavelengths``).
        """
        ratio = self.pfsArm.flux if self.refArm is None else self.pfsArm.flux / self.refArm.flux
        # discard around the edge of wavelength (noisy)
        ratio = np.where(
            (self._wmin <= self.pfsArm.wavelength) & (self.pfsArm.wavelength <= self._wmax), ratio, np.nan
        )
        ratio = np.where(np.isinf(ratio), np.nan, ratio)
        return ratio

    @functools.cached_property
    @ignore_numpy_warnings
    def _naive_flux_over_norm_ratio(self) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        """Naive ratio of a pfsArm to another pfsArm, each divided by norm.

        Returns
        -------
        flux_over_norm_ratio : `np.ndarray` [`tuple` [`int`, `int`], `np.dtype` [`np.floating`]]
            Ratio of (flux / norm).
            Shape (``num_fibers``, ``num_wavelengths``).
        """
        ratio = self.pfsArm.flux / self.pfsArm.norm
        if self.refArm is not None:
            ratio = ratio / (self.refArm.flux / self.refArm.norm)
        # discard around the edge of wavelength (noisy)
        ratio = np.where(
            (self._wmin <= self.pfsArm.wavelength) & (self.pfsArm.wavelength <= self._wmax), ratio, np.nan
        )
        ratio = np.where(np.isinf(ratio), np.nan, ratio)
        return ratio

    def _normalize_if_enabled(
        self, arr: np.ndarray[tuple[int, int], np.dtype[np.floating]]
    ) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        """Normalize ``arr``, unless normalization is turned off.

        Parameters
        ----------
        arr : `np.ndarray` [`tuple` [`int`, `int`], `np.dtype` [`np.floating`]]
            2D array.

        Returns
        -------
        arr : `np.ndarray` [`tuple` [`int`, `int`], `np.dtype` [`np.floating`]]
            ``_normalize_2d_array(arr)``, or ``arr`` itself if the ``normalize``
            argument of the constructor was False.
        """
        if not self._normalize:
            return arr
        return self._normalize_2d_array(arr, self._normalize_over_fiber, self._normalize_over_wavelength)

    @staticmethod
    @ignore_numpy_warnings
    def _normalize_2d_array(
        arr: np.ndarray[tuple[int, int], np.dtype[np.floating]],
        over_fiber: bool = True,
        over_wavelength: bool = True,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        """Normalize 2D array ``arr``.

        With both directions enabled:

            arr'[i][j] = arr[i][j] * mean(arr)
                            / (mean_over_i(arr)[j] * mean_over_j(arr)[i])

        With one direction only, ``arr`` is divided by that direction's mean
        alone. Both means are taken from ``arr`` itself, so the two divisions
        are one simultaneous correction rather than a sequence -- dividing by
        one and then taking the other direction's mean of the result would give
        a different answer, and would depend on the order.

        The mean over all of ``arr`` appears only when both directions are on:
        each of the two means carries the overall level, so without it that
        level would be divided out twice.

        Means are computed robustly.

        Parameters
        ----------
        arr : `np.ndarray` [`tuple` [`int`, `int`], `np.dtype` [`np.floating`]]
            2D array.
        over_fiber : `bool`
            Divide by the mean over the fibers, taken at each wavelength.
        over_wavelength : `bool`
            Divide by the mean over the wavelengths, taken for each fiber.

        Returns
        -------
        normalized_arr : `np.ndarray` [`tuple` [`int`, `int`], `np.dtype` [`np.floating`]]
            Normalized 2D array. ``arr`` itself if both directions are off.
        """
        divisor = None

        if over_fiber:
            divisor = np.nanmedian(arr, axis=0, keepdims=True)

        if over_wavelength:
            mean_over_j = np.nanmedian(arr, axis=1, keepdims=True)
            if over_fiber:
                mean_over_j = mean_over_j / np.nanmedian(arr, keepdims=True)
            divisor = mean_over_j if divisor is None else divisor * mean_over_j

        if divisor is None:
            return arr

        return arr / divisor


def utc2hst(utc_str: str) -> str:
    """Convert UTC to HST.

    Parameters
    ----------
    utc_str : `str`
        UTC in ISO format.

    Returns
    -------
    hst : `str`
        HST in ISO format (``YYYY-mm-ddTHH:MM:SS.S``)
    """
    # ISO to datetime
    utc_dt = datetime.datetime.fromisoformat(utc_str.replace("Z", "+00:00"))

    # set time zone
    utc_dt = pytz.utc.localize(utc_dt) if utc_dt.tzinfo is None else utc_dt

    # convert to the hst time zone (UTC-10:00)
    hst_tz = pytz.timezone("US/Hawaii")
    hst_dt = utc_dt.astimezone(hst_tz)

    hst_formatted = hst_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
    hst_formatted = hst_formatted[:-5]

    return hst_formatted


if __name__ == "__main__":
    sys.exit(main())
