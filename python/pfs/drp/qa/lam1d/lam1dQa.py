"""Redshift and stellar velocity QA of LAM1D (1D redshift pipeline) outputs.

Runs two QAs in one pass over a LAM1D output directory:

- Redshift QA (GALAXY, QSO): LAM1D redshifts against a reference spec-z catalog.
- Stellar velocity QA (STAR): LAM1D radial velocities against a reference RV catalog.

Inputs
------
- ``--lam1d-run-dir``: a LAM1D output directory, ``{lam1d_root}/{run_name}/{rerun}/{output_dir}``,
  holding one ``{catId}_{objGroup}/data/pfsCoZcandidates-*.fits`` per coadd.
- ``--drp2d-dir``, ``--collections``, ``--combination``: the Butler repository, collection and
  ``pfsCoadd`` combination of the matching 2D coadds, read for the spectra of unmatched objects.
- The spec-z and RV catalog paths, and the match limits, set in Step 1 below. They normally stay
  the same between runs so that results are comparable.

From each FITS file the TARGET, CLASSIFICATION, WARNINGS and ERRORS tables are joined with the
best GALAXY, QSO and STAR candidate of each object, the one with the lowest ``cRank``. Sky fibres
(``targetType`` 2) are removed. Objects are matched to the catalogs on the sky within 1 arcsec.

Outputs
-------
Written to ``--qa-output-dir`` and named ``{run_tag}_...``, where ``run_tag`` joins the last three
folders of ``--lam1d-run-dir``:

- ``_all_lam1d.csv``: every LAM1D object.
- ``_galqso_catalog_matched.csv``, ``_galqso_redshift_qa.pdf``: objects matched to the spec-z
  catalog; LAM1D against catalog redshift and Δz against r-band magnitude, for objects whose
  catalog type agrees with the LAM1D class.
- ``_galqso_unmatched_spectra.pdf``: spectra of representative redshift mismatches, chosen by
  KMeans clustering.
- ``_star_catalog_matched.csv``, ``_star_velocity_qa.pdf``: objects matched to the RV catalog;
  LAM1D against catalog velocity and Δv against r-band magnitude, for LAM1D stars with a
  catalog RV error within ``cat_rv_err_max``.

Summary statistics are printed as it runs. It needs the LSST/PFS stack for the Butler and
``pfs.datamodel``, and checks the LAM1D directory, Butler repository, collection and combination
before reading anything. Run it as a script, e.g.
``python python/pfs/drp/qa/lam1d/lam1dQa.py --lam1d-run-dir ... --qa-output-dir .``.
"""

import argparse
import glob
import os
import re
import sys

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from lsst.daf.butler import Butler
from matplotlib.backends.backend_pdf import PdfPages
from scipy import ndimage
from sklearn.cluster import KMeans

from pfs.datamodel import PfsCoZCandidates

sys.stdout.reconfigure(line_buffering=True)  # progress reaches the log immediately under nohup

# --- Step 1: User-defined parameters ---
parser = argparse.ArgumentParser(
    description="Redshift (GALAXY/QSO) and stellar velocity (STAR) QA for LAM1D outputs."
)
parser.add_argument(
    "--lam1d-run-dir",
    default="/lfs_pfs/Subaru/PFS/1d/lam1d/run29/20261102/brn_400_960_stellar_output",
    help="LAM1D output directory, {lam1d_root}/{run_name}/{rerun}/{output_dir} (default: %(default)s)",
)
parser.add_argument(
    "--drp2d-dir",
    default="/lfs_pfs/Subaru/PFS/data/datastore_20260226",
    help="Butler repository for the corresponding 2D DRP data (default: %(default)s)",
)
parser.add_argument(
    "--collections",
    default="PFS/science/run29/coadd.20261102",
    help="Butler collection holding the coadds (default: %(default)s)",
)
parser.add_argument(
    "--combination",
    default="brn_run29",
    help="pfsCoadd combination, e.g. brn_run29, bmn_run29 (default: %(default)s)",
)
parser.add_argument(
    "--qa-output-dir",
    default=".",
    help="directory where all QA outputs are saved, created if missing (default: current directory)",
)
args = parser.parse_args()

lam1d_run_dir = os.path.normpath(
    args.lam1d_run_dir
)  # LAM1D output directory containing the {catid}_{obj_group} folders
drp2d_dir = args.drp2d_dir  # Butler repository location for corresponding 2D data (2D DRP datastore)
collections = args.collections  # Butler collection holding the coadds
combination = args.combination  # pfsCoadd combination
qa_output_dir = args.qa_output_dir  # directory where all QA outputs are saved
specz_catalog_path = (
    "/home/sali/1dval/catalog/catalog_specz_master.csv"  # reference spec-z catalog (GALAXY/QSO)
)
rv_catalog_path = (
    "/home/sali/1dval/catalog/catalog_rv_master_v1.csv"  # stellar RV catalog from 02_merge_catalog_rv.py
)
matching_threshold_arcsec = 1.0  # max separation for catalog cross-matching (arcsec)
z_limit_gal = 0.01  # max |z_lam1d - z_catalog| for GALAXY redshift match
z_limit_qso = 0.02  # max |z_lam1d - z_catalog| for QSO redshift match
v_limit = 15.0  # km/s; max |v_lam1d - v_catalog| for STAR velocity match
cat_rv_err_max = 5.0  # km/s; stars with a larger catalog RV error are left out of the velocity QA
sky_target_type = 2  # targetType of sky fibres (removed from everything)

# --- Step 2: Derived parameters ---
if not os.path.isdir(lam1d_run_dir):
    raise SystemExit(f"LAM1D output directory not found: {lam1d_run_dir}")
run_dir = lam1d_run_dir
run_tag = "_".join(run_dir.split(os.sep)[-3:])  # {run_name}_{rerun}_{output_dir}
repo = drp2d_dir
print(
    f"LAM1D directory: {run_dir}\n"
    f"Butler repo:     {repo}\n"
    f"Collections:     {collections}\n"
    f"Combination:     {combination}\n"
    f"QA output dir:   {os.path.abspath(qa_output_dir)}\n"
    f"Run tag:         {run_tag}\n"
)
os.makedirs(qa_output_dir, exist_ok=True)
lam1d_csv = os.path.join(qa_output_dir, f"{run_tag}_all_lam1d.csv")
galqso_matched_csv = os.path.join(qa_output_dir, f"{run_tag}_galqso_catalog_matched.csv")
galqso_qa_pdf = os.path.join(qa_output_dir, f"{run_tag}_galqso_redshift_qa.pdf")
galqso_spectra_pdf = os.path.join(qa_output_dir, f"{run_tag}_galqso_unmatched_spectra.pdf")
star_matched_csv = os.path.join(qa_output_dir, f"{run_tag}_star_catalog_matched.csv")
star_qa_pdf = os.path.join(qa_output_dir, f"{run_tag}_star_velocity_qa.pdf")
N_UNMATCHED_SPECTRA = 10
MEDIAN_FILTER_SIZE = 1
DPI = 300
RASTER_ZORDER = 100  # above every artist, so points, lines, guides, and text are bitmaps
PLOT_PERCENTILES = (0.1, 99.9)  # star plot axis ranges span these percentiles of the plotted values
class_config = [
    ("GALAXY", "redshift_gal", z_limit_gal),
    ("QSO", "redshift_qso", z_limit_qso),
]
RV_CAT_COLS = [
    "source",
    "id",
    "gaia_source_id",
    "ra",
    "dec",
    "rv",
    "rv_err",
    "rv_std",
    "n_obs",
    "n_surveys",
    "mag_g",
    "mag_r",
    "mag_z",
    "mag_system",
]


def rasterize_figure(fig=None):
    """Rasterize every artist on the figure into the PDF bitmap."""
    fig = fig or plt.gcf()
    for ax in fig.axes:
        ax.set_rasterization_zorder(RASTER_ZORDER)
    for artist in (*fig.texts, *fig.legends):
        artist.set_rasterized(True)


# --- Step 3: Validate Butler repo, collections and combination ---
print("Validating Butler repo, collections and combination...")
try:
    butler = Butler(repo, collections=collections)
    _test = list(butler.registry.queryCollections(collections))
    if not _test:
        raise ValueError(f"Collections '{collections}' not found in repo '{repo}'")
    _refs = butler.registry.queryDatasets(
        "pfsCoadd", collections=collections, dataId={"instrument": "PFS", "combination": combination}
    )
    if next(iter(_refs), None) is None:
        raise ValueError(f"No pfsCoadd with combination '{combination}' in collections '{collections}'")
    print("Butler validation passed: repo, collections and combination are accessible.\n")
    del _test, _refs
except Exception as e:
    raise SystemExit(f"\nButler validation FAILED — stopping execution.\nReason: {e}") from e


# --- Step 4: Endian-safe FITS HDU to DataFrame conversion ---
def fits_to_df(hdu_data):
    def fix_endian(arr):
        if arr.dtype.byteorder == ">":
            return arr.byteswap().view(arr.dtype.newbyteorder("<"))
        return arr

    return pd.DataFrame({name: fix_endian(hdu_data[name]) for name in hdu_data.names})


# --- Step 5: Get all subdirectories ---
all_dirs = sorted(glob.glob(os.path.join(run_dir, "*_*")))
catids = sorted({m.group(1) for d in all_dirs for m in [re.search(r"^(\d+)_\d+$", os.path.basename(d))] if m})
print(f"Found {len(catids)} catids: {catids}")


# --- Step 6: Process all catids ---
all_final_dfs = []

for catid in catids:
    base_dirs = sorted(
        glob.glob(os.path.join(run_dir, f"{catid}_*")),
        key=lambda x: int(re.search(rf"{catid}_(\d+)", os.path.basename(x)).group(1)),
    )
    print(f"\nProcessing catid {catid}, found {len(base_dirs)} directories (in ascending order)")

    for base_dir in base_dirs:
        fits_files = sorted(glob.glob(os.path.join(base_dir, "data", "pfsCoZcandidates-*.fits")))
        if not fits_files:
            print(f"No FITS files found in {base_dir}")
            continue

        file_path = fits_files[0]
        print(f"  Reading {file_path}")

        with fits.open(file_path) as hdul:
            target_df = fits_to_df(hdul["TARGET"].data)
            classification_df = fits_to_df(hdul["CLASSIFICATION"].data)
            warnings_df = fits_to_df(hdul["WARNINGS"].data)
            errors_df = fits_to_df(hdul["ERRORS"].data)
            galaxy_df = fits_to_df(hdul["GALAXY_CANDIDATES"].data)
            qso_df = fits_to_df(hdul["QSO_CANDIDATES"].data)
            star_df = fits_to_df(hdul["STAR_CANDIDATES"].data)

        galaxy_df = galaxy_df.rename(
            columns={col: f"{col}_gal" for col in galaxy_df.columns if col != "targetId"}
        )
        qso_df = qso_df.rename(columns={col: f"{col}_qso" for col in qso_df.columns if col != "targetId"})
        star_df = star_df.rename(columns={col: f"{col}_star" for col in star_df.columns if col != "targetId"})

        target_cls_df = pd.merge(target_df, classification_df, on="targetId", how="inner")
        target_cls_df = pd.merge(target_cls_df, warnings_df, on="targetId", how="inner")
        target_cls_df = pd.merge(target_cls_df, errors_df, on="targetId", how="inner")

        best_galaxy_df = galaxy_df.sort_values("cRank_gal", kind="stable").drop_duplicates("targetId")
        best_qso_df = qso_df.sort_values("cRank_qso", kind="stable").drop_duplicates("targetId")
        best_star_df = star_df.sort_values("cRank_star", kind="stable").drop_duplicates("targetId")

        final_df = target_cls_df
        final_df = pd.merge(final_df, best_galaxy_df, on="targetId", how="inner")
        final_df = pd.merge(final_df, best_qso_df, on="targetId", how="inner")
        final_df = pd.merge(final_df, best_star_df, on="targetId", how="inner")

        coadd_file = os.path.basename(base_dir.rstrip("/"))
        obj_group = int(re.search(rf"{catid}_(\d+)", coadd_file).group(1))
        final_df["coadd_file"] = coadd_file
        final_df["catid"] = catid
        final_df["obj_group"] = obj_group
        final_df["combination"] = combination

        all_final_dfs.append(final_df)


# --- Step 7: Combine, remove sky fibres, and export ---
if not all_final_dfs:
    raise SystemExit("No data combined, all directories empty or missing FITS files.")

df_lam1d = pd.concat(all_final_dfs, ignore_index=True)
df_lam1d["obj_count"] = df_lam1d.groupby("catid").cumcount() + 1
del all_final_dfs

n_lam_all = len(df_lam1d)
df_lam1d = df_lam1d[df_lam1d["targetType"] != sky_target_type].reset_index(drop=True)
df_lam1d.to_csv(lam1d_csv, index=False)

print(f"\n{run_tag}: {n_lam_all} objects, {len(df_lam1d)} after removing sky fibres, saved to {lam1d_csv}")
print("Counts:")
for class_name in ["GALAXY", "QSO", "STAR"]:
    print(f"{class_name}:", (df_lam1d["class"].str.upper() == class_name).sum())

coords_lam1d = SkyCoord(ra=df_lam1d["ra"].values * u.deg, dec=df_lam1d["dec"].values * u.deg)


# --- Step 8: Spec-z catalog matching (GALAXY/QSO) ---
print(f"\nLoading spec-z catalog from {specz_catalog_path}")
header = pd.read_csv(specz_catalog_path, nrows=0)
need = {"ra", "dec", "z", "spectype"}
if not need.issubset(header.columns):
    raise SystemExit(f"Spec-z catalog missing required columns: {sorted(need - set(header.columns))}")
dtype = {"id": str} if "id" in header.columns else None
df_specz = pd.read_csv(specz_catalog_path, dtype=dtype, low_memory=False)
print(f"  Spec-z catalog rows: {len(df_specz):,}")

coords_specz = SkyCoord(ra=df_specz["ra"].values * u.deg, dec=df_specz["dec"].values * u.deg)
idx, sep2d, _ = coords_lam1d.match_to_catalog_sky(coords_specz)
mask = sep2d < matching_threshold_arcsec * u.arcsec

df_lam1d_match = df_lam1d[mask].reset_index(drop=True)
df_specz_match = df_specz.iloc[idx[mask]].reset_index(drop=True)
del df_specz, coords_specz

df_matched = pd.concat([df_lam1d_match, df_specz_match], axis=1)
df_matched.to_csv(galqso_matched_csv, index=False)
print(f"Matched {len(df_matched)} objects with redshift catalog, saved to {galqso_matched_csv}")

for class_name, redshift_col, z_limit in class_config:
    df_class = df_matched[df_matched["class"].str.upper() == class_name]
    n_total = len(df_class)
    if n_total == 0:
        continue
    n_match = ((df_class[redshift_col] - df_class["z"]).abs() <= z_limit).sum()
    n_type = (df_class["spectype"].str.upper() == class_name).sum()
    print(
        f"Total {class_name} objects matched with catalog (within {matching_threshold_arcsec} arcsec): {n_total}"
    )
    print(
        f"{class_name} objects with catalog redshift match (±{z_limit} difference): {n_match} out of {n_total} ({n_match / n_total * 100:.2f}%)"
    )
    print(
        f"{class_name} objects with catalog classification match: {n_type} of {n_total} ({n_type / n_total * 100:.1f}%)"
    )


# --- Step 9: Redshift QA plots ---
def plot_comparison(df, class_name, redshift_col, z_limit, pdf):
    n_total = len(df)
    n_type = len(df[df["spectype"].str.upper() == class_name])
    pct_type = (n_type / n_total) * 100 if n_total > 0 else 0

    # Restrict to classification-matched objects for redshift plot and stats
    df_cls = df[df["spectype"].str.upper() == class_name]
    diff_cls = df_cls[redshift_col] - df_cls["z"]
    matched_cls = abs(diff_cls) <= z_limit
    n_cls = len(df_cls)
    n_match_cls = matched_cls.sum()
    pct_match_cls = (n_match_cls / n_cls) * 100 if n_cls > 0 else 0

    plt.scatter(
        df_cls["z"],
        df_cls[redshift_col],
        s=2,
        color="red",
        alpha=0.6,
        label=f"{class_name} Total No.={n_cls}",
    )
    plt.scatter(
        df_cls.loc[matched_cls.index[matched_cls], "z"],
        df_cls.loc[matched_cls.index[matched_cls], redshift_col],
        s=2,
        color="blue",
        alpha=0.6,
        label=(
            f"{class_name} Redshift Match\nNo.={n_match_cls} ({pct_match_cls:.1f}%)\n|\u0394z| \u2264 {z_limit}"
        ),
    )

    zmin = 0
    zmax = df_cls["z"].max()
    plt.plot([zmin, zmax], [zmin, zmax], "k--", lw=1)
    plt.plot([zmin, zmax], [zmin + z_limit, zmax + z_limit], "k:", lw=1)
    plt.plot([zmin, zmax], [zmin - z_limit, zmax - z_limit], "k:", lw=1)
    plt.xlim(left=0)
    plt.ylim(bottom=0)

    plt.text(
        0.05,
        0.95,
        f"{class_name} Classification Match = {pct_type:.1f}%",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        horizontalalignment="left",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    plt.xlabel("Catalog spec-z")
    plt.ylabel("LAM1D spec-z")
    plt.title(f"{class_name}: LAM1D vs Catalog Spectroscopic Redshift\n{run_tag}")
    plt.grid(True)
    plt.legend(loc="upper right")
    plt.tight_layout()
    rasterize_figure()
    pdf.savefig(dpi=DPI, bbox_inches="tight")
    plt.clf()


def plot_dz_vs_mag(df, class_name, redshift_col, z_limit, pdf):
    """Plot LAM1D-catalog Δz vs r-band magnitude with per-bin success rate at top."""
    df = df.copy()

    # Restrict to classification-matched objects (same as plot_comparison)
    df = df[df["spectype"].str.upper() == class_name]

    df["dz"] = pd.to_numeric(df[redshift_col], errors="coerce") - pd.to_numeric(df["z"], errors="coerce")
    df["mag_r"] = pd.to_numeric(df["mag_r"], errors="coerce")
    df["mag_err_r"] = pd.to_numeric(df["mag_err_r"], errors="coerce")

    # Overall stats — all class-matched objects with a valid Δz (before any mag cut)
    df_dz_valid = df.dropna(subset=["dz"])
    n_all = len(df_dz_valid)
    n_match_all = (df_dz_valid["dz"].abs() <= z_limit).sum()
    pct_all = (n_match_all / n_all * 100) if n_all > 0 else 0.0

    df = df.dropna(subset=["dz", "mag_r", "mag_err_r"])
    df = df[df["mag_err_r"] < 0.2]

    if df.empty:
        print(f"  No data with mag_r for {class_name}, skipping mag plot.")
        return

    matched = df["dz"].abs() <= z_limit

    # x-axis limits: actual data min/max, clamped to [10, 30]
    xlim_min = max(np.floor(df["mag_r"].min()), 10)
    xlim_max = min(np.ceil(df["mag_r"].max()), 30)

    # Bins: lump <15 and >25 into single edge bins, per-mag in between
    LUMP_LO, LUMP_HI = 15.0, 25.0
    mid_bins = np.arange(LUMP_LO, LUMP_HI + 1, 1.0)  # [15,16,...,25]
    # Full bin edges: xlim_min | 15 | 16 | ... | 25 | xlim_max
    bin_edges = np.concatenate([[xlim_min], mid_bins, [xlim_max]])
    bin_edges = np.unique(bin_edges)  # remove duplicates if xlim already at boundary

    _, ax = plt.subplots(figsize=(14, 7))

    unmatch_color = "red"
    match_color = "steelblue"

    ax.scatter(df.loc[~matched, "mag_r"], df.loc[~matched, "dz"], s=6, alpha=0.6, color=unmatch_color)
    ax.scatter(df.loc[matched, "mag_r"], df.loc[matched, "dz"], s=6, color=match_color, alpha=0.5)

    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.axhline(+z_limit, color="gray", linestyle=":", linewidth=1.0)
    ax.axhline(-z_limit, color="gray", linestyle=":", linewidth=1.0)

    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mid = (lo + hi) / 2.0
        in_bin = (df["mag_r"] >= lo) & (df["mag_r"] < hi)
        n_bin = in_bin.sum()
        n_match = (in_bin & matched).sum()
        rate = (n_match / n_bin * 100) if n_bin > 0 else np.nan

        ax.axvline(lo, color="gray", linestyle="--", linewidth=1.8, alpha=0.9)

        if n_bin > 0:
            label = f"Match={rate:.0f}%\n(N={n_bin})"
            ax.text(
                mid,
                1.02,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=7,
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "lightyellow",
                    "edgecolor": "gray",
                    "alpha": 0.8,
                },
            )

    ax.axvline(bin_edges[-1], color="gray", linestyle="--", linewidth=1.8, alpha=0.9)

    ax.set_xlabel("r-band magnitude (mag_r)")
    ax.set_ylabel("z_lam1d \u2212 z_catalog (\u0394z)")
    ax.set_title(f"{class_name}: \u0394z vs r-band magnitude  |  {run_tag}", pad=40)
    ax.set_xlim([xlim_min, xlim_max])

    y_abs_max = max(abs(df["dz"].quantile(0.01)), abs(df["dz"].quantile(0.99)), z_limit * 3)
    ax.set_ylim([-y_abs_max, y_abs_max])

    n_total = len(df)
    n_match_total = matched.sum()
    pct_mag = (n_match_total / n_total * 100) if n_total > 0 else 0.0

    # --- Bottom-right: combined summary + colour legend ---
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches

    unmatched_total = (~matched).sum()
    unmatch_dot = mlines.Line2D(
        [],
        [],
        color=unmatch_color,
        marker="o",
        linestyle="None",
        markersize=5,
        label=f"Unmatched: {unmatched_total:,}",
    )
    match_dot = mlines.Line2D(
        [],
        [],
        color=match_color,
        marker="o",
        linestyle="None",
        markersize=5,
        label=f"Matched (|\u0394z| \u2264 {z_limit}): {n_match_total:,}",
    )

    summary_text = (
        f"All objects (classification matched): {n_all:,}  |  Match: {pct_all:.1f}%\n"
        f"Objects with mag_r (mag_err_r<0.2): {n_total:,}  |  Match: {pct_mag:.1f}%"
    )
    blank = mpatches.Patch(color="none", label=summary_text)

    ax.legend(
        handles=[blank, unmatch_dot, match_dot],
        loc="lower left",
        fontsize=8,
        framealpha=0.9,
        handlelength=1.5,
    )
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    rasterize_figure()
    pdf.savefig(dpi=DPI, bbox_inches="tight")
    plt.clf()
    plt.close()
    print(f"  Saved {class_name} dz vs mag to {galqso_qa_pdf}")


with PdfPages(galqso_qa_pdf) as pdf_qa:
    plot_comparison(
        df_matched[df_matched["class"].str.upper() == "GALAXY"], "GALAXY", "redshift_gal", z_limit_gal, pdf_qa
    )
    plot_comparison(
        df_matched[df_matched["class"].str.upper() == "QSO"], "QSO", "redshift_qso", z_limit_qso, pdf_qa
    )
    plot_dz_vs_mag(
        df_matched[df_matched["class"].str.upper() == "GALAXY"], "GALAXY", "redshift_gal", z_limit_gal, pdf_qa
    )
    plot_dz_vs_mag(
        df_matched[df_matched["class"].str.upper() == "QSO"], "QSO", "redshift_qso", z_limit_qso, pdf_qa
    )
print(f"Saved redshift QA plots to {galqso_qa_pdf}")
print("\nPlotting spectra of unmatched GALAXY/QSO objects")


# --- Step 10: Spectrum plots for unmatched GALAXY/QSO objects ---
def plot_summary(df_all, df_selected, class_name, redshift_col, z_limit, pdf):
    df_class = df_all[df_all["class"].str.upper() == class_name]
    if df_class.empty:
        return

    diff = df_class[redshift_col] - df_class["z"]
    matched = abs(diff) <= z_limit
    df_matched_cls = df_class[matched]

    n_total = len(df_class)
    n_match = len(df_matched_cls)
    pct_match = (n_match / n_total) * 100 if n_total > 0 else 0
    n_type = len(df_class[df_class["spectype"].str.upper() == class_name])
    pct_type = (n_type / n_total) * 100 if n_total > 0 else 0

    df_highlight = df_class[df_class["objId"].isin(df_selected["objId"])]

    plt.figure(figsize=(8, 7))
    plt.scatter(
        df_class["z"],
        df_class[redshift_col],
        s=2,
        color="red",
        alpha=0.6,
        label=f"{class_name} Total No.={n_total}",
    )
    plt.scatter(
        df_matched_cls["z"],
        df_matched_cls[redshift_col],
        s=2,
        color="blue",
        alpha=0.6,
        label=f"Redshift Match No.={n_match} ({pct_match:.1f}%)\n|\u0394z| ≤ {z_limit}",
    )
    plt.scatter(
        df_highlight["z"],
        df_highlight[redshift_col],
        s=30,
        color="lime",
        edgecolors="black",
        linewidths=0.5,
        zorder=5,
        label=f"Selected for spectra (N={len(df_highlight)})",
    )

    zmin = 0
    zmax = df_class["z"].max()
    plt.plot([zmin, zmax], [zmin, zmax], "k--", lw=1)
    plt.plot([zmin, zmax], [zmin + z_limit, zmax + z_limit], "k:", lw=1)
    plt.plot([zmin, zmax], [zmin - z_limit, zmax - z_limit], "k:", lw=1)
    plt.xlim(left=0)
    plt.ylim(bottom=0)

    plt.text(
        0.05,
        0.95,
        f"{class_name} Classification Match = {pct_type:.1f}%",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        horizontalalignment="left",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    plt.xlabel("Catalog spec-z")
    plt.ylabel("LAM1D spec-z")
    plt.title(f"{class_name}: LAM1D vs Catalog Spectroscopic Redshift\n{run_tag}")
    plt.grid(True)
    plt.legend(loc="upper right")
    plt.tight_layout()
    rasterize_figure()
    pdf.savefig(dpi=DPI, bbox_inches="tight")
    plt.close()


def plot_spectrum(row, butler, class_name, redshift_col, pdf):
    cat_id = int(row["catid"])
    obj_group = int(row["obj_group"])
    objId = int(row["objId"])
    z_catalog = row["z"]
    z_catalog_err = row["zerr"]
    z_lam1d = row[redshift_col]
    z_lam1d_err = row[redshift_col.replace("redshift", "redshiftError")]
    proba_col = redshift_col.replace("redshift", "redshiftProba")
    z_lam1d_proba = row[proba_col]
    diff = z_lam1d - z_catalog

    print(f"Plotting cat_id={cat_id}, obj_group={obj_group}, objId={objId}")

    pfscoadd = butler.get(
        "pfsCoadd", combination=combination, cat_id=cat_id, instrument="PFS", obj_group=obj_group
    )
    pfsobject = pfscoadd[objId]

    base_dir = os.path.join(run_dir, f"{cat_id}_{obj_group}")
    fits_paths = glob.glob(os.path.join(base_dir, "data", "pfsCoZcandidates-*.fits"))
    if not fits_paths:
        print(f"  No FITS file found in {base_dir}, skipping.")
        return
    coZCands = PfsCoZCandidates.readFits(fits_paths[0])
    zCand = coZCands[objId]
    model = np.array(zCand.get_classified_model(), dtype=np.float64)

    lines = zCand.qso.lines if class_name.upper() == "QSO" else zCand.galaxy.lines
    if lines is not None:
        line_names = lines["lineName"].tolist()
        line_waves = lines["lineWave"].tolist()
        lines_df = (
            lines.to_pandas()
            if hasattr(lines, "to_pandas")
            else pd.DataFrame({c: lines[c] for c in lines.colnames})
        )
        lines_df["SNR"] = lines_df["lineFlux"] / lines_df["lineFluxError"].replace(0, np.nan)
        top4 = lines_df.nlargest(4, "SNR")
    else:
        line_names = []
        line_waves = []
        top4 = pd.DataFrame()

    pixels_bad = (pfsobject.mask & pfsobject.flags.get("BAD", "CR", "SAT", "NO_DATA")) != 0
    pixels_good = ~pixels_bad

    x_mask = (pfsobject.wavelength[pixels_good] >= 400) & (pfsobject.wavelength[pixels_good] <= 1300)
    flux_in_range = pfsobject.flux[pixels_good][x_mask].astype(np.float64)
    p2, p98 = np.nanpercentile(flux_in_range, [2, 98])
    span = p98 - p2
    ylim_lower = p2 - 0.05 * span
    ylim_upper = p98 + 0.15 * span

    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(
        2, 4, height_ratios=[2.5, 1], top=0.88, bottom=0.08, left=0.05, right=0.98, hspace=0.35, wspace=0.12
    )
    ax_main = fig.add_subplot(gs[0, :])

    ax_main.plot(
        pfsobject.wavelength[pixels_good],
        ndimage.median_filter(pfsobject.flux[pixels_good].astype(np.float64), size=MEDIAN_FILTER_SIZE),
        linewidth=0.5,
        color="black",
        label=f"PFSCoadd (MF={MEDIAN_FILTER_SIZE})",
        alpha=1.0,
    )
    ax_main.plot(
        pfsobject.wavelength,
        ndimage.median_filter(model, size=MEDIAN_FILTER_SIZE),
        linewidth=0.5,
        color="red",
        label=f"LAM1D model (\u0394z={diff:.4f})",
        alpha=0.7,
    )

    ax_main.set_xlim([400, 1300])
    ax_main.set_ylim([ylim_lower, ylim_upper])
    ax_main.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax_main.minorticks_on()

    x_lo, x_hi = ax_main.get_xlim()
    y_top = ax_main.get_ylim()[1]
    for lw, ln in zip(line_waves, line_names, strict=True):
        if not (x_lo <= lw <= x_hi):
            continue
        ax_main.axvline(x=lw, color="red", linestyle="--", alpha=0.3, linewidth=0.5)
        ax_main.text(
            lw,
            y_top * 0.95,
            ln,
            rotation=90,
            verticalalignment="top",
            horizontalalignment="right",
            fontsize=7,
            color="red",
            bbox={"boxstyle": "round,pad=0.1", "facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
        )

    ax_main.legend(loc="upper left", fancybox=True, framealpha=0.5)
    ax_main.set_xlabel("Wavelength [nm]")
    ax_main.set_ylabel("Flux [nJy]")
    ax_main.set_title(
        f"{class_name} | objId={objId}, obj_group={obj_group}, cat_id={cat_id}\n"
        f"{run_tag}\n"
        f"z_catalog={z_catalog:.4f} \u00b1 {z_catalog_err:.4f}, "
        f"z_lam1d={z_lam1d:.4f} \u00b1 {z_lam1d_err:.4f}, "
        f"z_proba_{class_name.lower()}={z_lam1d_proba:.4f}  \u0394z={diff:+.4f}"
    )

    for zi in range(4):
        ax = fig.add_subplot(gs[1, zi])
        if zi < len(top4):
            r = top4.iloc[zi]
            lw_ctr = r["lineWave"]
            hw = np.clip(round(r["lineSigma"] * 6), 3, 40)
            w_lo = lw_ctr - hw
            w_hi = lw_ctr + hw
            zmask = pixels_good & (pfsobject.wavelength >= w_lo) & (pfsobject.wavelength <= w_hi)
            zarm = (pfsobject.wavelength >= w_lo) & (pfsobject.wavelength <= w_hi)
            if zmask.sum() > 0:
                ax.plot(
                    pfsobject.wavelength[zmask],
                    ndimage.median_filter(pfsobject.flux[zmask].astype(np.float64), size=MEDIAN_FILTER_SIZE),
                    linewidth=0.8,
                    color="black",
                )
                ax.plot(
                    pfsobject.wavelength[zarm],
                    ndimage.median_filter(model[zarm], size=MEDIAN_FILTER_SIZE),
                    linewidth=0.8,
                    color="red",
                    alpha=0.7,
                )
                zp2, _ = np.nanpercentile(pfsobject.flux[zmask].astype(np.float64), [2, 98])
                z_top = max(
                    np.nanpercentile(pfsobject.flux[zmask].astype(np.float64), 99.5), np.nanmax(model[zarm])
                )
                zspan = z_top - zp2
                ax.set_ylim([zp2 - 0.1 * zspan, z_top + 0.2 * zspan])
            ax.axvline(x=lw_ctr, color="red", linestyle="--", alpha=0.5, linewidth=0.8)
            ax.set_xlim([w_lo, w_hi])
            ax.set_title(
                f"{r['lineName']}  SNR={r['SNR']:.1f}\nEW={r['lineEW']:.1f}\u00b1{r['lineEWError']:.1f}",
                fontsize=7,
            )
            ax.set_xlabel("Wavelength [nm]", fontsize=7)
            ax.tick_params(labelsize=7)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            ax.minorticks_on()
            if zi == 0:
                ax.set_ylabel("Flux [nJy]", fontsize=7)
        else:
            ax.set_visible(False)

    rasterize_figure()
    pdf.savefig(dpi=DPI, bbox_inches="tight")
    plt.close()


with PdfPages(galqso_spectra_pdf) as pdf:
    for class_name, redshift_col, z_limit in class_config:
        df_class_all = df_matched[df_matched["class"].str.upper() == class_name]
        df_unmatched = df_class_all[(df_class_all[redshift_col] - df_class_all["z"]).abs() > z_limit].copy()

        print(f"\nFound {len(df_unmatched)} unmatched {class_name} objects")

        if df_unmatched.empty:
            print(f"  No unmatched {class_name} objects, skipping.")
            continue

        if len(df_unmatched) <= N_UNMATCHED_SPECTRA:
            df_selected = df_unmatched
        else:
            coords = df_unmatched[["z", redshift_col]].to_numpy()
            kmeans = KMeans(n_clusters=N_UNMATCHED_SPECTRA, random_state=42, n_init=10).fit(coords)
            selected_indices = []
            for centroid in kmeans.cluster_centers_:
                distances = np.linalg.norm(coords - centroid, axis=1)
                selected_indices.append(df_unmatched.index[np.argmin(distances)])
            df_selected = df_unmatched.loc[selected_indices]

        plot_summary(df_matched, df_selected, class_name, redshift_col, z_limit, pdf)

        for _, row in df_selected.iterrows():
            plot_spectrum(row, butler, class_name, redshift_col, pdf)

print(f"Saved spectrum plots to {galqso_spectra_pdf}")
plt.close("all")


# --- Step 11: RV catalog matching (STAR) ---
# Stream the RV catalog, keeping only rows near a LAM1D object
print(f"\nStreaming RV catalog from {rv_catalog_path}")
pad = matching_threshold_arcsec / 3600.0
dec_lo, dec_hi = df_lam1d["dec"].min() - pad, df_lam1d["dec"].max() + pad
candidates = []
reader = pd.read_csv(
    rv_catalog_path,
    usecols=RV_CAT_COLS,
    chunksize=2_000_000,
    low_memory=False,
    dtype={"source": str, "id": str, "gaia_source_id": str, "mag_system": str},
)
for i, chunk in enumerate(reader):
    chunk = chunk[(chunk["dec"] >= dec_lo) & (chunk["dec"] <= dec_hi)]
    if len(chunk):
        coords = SkyCoord(ra=chunk["ra"].values * u.deg, dec=chunk["dec"].values * u.deg)
        _, sep2d, _ = coords.match_to_catalog_sky(coords_lam1d)
        candidates.append(chunk[sep2d < matching_threshold_arcsec * u.arcsec])
    if (i + 1) % 5 == 0:
        print(f"  read {(i + 1) * 2_000_000:,} RV catalog rows, {sum(map(len, candidates))} candidates")
df_rvcat = pd.concat(candidates, ignore_index=True)
print(f"{len(df_rvcat)} RV catalog stars within {matching_threshold_arcsec} arcsec of a LAM1D object")
if df_rvcat.empty:
    raise SystemExit("No RV catalog stars near the LAM1D objects.")

coords_rvcat = SkyCoord(ra=df_rvcat["ra"].values * u.deg, dec=df_rvcat["dec"].values * u.deg)
idx, sep2d, _ = coords_lam1d.match_to_catalog_sky(coords_rvcat)
mask = sep2d < matching_threshold_arcsec * u.arcsec
df_star_matched = pd.concat(
    [
        df_lam1d[mask].reset_index(drop=True),
        df_rvcat.iloc[idx[mask]].reset_index(drop=True).add_prefix("cat_"),
    ],
    axis=1,
)
df_star_matched["sep_arcsec"] = sep2d.arcsec[mask]
df_star_matched["dv"] = df_star_matched["velocity_star"] - df_star_matched["cat_rv"]
df_star_matched["dv_err"] = np.hypot(df_star_matched["velocityError_star"], df_star_matched["cat_rv_err"])
df_star_matched["pull"] = df_star_matched["dv"] / df_star_matched["dv_err"]
df_star_matched.to_csv(star_matched_csv, index=False)
print(f"Matched {len(df_star_matched)} LAM1D objects with the RV catalog, saved to {star_matched_csv}")

df_star_qa = df_star_matched[df_star_matched["cat_rv_err"] <= cat_rv_err_max].reset_index(drop=True)
stars = df_star_qa[df_star_qa["class"].str.upper() == "STAR"]
print(f"{len(df_star_qa)} with catalog RV error <= {cat_rv_err_max:g} km/s")
for class_name in ["STAR", "GALAXY", "QSO"]:
    n = (df_star_qa["class"].str.upper() == class_name).sum()
    print(f"  classified {class_name}: {n} ({100.0 * n / max(len(df_star_qa), 1):.1f}%)")


# --- Step 12: Stellar velocity QA plots ---
def nmad(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def star_velocity_stats(df):
    n = len(df)
    n_match = int((df["dv"].abs() <= v_limit).sum())
    return {
        "n": n,
        "n_match": n_match,
        "pct_match": 100.0 * n_match / n if n else 0.0,
        "median": df["dv"].median(),
        "nmad": nmad(df["dv"]),
    }


def star_new_page(title):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title(f"{title}\ncatalog RV error <= {cat_rv_err_max:g} km/s", fontsize=10)
    return fig, ax


def star_finish_page(fig, ax):
    ax.grid(True)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def star_text_box(ax, text):
    ax.text(
        0.05,
        0.95,
        text,
        transform=ax.transAxes,
        verticalalignment="top",
        horizontalalignment="left",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )


def star_axis_limits(*series):
    v = pd.concat(series).replace([np.inf, -np.inf], np.nan).dropna()
    lo, hi = np.percentile(v, PLOT_PERCENTILES)
    pad = 0.03 * (hi - lo)
    return lo - pad, hi + pad


def star_plot_comparison(df, pct_class):
    s = star_velocity_stats(df)
    ok = df["dv"].abs() <= v_limit
    fig, ax = star_new_page(f"{run_tag} | STAR: LAM1D vs Catalog Radial Velocity")
    ax.scatter(df["cat_rv"], df["velocity_star"], s=2, color="red", alpha=0.6, label=f"Total N={s['n']}")
    ax.scatter(
        df.loc[ok, "cat_rv"],
        df.loc[ok, "velocity_star"],
        s=2,
        color="blue",
        alpha=0.6,
        label=f"Velocity Match (|dv| <= {v_limit:g} km/s)\nN={s['n_match']} ({s['pct_match']:.1f}%)",
    )
    lims = star_axis_limits(df["cat_rv"], df["velocity_star"])
    vmin, vmax = lims
    ax.plot([vmin, vmax], [vmin, vmax], "k--", lw=1)
    ax.plot([vmin, vmax], [vmin + v_limit, vmax + v_limit], "k:", lw=1)
    ax.plot([vmin, vmax], [vmin - v_limit, vmax - v_limit], "k:", lw=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    star_text_box(
        ax,
        f"STAR Classification Match = {pct_class:.1f}%\n"
        f"median dv = {s['median']:.1f} km/s, NMAD = {s['nmad']:.1f} km/s",
    )
    ax.set_xlabel("Catalog RV [km/s]")
    ax.set_ylabel("LAM1D velocity [km/s]")
    return star_finish_page(fig, ax)


def star_plot_dv_vs_mag(df):
    s = star_velocity_stats(df)
    ok = df["dv"].abs() <= v_limit
    fig, ax = star_new_page(f"{run_tag} | STAR: LAM1D - Catalog Velocity vs r")
    ax.scatter(df["cat_mag_r"], df["dv"], s=2, color="red", alpha=0.6, label=f"Total N={s['n']}")
    ax.scatter(
        df.loc[ok, "cat_mag_r"],
        df.loc[ok, "dv"],
        s=2,
        color="blue",
        alpha=0.6,
        label=f"Velocity Match (|dv| <= {v_limit:g} km/s)\nN={s['n_match']} ({s['pct_match']:.1f}%)",
    )
    ax.axhline(0, color="k", ls="--", lw=1)
    for sign in (-1, 1):
        ax.axhline(sign * v_limit, color="k", ls=":", lw=1)
    xlim, ylim = star_axis_limits(df["cat_mag_r"]), star_axis_limits(df["dv"])
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    star_text_box(ax, f"median dv = {s['median']:.1f} km/s, NMAD = {s['nmad']:.1f} km/s")
    ax.set_xlabel("Catalog r magnitude")
    ax.set_ylabel("LAM1D - catalog velocity [km/s]")
    return star_finish_page(fig, ax)


s = star_velocity_stats(stars)
print(
    f"STAR: N={s['n']}, |dv|<={v_limit:g} km/s: {s['n_match']} ({s['pct_match']:.1f}%), "
    f"median dv={s['median']:.2f} km/s, NMAD={s['nmad']:.2f} km/s"
)

if stars.empty:
    print("No stars matched, skipping stellar velocity QA plots.")
else:
    pct_class = 100.0 * len(stars) / len(df_star_qa)
    with PdfPages(star_qa_pdf) as pdf_star:
        for fig in (star_plot_comparison(stars, pct_class), star_plot_dv_vs_mag(stars)):
            rasterize_figure(fig)
            pdf_star.savefig(fig, dpi=DPI, bbox_inches="tight")
            plt.close(fig)
    print(f"Saved stellar velocity QA plots to {star_qa_pdf}")
