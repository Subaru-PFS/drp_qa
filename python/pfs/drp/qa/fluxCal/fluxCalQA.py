#!/usr/bin/env python3

import argparse
import os
import sys

import matplotlib.cm as cm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# import pickle
from astropy.io import fits

import pfs.datamodel as datamodel
from pfs.drp.qa.utils.cliOptions import BUTLER
from pfs.utils.database.opdb import OpDB
from pfs.utils.database.qadb import QaDB
from pfs.utils.fibers import spectrographFromFiberId

# from pfs.utils.coordinates.CoordTransp import rotation
# import pfs.utils.coordinates.DistortionCoefficients as DCoeff


class FluxCalQA:
    """A summary class to make flux calibration QA plots."""

    # -------------------------------------------------------------
    def __init__(self, butler, opdb: OpDB, qadb: QaDB, verbose=False, isGen3=True, doAnonymize=True):
        """Set up the plots.

        Parameters
        ----------
        butler : `lsst.daf.butler.Butler`
            Butler with the reduced data; a Gen2 butler if ``isGen3`` is `False`.
        opdb : `pfs.utils.database.opdb.OpDB`
            The opdb, for each visit's exposure and telescope status.
        qadb : `pfs.utils.database.qadb.QaDB`
            The qadb, for the AG seeing and transparency.
        verbose : `bool`, optional
            Print progress messages.
        isGen3 : `bool`, optional
            Whether ``butler`` is a Gen3 butler.
        doAnonymize : `bool`, optional
            Hide the proposal, object, design name and pointing.
        """
        self.butler = butler
        self.opdb = opdb
        self.qadb = qadb
        self.isGen3 = isGen3
        self.doAnonymize = doAnonymize

        # there must be a better way to do this
        if isGen3:
            # from lsst.daf.butler import Butler
            self.butlerRoot = "{}/{}".format(
                butler.get_datastore_roots()["FileDatastore@<butlerRoot>"], butler.collections.defaults[0]
            )
            self.butlerCalibRoot = "unknown"
        else:
            # import lsst.daf.persistence as dafPersist
            self.butlerRoot = butler._repos._inputs[0].repoArgs.root
            self.butlerCalibRoot = butler._repos._inputs[0].repoArgs.mapperArgs["calibRoot"]

        self.verbose = verbose
        self.marker = ["", "x", "o", "d", "+"]  # for spectrograph 1-4
        self.fiberOffsetThres = 0.05  # 50um to define NOTCONVERGED for data taken before Oct 2024
        self.fluxCalVectorColorWave = [470.0, 866.0]  # wavelengths to compute fluxCalVector ratios
        self.stellarMags = np.load(
            os.path.join(os.path.dirname(__file__), "stellarMags.npy")
        ).transpose()  # columns are g_ps1, r_ps1, i_ps1, z_ps1, y_ps1, G, Bp, Rp
        self.flagNoColor = False  # temporary flag to indicate that not all filters are available in pfsConfig

        self.__version__ = "2.9"

    # -------------------------------------------------------------
    # get the OBJECT card from calexp as it is gone from all the other files
    def getObjectGen3(self, visit):
        for spectrograph in range(1, 5):
            for arm in ["b", "r", "n", "m"]:
                try:
                    calexp = self.butler.get(
                        "calexp", {"visit": visit, "spectrograph": spectrograph, "arm": arm}
                    )
                    # print(f'found calexp for visit={visit}, spectrograph={spectrograph}, arm={arm}')
                    return calexp.getInfo().getVisitInfo().object
                except Exception:
                    pass
        return "unknown"

    # -------------------------------------------------------------
    # get header info from fits - replace this method to use visitInfo - but isn't it doing the same thing?

    def getHeaderInfo(self, path, visit, keys):
        info = {}

        with fits.open(path) as hdul:
            header = hdul[0].header
            for key in keys:
                # OBJECT is missing from pfsMerged in gen3.
                if self.isGen3 and key == "OBJECT":
                    info[key] = self.getObjectGen3(visit)
                    continue
                info[key] = header[key]

        return info

    # -------------------------------------------------------------
    # show observation information from opdb

    def drawObsInfo(self, ax, pfsConfig, visit):
        # opdb query to get basic data - this set of data is actually in visitInfo
        data = self.opdb.query_row(
            "SELECT pfs_visit_id, time_exp_start, exptime, altitude, "
            "azimuth, insrot, tel_ra, tel_dec, outside_humidity "
            "FROM sps_exposure "
            "JOIN tel_status USING (pfs_visit_id) "
            "JOIN env_condition USING (pfs_visit_id) "
            "WHERE pfs_visit_id = :visit LIMIT 1;",
            params={"visit": int(visit)},
        )
        if data is None:
            raise RuntimeError(
                f"No sps_exposure, tel_status and env_condition rows in the opdb for visit {visit}"
            )

        # panel parameters
        dy = 0.17
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # get header info
        if self.isGen3:
            path = self.butler.getURI("pfsMerged", visit=visit).geturl().replace("file://", "")
        else:
            # this is gen2
            path = self.butler.getUri("pfsMerged", visit=visit)
        info = self.getHeaderInfo(
            path,
            visit,
            [
                "OBJECT",
                "PROP-ID",
                "HIERARCH VERSION_DRP_STELLA",
                "HIERARCH VERSION_OBS_PFS",
                "HIERARCH VERSION_DATAMODEL",
                "W_PFDSNM",
            ],
        )

        # anonymize the plot:
        if self.doAnonymize:
            info["PROP-ID"] = "---"
            info["OBJECT"] = "---"
            info["W_PFDSNM"] = "---"
            data = list(data)  # original datatype is tuple
            data[3] = -99.000  # altitude
            data[4] = -99.000  # azimuth
            data[6] = "-99.000"  # ra
            data[7] = "-99.000"  # dec

        ax.text(0.0, 0.90, f"visit={visit}, object={info['OBJECT']}, prop-id={info['PROP-ID']}", fontsize=15)
        ax.text(0.99, 0.90, f"fluxCalQA ver. {self.__version__}", fontsize=8, ha="right")
        ax.text(
            0.0,
            0.90 - dy * 1,
            "pfsDesignId={:x}, pfsDesignName={}".format(pfsConfig.pfsDesignId, info["W_PFDSNM"]),
            color="#777777",
        )
        ax.text(0.0, 0.90 - dy * 2, f"Exp_start={data[1]}, Exptime={data[2]:3.0f}sec", color="#777777")
        ax.text(
            0.0,
            0.90 - dy * 3,
            f"Altitude={data[3]:2.2f}deg, Azimuth={data[4]:3.2f}deg, Insrot={data[5]:+2.2f}deg, PA={pfsConfig.posAng:+3.1f}deg",
            color="#777777",
        )
        ax.text(
            0.0, 0.90 - dy * 4, f"R.A.={data[6]}deg, Dec.={data[7]}deg, Humidity={data[8]}%", color="#777777"
        )
        ax.text(
            0.0,
            0.90 - dy * 5,
            f"collection={self.butlerRoot.replace(f'file://{BUTLER}/', '')}, "
            f"calibRoot={self.butlerCalibRoot}, arms={pfsConfig.arms}",
            color="#AAAAAA",
        )
        ax.text(
            0.0,
            0.90 - dy * 6,
            f"DRP_STELLA={info['HIERARCH VERSION_DRP_STELLA']}, "
            f"OBS_PFS={info['HIERARCH VERSION_OBS_PFS']}, "
            f"DATAMODEL={info['HIERARCH VERSION_DATAMODEL']}",
            color="#AAAAAA",
        )

        # store insrot and exptime for other methods
        self.insrot = float(data[5])
        self.exptime = float(data[2])

        self.results["collection"].append(self.butlerRoot.replace(f"file://{BUTLER}/", ""))

    # -------------------------------------------------------------
    # show AG seeing and transparency

    def drawAG(self, ax, visit):
        # qadb query to get seeing and transparency
        data = self.qadb.query_rows(
            "SELECT seeing_agc_exposure.pfs_visit_id, agc_exposure_id, "
            "transparency_median, seeing_median "
            "FROM seeing_agc_exposure JOIN transparency_agc_exposure USING (agc_exposure_id) "
            "WHERE seeing_agc_exposure.pfs_visit_id = :visit ORDER BY agc_exposure_id;",
            params={"visit": int(visit)},
        )

        # parse the db data
        expId = np.full(len(data), np.nan)
        transparency = np.full(len(data), np.nan)
        seeing = np.full(len(data), np.nan)

        for i in range(len(data)):
            expId[i] = data[i][1]
            transparency[i] = data[i][2]
            seeing[i] = data[i][3]

        dx = (expId[-1] - expId[0]) * 0.05
        xmin = expId[0] - dx
        xmax = expId[-1] + dx

        # plot transparency
        ax.plot(expId, transparency, "o", color="blue", markersize=0.5)
        ax.set_xlabel("AGC exposure ID")
        ax.set_ylabel("transparency", color="blue")
        ax.set_ylim(0.0, 1.2)
        ax.set_xlim(xmin, xmax)

        # plot seeing
        ax2 = ax.twinx()
        ax2.plot(expId, seeing, "o", color="red", markersize=0.5)
        ax2.set_ylabel("seeing", color="red")
        ax2.set_ylim(0.3, 1.6)
        ax2.set_xlim(xmin, xmax)

        # summary stats in the title
        quartile1 = np.percentile(transparency, [25, 50, 75])
        quartile2 = np.percentile(seeing, [25, 50, 75])
        ax.text(
            xmin + (xmax - xmin) * 0.25,
            1.2,
            f"transparency = {quartile1[1]:1.2f} +/- {(quartile1[2] - quartile1[0]) / 1.349:1.2f}",
            color="blue",
            ha="center",
        )
        ax.text(
            xmax - (xmax - xmin) * 0.25,
            1.2,
            f"seeing = {quartile2[1]:1.2f} +/- {(quartile2[2] - quartile2[0]) / 1.349:1.2f} arcsec",
            color="red",
            ha="center",
        )

        # store the results
        self.results["transparencyMedian"].append(quartile1[1])
        self.results["transparencySigma"].append((quartile1[2] - quartile1[0]) / 1.349)
        self.results["seeingMedian"].append(quartile2[1])
        self.results["seeingSigma"].append((quartile2[2] - quartile2[0]) / 1.349)

    # -------------------------------------------------------------
    # show pfsMerged ref-mag difference from reference

    def drawPfsMerged(self, ax, pfsConfig, visit, SNMinWave=840.0, SNMaxWave=875.0):
        # originally 400-550

        # init.
        merged = self.butler.get("pfsMerged", visit=visit)
        mag = np.full(len(pfsConfig), np.nan)
        color = np.full(len(pfsConfig), np.nan)
        SN = np.full(len(pfsConfig), np.nan)

        # note - pfsConfig.arms may not be set correctly in eary runs
        midres = False
        if "m" in pfsConfig.arms:
            midres = True

        # loop over the fibers
        for i in range(len(pfsConfig)):
            if pfsConfig.targetType[i] != datamodel.TargetType.FLUXSTD:
                # this can be modified to include, e.g., SCIENCE
                continue
            if pfsConfig.fiberStatus[i] != datamodel.FiberStatus.GOOD:
                continue

            # NOTCONVERGED flag is not set for data taken before Oct 2024
            offset = pfsConfig.pfiNominal[i] - pfsConfig.pfiCenter[i]
            distance = np.sqrt(offset[0] ** 2 + offset[1] ** 2)
            if distance > self.fiberOffsetThres:
                continue

            index = np.where(merged.fiberId == pfsConfig.fiberId[i])

            # use good pixels
            bad = merged.mask[index] & merged.flags.get("BAD", "CR", "SAT", "NO_DATA") != 0
            good = ~bad

            # compute synthetic mags and difference from reference mags
            mag[i] = self.synthmag.getMag(
                merged.wavelength[index][good] * 10,
                merged.flux[index][good] / merged.norm[index][good] / self.exptime,
                filterName=self.refFilterFile,
                verbose=False,
                fnu=True,
                midres=midres,
            ) - (-2.5 * np.log10(pfsConfig.psfFlux[i][self.psfFluxIndex]) + 31.4)
            tmp1 = self.synthmag.getMag(
                merged.wavelength[index][good] * 10,
                merged.flux[index][good] / merged.norm[index][good] / self.exptime,
                filterName=self.synthmag.filters[self.psfColorIndex[0]],
                verbose=False,
                fnu=True,
                midres=midres,
            ) - (-2.5 * np.log10(pfsConfig.psfFlux[i][self.psfColorIndex[0]]) + 31.4)
            tmp2 = self.synthmag.getMag(
                merged.wavelength[index][good] * 10,
                merged.flux[index][good] / merged.norm[index][good] / self.exptime,
                filterName=self.synthmag.filters[self.psfColorIndex[1]],
                verbose=False,
                fnu=True,
                midres=midres,
            ) - (-2.5 * np.log10(pfsConfig.psfFlux[i][self.psfColorIndex[1]]) + 31.4)
            color[i] = tmp1 - tmp2

            if np.isnan(mag[i]):
                mag[i] = -99.0  # just to differentiate from non-FLUXSTDs

            index2 = np.where(
                (merged.wavelength[index] > SNMinWave) & (merged.wavelength[index] < SNMaxWave) & good
            )[0]
            flux_data = merged.flux[index][index2]
            covar_data = merged.covar[index][0][index2]
            valid_mask = (covar_data > 0) & np.isfinite(covar_data)
            sn_values = np.full_like(flux_data, np.nan)
            sn_values[valid_mask] = flux_data[valid_mask] / np.sqrt(covar_data[valid_mask])
            SN[i] = np.nanmedian(sn_values)
        scatter = np.nanpercentile(mag, (25, 50, 75))
        ax.set_title(
            f"{self.synthmag.filters[self.psfFluxIndex]}, median={scatter[1]:2.2f}, scatter={(scatter[2] - scatter[0]) / 1.35:1.3f}mag",
            fontsize=10,
        )
        mag -= scatter[1]  # subtract the median
        ax.text(
            pfsConfig.raBoresight,
            pfsConfig.decBoresight + 0.7,
            "the global median is subtracted",
            horizontalalignment="center",
            fontsize=7,
        )

        # store the results
        self.results["mergedFilter"].append(self.synthmag.filters[self.psfFluxIndex])
        self.results["mergedMedian"].append(scatter[1])
        self.results["mergedSigma"].append((scatter[2] - scatter[0]) / 1.35)

        # sanity check
        if np.isnan(scatter[1]):
            print("the i-band merged difference is nan")
            return None, None, None

        # plot
        for i in range(len(pfsConfig)):
            if pfsConfig.targetType[i] != datamodel.TargetType.FLUXSTD:
                # this can be modified to include, e.g., SCIENCE
                ax.plot(pfsConfig.ra[i], pfsConfig.dec[i], ".", color="lightgray", markersize=0.4)
                continue

            if np.isnan(mag[i]):
                ax.plot(pfsConfig.ra[i], pfsConfig.dec[i], marker=".", color="green", markersize=1)
            else:
                if SN[i] < 10:
                    circle = patches.Circle(
                        (pfsConfig.ra[i], pfsConfig.dec[i]),
                        0.035,
                        edgecolor="green",
                        facecolor="none",
                        linewidth=0.5,
                    )
                    ax.add_patch(circle)
                    # print('debug', pfsConfig.fiberId[i], SN[i])
                spectrograph = spectrographFromFiberId(pfsConfig.fiberId[i])
                sc = ax.scatter(
                    pfsConfig.ra[i],
                    pfsConfig.dec[i],
                    marker=self.marker[spectrograph],
                    vmin=-0.5,
                    vmax=0.5,
                    s=10,
                    c=mag[i],
                    cmap=cm.coolwarm,
                )

        plt.colorbar(sc, ax=ax)
        ax.set_xlabel("R.A. [deg]")
        ax.set_ylabel("Dec. [deg]")

        dra = 0.8 / np.cos(np.radians(pfsConfig.decBoresight))
        ddec = 0.8
        ax.set_xlim(pfsConfig.raBoresight + dra, pfsConfig.raBoresight - dra)
        ax.set_ylim(pfsConfig.decBoresight - ddec, pfsConfig.decBoresight + ddec)

        # direction of gravity
        # tel -> pfi: (insrot + 90)
        # pfi -> sky: (PA - 90)
        length = 0.1
        angle = np.deg2rad(270.0 + (self.insrot + 90.0) + (pfsConfig.posAng - 90.0))
        # 270 deg is because gravity is downwards
        ax.arrow(
            pfsConfig.raBoresight + dra * 0.75,
            pfsConfig.decBoresight - ddec * 0.75,
            length * np.cos(angle),
            length * np.sin(angle),
            width=0.02,
        )
        # minus is because R.A. increases towards left

        return SN, SNMinWave, SNMaxWave, color, mag

    # -------------------------------------------------------------
    # show pfsMerged color difference from reference

    def drawPfsMergedColor(self, ax, pfsConfig, color, SN):
        scatter = np.nanpercentile(color, (25, 50, 75))
        ax.set_title(
            (
                f"{self.synthmag.filters[self.psfColorIndex[0]]} - {self.synthmag.filters[self.psfColorIndex[1]]}, "
                f"median={scatter[1]:2.2f}, scatter={(scatter[2] - scatter[0]) / 1.35:1.3f}mag"
            ),
            fontsize=9,
        )
        color -= scatter[1]  # subtract the median
        ax.text(
            pfsConfig.raBoresight,
            pfsConfig.decBoresight + 0.7,
            "the global median is subtracted",
            horizontalalignment="center",
            fontsize=7,
        )

        # store the results
        self.results["mergedColorFilters"].append(
            f"{self.synthmag.filters[self.psfColorIndex[0]]}-{self.synthmag.filters[self.psfColorIndex[1]]}"
        )
        self.results["mergedColorMedian"].append(scatter[1])
        self.results["mergedColorSigma"].append((scatter[2] - scatter[0]) / 1.35)

        # sanity check
        if np.isnan(scatter[1]):
            print("the merged color difference is nan")
            return

        # plot
        for i in range(len(pfsConfig)):
            if pfsConfig.targetType[i] != datamodel.TargetType.FLUXSTD:
                # this can be modified to include, e.g., SCIENCE
                ax.plot(pfsConfig.ra[i], pfsConfig.dec[i], ".", color="lightgray", markersize=0.4)
                continue

            if np.isnan(color[i]):
                ax.plot(pfsConfig.ra[i], pfsConfig.dec[i], marker=".", color="green", markersize=1)
            else:
                if SN[i] < 10:
                    circle = patches.Circle(
                        (pfsConfig.ra[i], pfsConfig.dec[i]),
                        0.035,
                        edgecolor="green",
                        facecolor="none",
                        linewidth=0.5,
                    )
                    ax.add_patch(circle)
                spectrograph = spectrographFromFiberId(pfsConfig.fiberId[i])
                sc = ax.scatter(
                    pfsConfig.ra[i],
                    pfsConfig.dec[i],
                    marker=self.marker[spectrograph],
                    vmin=-0.2,
                    vmax=0.2,
                    s=10,
                    c=color[i],
                    cmap=cm.coolwarm,
                )

        plt.colorbar(sc, ax=ax)
        ax.set_xlabel("R.A. [deg]")
        ax.set_ylabel("Dec. [deg]")

        dra = 0.8 / np.cos(np.radians(pfsConfig.decBoresight))
        ddec = 0.8
        ax.set_xlim(pfsConfig.raBoresight + dra, pfsConfig.raBoresight - dra)
        ax.set_ylim(pfsConfig.decBoresight - ddec, pfsConfig.decBoresight + ddec)

        # direction of gravity
        # tel -> pfi: (insrot + 90)
        # pfi -> sky: (PA - 90)
        length = 0.1
        angle = np.deg2rad(270.0 + (self.insrot + 90.0) + (pfsConfig.posAng - 90.0))
        # 270 deg is because gravity is downwards
        ax.arrow(
            pfsConfig.raBoresight + dra * 0.75,
            pfsConfig.decBoresight - ddec * 0.75,
            length * np.cos(angle),
            length * np.sin(angle),
            width=0.02,
        )  # minus is because R.A. increases towards left

    # -------------------------------------------------------------
    # show S/N distribution of pfsMerged FLUXSTDs

    def drawMergedSN(self, ax, SN, SNMinWave, SNMaxWave):
        ax.hist(SN, bins=20)
        ax.set_xlabel(f"SN at {SNMinWave:3.1f} - {SNMaxWave:3.1f} nm")
        ax.set_ylabel("N")
        scatter = np.nanpercentile(SN, (25, 50, 75))
        ax.set_title(
            f"median={scatter[1]:2.2f}, scatter={(scatter[2] - scatter[0]) / 1.35:1.3f}", fontsize=10
        )

        self.results["mergedSNMedian"].append(scatter[1])
        self.results["mergedSNSigma"].append((scatter[2] - scatter[0]) / 1.35)

    # -------------------------------------------------------------
    # show reference magnitude distribution of FLUXSTDs

    def drawMagDistrib(self, ax, pfsConfig):
        pfsConfigSel = pfsConfig.select(targetType=datamodel.TargetType.FLUXSTD)
        mag = np.full(len(pfsConfigSel), np.nan)

        for i in range(len(pfsConfigSel)):
            mag[i] = -2.5 * np.log10(pfsConfigSel.psfFlux[i][self.psfFluxIndex]) + 31.4

        ax.hist(mag, bins=20)
        ax.set_xlabel(f"{self.refCat} {self.refFilter} magnitude")
        ax.set_ylabel("N")
        scatter = np.nanpercentile(mag, (25, 50, 75))
        ax.set_title(
            f"median={scatter[1]:2.2f}, scatter={(scatter[2] - scatter[0]) / 1.35:1.3f}", fontsize=10
        )

        self.results["imagMedian"].append(scatter[1])
        self.results["imagSigma"].append((scatter[2] - scatter[0]) / 1.35)

    # -------------------------------------------------------------
    # show normalization of the flux calibration vector over the focal plane

    def drawFluxCalNorm(self, ax, pfsConfig, fluxCal):
        wavelengths = np.full((len(pfsConfig), 1), 600)  # 600nm, but it does not matter
        positions = pfsConfig.pfiCenter

        fluxNorm = fluxCal.evaluate(
            wavelengths=wavelengths, positions=positions, fiberIds=None
        ).values.reshape(1, len(pfsConfig))[0]

        median = np.nanmedian(fluxNorm)
        fluxNorm /= median

        scatter = np.nanpercentile(fluxNorm, (25, 50, 75))
        pcm = ax.scatter(
            pfsConfig.ra, pfsConfig.dec, marker="o", vmin=0.5, vmax=1.5, s=3, c=fluxNorm, cmap=cm.coolwarm_r
        )
        plt.colorbar(pcm, ax=ax)

        ax.set_xlabel("R.A. [deg]")
        ax.set_ylabel("Dec. [deg]")
        ax.set_title(
            f"median={median:1.2e}, fractional scatter={(scatter[2] - scatter[0]) / 1.35 * 100.0:1.2f}%",
            fontsize=10,
        )

        dra = 0.8 / np.cos(np.radians(pfsConfig.decBoresight))
        ddec = 0.8
        ax.set_xlim(pfsConfig.raBoresight + dra, pfsConfig.raBoresight - dra)
        ax.set_ylim(pfsConfig.decBoresight - ddec, pfsConfig.decBoresight + ddec)

    # -------------------------------------------------------------
    # show pfsSingle difference from reference catalog

    def drawSingle(self, ax, pfsConfig, visit):
        mag = np.full((6, len(pfsConfig)), np.nan)

        midres = False
        if "m" in pfsConfig.arms:
            midres = True

        # gen3 outputs pfsCalibrated
        if self.isGen3:
            calibrated = self.butler.get("pfsCalibrated", visit=visit)

        # compute magnitude difference between PFS and reference
        for i in range(len(pfsConfig)):
            # select good FLUXSTDs
            if pfsConfig.targetType[i] != datamodel.TargetType.FLUXSTD:
                continue
            if pfsConfig.fiberStatus[i] != datamodel.FiberStatus.GOOD:
                continue

            # NOTCONVERGED flag is not set for data taken before Oct 2024
            offset = pfsConfig.pfiNominal[i] - pfsConfig.pfiCenter[i]
            distance = np.sqrt(offset[0] ** 2 + offset[1] ** 2)
            if distance > self.fiberOffsetThres:
                continue

            if self.isGen3:
                for target in calibrated:
                    if target.objId == pfsConfig.objId[i] and target.catId == pfsConfig.catId[i]:
                        single = calibrated[target]
                        break
            else:
                try:
                    single = self.butler.get(
                        "pfsSingle",
                        {
                            "visit": visit,
                            "objId": pfsConfig.objId[i],
                            "tract": pfsConfig.tract[i],
                            "patch": pfsConfig.patch[i],
                            "catId": pfsConfig.catId[i],
                        },
                    )
                except Exception:
                    continue

            ref = -2.5 * np.log10(pfsConfig.psfFlux[i]) + 31.4
            if (self.refCat == "PS1") and (len(ref) == 5):
                ref = np.append(ref, ref[4] + 0.08)  # y-nJ ~ 0.08 +/- 0.04
            else:
                ref = np.append(ref, np.nan)  # otherwise nan

            # use only good pixels
            bad = single.mask & single.flags.get("BAD", "CR", "SAT", "NO_DATA") != 0
            good = ~bad

            # compute synthetic mags and differences from reference mags
            for j, filter in enumerate(self.synthmag.filters):
                mag[j][i] = (
                    self.synthmag.getMag(
                        single.wavelength[good] * 10,
                        single.flux[good],
                        filterName=filter,
                        verbose=False,
                        fnu=True,
                        midres=midres,
                        medianFilterFine=True,
                    )
                    - ref[j]
                )

        # plot over the focal plane
        for i in range(len(pfsConfig)):
            if pfsConfig.targetType[i] != datamodel.TargetType.FLUXSTD:
                ax.plot(pfsConfig.ra[i], pfsConfig.dec[i], ".", color="lightgray", markersize=0.4)
                continue
            if pfsConfig.fiberStatus[i] != datamodel.FiberStatus.GOOD:
                ax.plot(pfsConfig.ra[i], pfsConfig.dec[i], ".", color="green", markersize=0.4)
                continue

            spectrograph = spectrographFromFiberId(pfsConfig.fiberId[i])
            if np.isnan(mag[self.psfFluxIndex][i]):
                ax.plot(
                    pfsConfig.ra[i],
                    pfsConfig.dec[i],
                    marker=self.marker[spectrograph],
                    color="green",
                    markersize=1,
                )
            else:
                sc = ax.scatter(
                    pfsConfig.ra[i],
                    pfsConfig.dec[i],
                    marker=self.marker[spectrograph],
                    vmin=-0.1,
                    vmax=0.1,
                    s=10,
                    c=mag[self.psfFluxIndex][i],
                    cmap=cm.coolwarm,
                )

        plt.colorbar(sc, ax=ax)
        ax.set_xlabel("R.A. [deg]")
        ax.set_ylabel("Dec. [deg]")
        ax.text(
            pfsConfig.raBoresight,
            pfsConfig.decBoresight + 0.7,
            f"mag difference in {self.synthmag.filters[self.psfFluxIndex]}",
            horizontalalignment="center",
            fontsize=9,
        )

        scatter = np.nanpercentile(mag[self.psfFluxIndex], (25, 50, 75))
        ax.set_title(
            f"median={scatter[1]:1.3f}mag, scatter={(scatter[2] - scatter[0]) / 1.35:1.3f}mag", fontsize=10
        )

        dra = 0.8 / np.cos(np.radians(pfsConfig.decBoresight))
        ddec = 0.8
        ax.set_xlim(pfsConfig.raBoresight + dra, pfsConfig.raBoresight - dra)
        ax.set_ylim(pfsConfig.decBoresight - ddec, pfsConfig.decBoresight + ddec)

        # store the results
        self.results["singleMedian"].append(scatter[1])
        self.results["singleSigma"].append((scatter[2] - scatter[0]) / 1.35)

        return mag

    # -------------------------------------------------------------
    # show pfsSingle color difference from reference

    def drawSingleColor(self, ax, pfsConfig, mag):
        for i in range(len(pfsConfig)):
            if pfsConfig.targetType[i] != datamodel.TargetType.FLUXSTD:
                ax.plot(pfsConfig.ra[i], pfsConfig.dec[i], ".", color="lightgray", markersize=0.4)
                continue
            if pfsConfig.fiberStatus[i] != datamodel.FiberStatus.GOOD:
                ax.plot(pfsConfig.ra[i], pfsConfig.dec[i], ".", color="green", markersize=0.4)
                continue

            spectrograph = spectrographFromFiberId(pfsConfig.fiberId[i])
            if np.isnan(mag[self.psfColorIndex[0]][i]) or np.isnan(mag[self.psfColorIndex[1]][i]):
                ax.plot(
                    pfsConfig.ra[i],
                    pfsConfig.dec[i],
                    marker=self.marker[spectrograph],
                    color="green",
                    markersize=1,
                )
                # print('debug', mag[self.psfColorIndex[0]][i], mag[self.psfColorIndex[1]][i])
            else:
                sc = ax.scatter(
                    pfsConfig.ra[i],
                    pfsConfig.dec[i],
                    marker=self.marker[spectrograph],
                    vmin=-0.1,
                    vmax=0.1,
                    s=10,
                    c=mag[self.psfColorIndex[0]][i] - mag[self.psfColorIndex[1]][i],
                    cmap=cm.coolwarm,
                )

        plt.colorbar(sc, ax=ax)
        ax.set_xlabel("R.A. [deg]")
        ax.set_ylabel("Dec. [deg]")
        ax.text(
            pfsConfig.raBoresight,
            pfsConfig.decBoresight + 0.7,
            (
                f"{self.synthmag.filters[self.psfColorIndex[0]]}-{self.synthmag.filters[self.psfColorIndex[1]]} "
                f"color difference"
            ),
            horizontalalignment="center",
            fontsize=9,
        )

        color = mag[self.psfColorIndex[0]] - mag[self.psfColorIndex[1]]
        index = np.where(~np.isnan(color))[0]
        scatter = np.nanpercentile(color[index], (25, 50, 75))
        ax.set_title(
            f"median={scatter[1]:1.3f}mag, scatter={(scatter[2] - scatter[0]) / 1.35:1.3f}mag", fontsize=10
        )

        dra = 0.8 / np.cos(np.radians(pfsConfig.decBoresight))
        ddec = 0.8
        ax.set_xlim(pfsConfig.raBoresight + dra, pfsConfig.raBoresight - dra)
        ax.set_ylim(pfsConfig.decBoresight - ddec, pfsConfig.decBoresight + ddec)

        # store the results
        self.results["singleColorMedian"].append(scatter[1])
        self.results["singleColorSigma"].append((scatter[2] - scatter[0]) / 1.35)

    # -------------------------------------------------------------
    # draw caption in each panel

    def drawCaption(self, ax, text):
        rect = patches.Rectangle(xy=(0, 0), width=1, height=1, color="lightgray", fill=True)
        ax.add_patch(rect)

        ax.text(0.5, 0.5, text, ha="center", va="center")
        ax.axis("off")

    # -------------------------------------------------------------
    # main function to draw QA plots

    def caption(self, saveFigDir=None):
        fig = plt.figure(figsize=(15, 25))

        grid = plt.GridSpec(9, 3, wspace=0.4, hspace=0.4)
        ax = fig.add_subplot(grid[0, 0:2])
        self.drawCaption(ax, "Visit information")

        ax = fig.add_subplot(grid[1, 0:2])
        self.drawCaption(ax, "Seeing (red) and transparency (blue) during the exposure.")

        ax = fig.add_subplot(5, 3, 3)
        self.drawCaption(ax, "magnitude distribution of\nFLUXSTDs in the reference\nfilter.")

        ax = fig.add_subplot(5, 3, 6)
        self.drawCaption(
            ax,
            "S/N of FLUXSTDs from pfsMerged\n"
            "within the specified\n"
            "wavelength window.\n"
            "(default is 840-880nm).",
        )

        ax = fig.add_subplot(5, 3, 4)
        self.drawCaption(
            ax,
            "magnitude difference between\n"
            "pfsMerged (i.e., before fluxCal)\n"
            "and reference photometry.\n"
            "The green points are\nstars with S/N<10.\n"
            "The arrow at bottom-left\n"
            "is the direction of gravity.",
        )

        ax = fig.add_subplot(5, 3, 5)
        self.drawCaption(
            ax,
            "color difference between\n"
            "pfsMerged (i.e., before fluxCal)\n"
            "and reference photometry.\n"
            "The green points are\n"
            "stars with S/N<10.\n"
            "The arrow at bottom-left\n"
            "is the direction of gravity.",
        )

        ax = fig.add_subplot(5, 3, 7)
        self.drawCaption(
            ax,
            "The normalization of\n"
            "the fluxCal vector over\n"
            "the focal plane at 600nm.\n"
            "This is the result of\n"
            "fitFluxCal.py.",
        )

        ax = fig.add_subplot(5, 3, 10)
        self.drawCaption(
            ax,
            "magnitude difference between\n"
            "pfsSingle and reference\n"
            "photometry. The colored\n"
            "points are FLUXSTDs, and\n"
            "gray points are the other\n"
            "objects. The green points\n"
            "are FLUXSTDs with flux=NaN.",
        )

        ax = fig.add_subplot(5, 3, 11)
        self.drawCaption(
            ax,
            "color difference between\n"
            "pfsSingle and reference.\n"
            "The colored points are\n"
            "FLUXSTDs, and gray points\n"
            "are the other objects.\n"
            "The green points are FLUXSTDs\n"
            "with flux=NaN.",
        )

        ax = fig.add_subplot(5, 3, 9)
        self.drawCaption(
            ax,
            "The flux calibration vector.\n"
            "The gray shade shows\n"
            "the 68% interval, and\n"
            "the black line is\n"
            "the median.",
        )

        ax = fig.add_subplot(5, 3, 8)
        self.drawCaption(ax, "The color correction\napplied to the flux\ncalibration vector.")

        ax = fig.add_subplot(5, 3, 12)
        self.drawCaption(
            ax,
            "pfsSingle of FLUXSTD\n"
            "with the highest S/N.\n"
            "The red points are\n"
            "reference fluxes, and\n"
            "the blue points are PFS fluxes.",
        )

        ax = fig.add_subplot(5, 3, 13)
        self.drawCaption(
            ax,
            "color-color diagram. The gray points are\n"
            "PS1 objects. The red points are PS1\n"
            "photometry of FLUXSTDs. The black\n"
            "points are PSF spectrophotometry.",
        )

        ax = fig.add_subplot(5, 3, 14)
        self.drawCaption(
            ax,
            "color-color diagram. The gray points are\n"
            "PS1 objects. The red points are PS1\n"
            "photometry of FLUXSTDs. The black\n"
            "points are PSF spectrophotometry.",
        )

        ax = fig.add_subplot(5, 3, 15)
        self.drawCaption(
            ax,
            "color-color diagram. The gray points are\n"
            "PS1 objects. The red points are PS1\n"
            "photometry of FLUXSTDs. The black\n"
            "points are PSF spectrophotometry.",
        )

        plt.subplots_adjust(hspace=0.4, wspace=0.4, top=0.8, bottom=0.2)

        if saveFigDir is None:
            fig.show()
        else:
            fig.savefig(f"{saveFigDir}/fluxCalQA_caption.png", bbox_inches="tight")

        if self.verbose:
            print("all done")

    # -------------------------------------------------------------
    # main function to draw QA plots
    def setFilterIndices(self, pfsConfig):
        # the assumption is that the filter set of the first FLUXSTD is the same as all the rest
        filterNames = pfsConfig.select(targetType=datamodel.TargetType.FLUXSTD).filterNames[0]
        filterSets = ["ps1", "gaia", "hsc"]
        filterNums = [0, 0, 0]

        pfsConfig.tanaka = 1

        # scan all the filter names and look for ps1, gaia, and hsc
        for i, filterSet in enumerate(filterSets):
            for filterName in filterNames:
                if filterSet in filterName:
                    filterNums[i] += 1

        self.psfFluxIndex = -1
        self.psfColorIndex = -1

        # choose the filter set to use
        if filterNums[0] == 5:  # this is ps1 - filters are in the order of grizy
            self.psfFluxIndex = filterNames.index("i_ps1")  # refers to PS1 i-band
            self.psfColorIndex = [0, 0]
            # refers to PS1 g-band and z - the filter set is hard-coded but should be made configurable
            self.psfColorIndex[0] = filterNames.index("g_ps1")
            # refers to PS1 g-band and z - the filter set is hard-coded but should be made configurable
            self.psfColorIndex[1] = filterNames.index("i_ps1")
            self.refCat = "PS1"
            self.refFilter = "i-band"
            self.refFilterFile = "i_ps1"
        if filterNums[1] == 3:  # this is gaia - filters are disordered and we have to sort it
            self.psfColorIndex = [0, 0]
            self.psfFluxIndex = filterNames.index("g_gaia")  # refers to Gaia G-band
            self.psfColorIndex[0] = filterNames.index("bp_gaia")  # refers to Gaia Bp
            self.psfColorIndex[1] = filterNames.index("rp_gaia")  # refers to Gaia Rp
            self.refCat = "Gaia"
            self.refFilter = "G-band"
            self.refFilterFile = "g_gaia_trunc"

        # in some GA visits, only a subset of the PS1 filters is included
        if (self.psfFluxIndex < 0) and (filterNums[0] > 0):
            try:
                self.psfFluxIndex = filterNames.index("i_ps1")
            except Exception:  # if the i-band is not available skip this visit
                self.psfFluxIndex = -1
                print("no appropriate filter set is found for fluxCalQA. Skipping this visit.")
                return False

            try:
                self.refCat = "PS1"
                self.refFilter = "i-band"
                self.refFilterFile = "i_ps1"
                self.psfColorIndex = [0, 0]
                # refers to PS1 g-band and z - the filter set is hard-coded but should be made configurable
                self.psfColorIndex[0] = filterNames.index("g_ps1")
                # refers to PS1 g-band and z - the filter set is hard-coded but should be made configurable
                self.psfColorIndex[1] = filterNames.index("z_ps1")
            except Exception:  # if no filter set is found for color, ignore color plots
                self.psfColorIndex[0] = self.psfFluxIndex
                self.psfColorIndex[1] = self.psfFluxIndex
                self.flagNoColor = True
                print("warning: not sufficient filter set to show colors")

        if self.psfFluxIndex < 0:
            print("no appropriate filter set is found for fluxCalQA. Skipping this visit.")
            return False

        # print(self.psfFluxIndex, self.psfColorIndex)

        # now, import synthmag class to compute synthetic fluxes
        sys.path.append("/work/tanaka/processing/synthmag/")
        import synthmag

        self.synthmag = synthmag.synthmag(filterSet="custom", filterNames=filterNames, fakeJ=True)

        return True

    # -------------------------------------------------------------
    # dummy function
    def drawTest(self, ax, text=None, *args):
        x = [0.0, 1.0, 2.0]
        y = x
        ax.plot(x, y, "o")
        ax.text(0.5, 0.5, text, ha="center", va="center")

    # -------------------------------------------------------------
    # show the flux calibration vector
    def drawFluxCalVector(self, ax, pfsConfig, fluxCal):
        waveGrid = np.arange(380.0, 1261.0, 1)
        wavelengths = np.zeros((len(pfsConfig), len(waveGrid)))
        for i in range(len(pfsConfig)):
            wavelengths[i] = waveGrid
        positions = pfsConfig.pfiCenter
        fluxNorm = fluxCal.evaluate(wavelengths=wavelengths, positions=positions, fiberIds=None).values
        percentile = np.nanpercentile(fluxNorm, (16, 50, 84), axis=0)
        percentile = np.where(percentile > 0, percentile, np.nan)
        percentile = np.log10(percentile)

        for i in range(len(waveGrid)):
            x = np.full(2, waveGrid[i])
            y = [percentile[0][i], percentile[2][i]]
            ax.plot(x, y, "-", color="lightgray", linewidth=0.5, alpha=1)
        ax.plot(waveGrid, percentile[1], "-", color="black", linewidth=0.5)

        ax.set_xlabel("wavelength [nm]")
        ax.set_ylabel("fluxCal vector")

    # -------------------------------------------------------------
    # show the color stretch applied to flux calibration vector
    def drawFluxCalVectorColor(self, ax, pfsConfig, fluxCal):
        wavelengths = np.zeros((len(pfsConfig), 2))
        for i in range(len(pfsConfig)):
            wavelengths[i] = self.fluxCalVectorColorWave
        positions = pfsConfig.pfiCenter
        fluxNorm = fluxCal.evaluate(wavelengths=wavelengths, positions=positions, fiberIds=None).values

        # take ratio between the two wavelength points
        ratio = np.full(len(pfsConfig), np.nan)
        for i in range(len(pfsConfig)):
            ratio[i] = fluxNorm[i][0] / fluxNorm[i][1]
        median = np.nanmedian(ratio)
        ratio /= median

        pcm = plt.scatter(
            pfsConfig.ra, pfsConfig.dec, marker="o", vmin=0.8, vmax=1.2, s=3, c=ratio, cmap=cm.coolwarm_r
        )
        plt.colorbar(pcm, ax=ax)

        scatter = np.nanpercentile(ratio, (25, 50, 75))
        ax.set_xlabel("R.A. [deg]")
        ax.set_ylabel("Dec. [deg]")
        ax.set_title(
            f"median={median:1.2e}, fractional scatter={(scatter[2] - scatter[0]) / 1.35 * 100.0:1.2f}%",
            fontsize=10,
        )
        ax.text(
            pfsConfig.raBoresight,
            pfsConfig.decBoresight + 0.7,
            f"ratio between {self.fluxCalVectorColorWave[0]:3.1f}nm and {self.fluxCalVectorColorWave[1]:3.1f}nm",
            horizontalalignment="center",
            fontsize=9,
        )

        dra = 0.8 / np.cos(np.radians(pfsConfig.decBoresight))
        ddec = 0.8
        ax.set_xlim(pfsConfig.raBoresight + dra, pfsConfig.raBoresight - dra)
        ax.set_ylim(pfsConfig.decBoresight - ddec, pfsConfig.decBoresight + ddec)

    # -------------------------------------------------------------
    # show the color stretch applied to flux calibration vector
    def drawExampleSpectrum(self, ax, pfsConfig, visit, SN, mag):
        index = np.nanargmax(SN)  # object with highest S/N

        # gen3 outputs pfsCalibrated
        if self.isGen3 is False:
            print("this function is not supposed in gen2")
            return

        calibrated = self.butler.get("pfsCalibrated", visit=visit)

        for target in calibrated:
            if target.objId == pfsConfig.objId[index] and target.catId == pfsConfig.catId[index]:
                single = calibrated[target]

                bad = single.mask & single.flags.get("BAD", "CR", "SAT", "NO_DATA") != 0
                good = ~bad
                median = np.nanmedian(single.flux[good])

                ax.plot(single.wavelength[good], single.flux[good] / median, "-", linewidth=0.5, alpha=0.5)
                ax.set_ylim(0, 2)
                ax.set_xlabel("wavelength [nm]")
                ax.set_ylabel("flux in arbitrary units")
                ax.set_title(f"fiberId = {pfsConfig.fiberId[index]}, SN={SN[index]:2.1f}")

                # need to update to accept Gaia and HSC filters
                if (self.refCat == "PS1") and (self.flagNoColor is False):
                    wave = [479.65, 616.09, 750.62, 865.83, 961.15, 1150.0]
                    refMags = -2.5 * np.log10(pfsConfig.psfFlux[index]) + 31.4
                    gr = refMags[0] - refMags[1]
                    nJMag = refMags[4] - ((-0.172811) + (0.362018) * gr + (0.00223607) * gr * gr)
                    nJFlux = np.power(10, -0.4 * (nJMag - 31.4))
                    refFluxes = np.append(pfsConfig.psfFlux[index], nJFlux)
                    refMags = np.append(refMags, nJMag)
                else:  # this part does not work when not all PS1 filters are available --- NEED TO FIX
                    return

                ax.plot(wave, refFluxes / median, "o", color="red")

                pfsMags = np.full(len(wave), np.nan)
                for i in range(len(wave)):
                    pfsMags[i] = mag[i][index] + refMags[i]
                ax.plot(wave, np.power(10.0, -0.4 * (pfsMags - 31.4)) / median, "o", color="blue")

                return

    # -------------------------------------------------------------
    # show color-color diagram
    def drawTwoColorDiagram(self, ax, pfsConfig, SN, mag, index1, index2, index3):
        # plot PS1 sources
        ax.plot(
            self.stellarMags[index2] - self.stellarMags[index3],
            self.stellarMags[index1] - self.stellarMags[index2],
            ".",
            color="gray",
            alpha=1,
            markersize=0.3,
        )

        if self.flagNoColor:
            return

        # plot the polynomial fit
        # index1=0 is gri, index1=1 is riz, and index1=izy
        coeffs = (
            (-12.74432612, 5.72884386, 1.35199207, 0.12986592),
            (73.19247901, -5.73469827, 1.42925779, 0.09580749),
            (8.85481888e01, -6.46929173e00, 1.10589459e00, 6.33426991e-04),
        )
        x = np.arange(-1.0, 1.0, 0.01)
        y = np.poly1d(coeffs[index1])(x)
        ax.plot(x, y, "-", alpha=0.5, color="red")

        # measure scatter
        diffRef = np.full(2400, np.nan)
        diffPfs = np.full(2400, np.nan)
        diffNum = 0

        # plot FLUXSTDs
        for i in range(len(pfsConfig)):
            if pfsConfig.targetType[i] != datamodel.TargetType.FLUXSTD:
                continue
            if pfsConfig.fiberStatus[i] != datamodel.FiberStatus.GOOD:
                continue

            ref = -2.5 * np.log10(pfsConfig.psfFlux[i]) + 31.4
            pfsMag = np.full(len(ref), np.nan)
            for j in range(len(ref)):
                pfsMag[j] = mag[j][i] + ref[j]

            ax.plot(ref[index2] - ref[index3], ref[index1] - ref[index2], ".", color="red", alpha=0.5)
            ax.plot(
                pfsMag[index2] - pfsMag[index3],
                pfsMag[index1] - pfsMag[index2],
                ".",
                color="black",
                alpha=0.7,
            )

            # to measure the color scatter
            diffRef[diffNum] = (ref[index1] - ref[index2]) - np.poly1d(coeffs[index1])(
                ref[index2] - ref[index3]
            )
            diffPfs[diffNum] = (pfsMag[index1] - pfsMag[index2]) - np.poly1d(coeffs[index1])(
                pfsMag[index2] - pfsMag[index3]
            )
            diffNum += 1

        percentileRef = np.nanpercentile(diffRef[0:diffNum], (25, 75))
        percentilePfs = np.nanpercentile(diffPfs[0:diffNum], (25, 75))
        sigmaPfs = (percentilePfs[1] - percentilePfs[0]) / 1.35

        ax.set_title(
            f"sigmaRef = {(percentileRef[1] - percentileRef[0]) / 1.35:1.3f}, sigmaPFS = {sigmaPfs:1.3f}"
        )

        label = ["stellarSequenceSigmaGRI", "stellarSequenceSigmaRIZ", "stellarSequenceSigmaIZY"]
        self.results[label[index1]].append(sigmaPfs)

    # -------------------------------------------------------------
    # initialize the result instance variables
    # - there is probably a better way to do this; I am not a python expert
    def initializeResults(self):
        self.results = {}
        for name in [
            "version",
            "collection",
            "visit",
            "transparencyMedian",
            "transparencySigma",
            "seeingMedian",
            "seeingSigma",
            "mergedFilter",
            "mergedMedian",
            "mergedSigma",
            "mergedSNMedian",
            "mergedSNSigma",
            "imagMedian",
            "imagSigma",
            "mergedColorFilters",
            "mergedColorMedian",
            "mergedColorSigma",
            "singleMedian",
            "singleSigma",
            "singleColorMedian",
            "singleColorSigma",
            "stellarSequenceSigmaGRI",
            "stellarSequenceSigmaRIZ",
            "stellarSequenceSigmaIZY",
        ]:
            self.results[name] = []

        self.results["version"].append(self.__version__)

    # -------------------------------------------------------------
    # anonymize pfsConfig
    def anonymizePfsConfig(self, pfsConfig):
        pfsConfig.ra = (pfsConfig.ra - pfsConfig.raBoresight) * np.cos(np.deg2rad(pfsConfig.decBoresight))
        pfsConfig.dec -= pfsConfig.decBoresight
        pfsConfig.raBoresight = 0
        pfsConfig.decBoresight = 0

    # -------------------------------------------------------------
    # main function to draw QA plots
    def plot(self, visits, saveFigDir=None, skipFluxCal=False):
        # initialize
        self.initializeResults()
        self.results["visit"] = visits

        self.visits = np.array([])
        self.fids = np.array([])
        self.mags = np.array([])
        self.cols = np.array([])
        self.snrs = np.array([])
        self.mags_cat = np.array([])
        # loop over visits and do fluxCalQA on each visit
        for visit in visits:
            fig = plt.figure(figsize=(15, 25))

            # draw caption
            if visit < 0:
                self.caption(saveFigDir)
                return

            # get pfsConfig
            if self.verbose:
                print("reading pfsConfig...")
            pfsConfig = self.butler.get("pfsConfig", visit=visit)

            # set the filter indices
            if self.setFilterIndices(pfsConfig) is False:
                continue
            ### ZZZ --- it is way better to change the filter sets in pfsConfig rather than indexing filters
            ### ZZZ --- make sure to always have grizy in pfsConfig in this order
            ###         for PS1, G,Bp,Rp for Gaia, etc.
            ### ZZZ --- many of the plots assume the grizy order

            # anonymize pfsConfig
            if self.doAnonymize:
                self.anonymizePfsConfig(pfsConfig)

            # observing info and AG info in the top two panels
            if self.verbose:
                print(f"generating plot for visit = {visit}...")
            grid = plt.GridSpec(11, 3, wspace=0.4, hspace=0.4)
            ax = fig.add_subplot(grid[0, 0:2])
            self.drawObsInfo(ax, pfsConfig, visit)
            # self.drawTest(ax, text='obsInfo')
            ax = fig.add_subplot(grid[1, 0:2])
            self.drawAG(ax, visit)
            # self.drawTest(ax, text='AG')

            # pfsMerged panels next
            if self.verbose:
                print("computing merged fluxes...")
            ax = fig.add_subplot(5, 3, 4)
            SN, SNMinWave, SNMaxWave, color, mag = self.drawPfsMerged(ax, pfsConfig, visit)
            self.visits = np.append(self.visits, np.full(len(SN), visit))
            self.fids = np.append(self.fids, pfsConfig.fiberId)
            self.mags = np.append(self.mags, mag)
            self.cols = np.append(self.cols, color)
            self.snrs = np.append(self.snrs, SN)
            self.mags_cat = np.append(
                self.mags_cat,
                np.array(
                    [
                        -2.5 * np.log10(flx[self.psfFluxIndex]) + 31.4
                        if tt == datamodel.TargetType.FLUXSTD
                        else np.nan
                        for tt, flx in zip(pfsConfig.targetType, pfsConfig.psfFlux, strict=False)
                    ]
                ),
            )
            # self.drawTest(ax, text='pfsMerged')
            ax = fig.add_subplot(5, 3, 6)
            self.drawMergedSN(ax, SN, SNMinWave, SNMaxWave)
            # self.drawTest(ax, text='mergedSN')
            ax = fig.add_subplot(5, 3, 5)
            self.drawPfsMergedColor(ax, pfsConfig, color, SN)
            # self.drawTest(ax, text='pfsMerged color')

            # FLUXSTD mag distribution and fluxCal normalization
            ax = fig.add_subplot(5, 3, 3)
            self.drawMagDistrib(ax, pfsConfig)
            # self.drawTest(ax, text='mag distrib')

            if skipFluxCal:
                if saveFigDir is None:
                    fig.show()
                else:
                    fig.savefig(f"{saveFigDir}/fluxCalQA_v{visit}.png", bbox_inches="tight")
                if self.verbose:
                    print("all done")
                continue

            if self.verbose:
                print("computing focal plane normalization...")
            ax = fig.add_subplot(5, 3, 7)
            fluxCal = self.butler.get("fluxCal", visit=visit)
            self.drawFluxCalNorm(ax, pfsConfig, fluxCal)
            # self.drawTest(ax, text='fluxcal')

            # more about the flux calibration vector
            ax = fig.add_subplot(5, 3, 9)
            self.drawFluxCalVector(ax, pfsConfig, fluxCal)
            # self.drawTest(ax, text='fluxcal')
            ax = fig.add_subplot(5, 3, 8)
            self.drawFluxCalVectorColor(ax, pfsConfig, fluxCal)
            # self.drawTest(ax, text='fluxcalcolor')

            # mag and color difference from pfsSingle
            if self.verbose:
                print("computing single fluxes...")
            ax = fig.add_subplot(5, 3, 10)
            mag = self.drawSingle(ax, pfsConfig, visit)
            # self.drawTest(ax, text='single')
            ax = fig.add_subplot(5, 3, 11)
            self.drawSingleColor(ax, pfsConfig, mag)
            # self.drawTest(ax, text='singleColor')

            # example FLUXSTD spectrum
            if self.verbose:
                print("plotting a sample FLUXSTD spectrum...")
            ax = fig.add_subplot(5, 3, 12)
            # with open('tmp1.pickle','wb') as file:
            #    pickle.dump(SN, file)
            # with open('tmp2.pickle','wb') as file:
            #    pickle.dump(mag, file)
            # with open('tmp1.pickle','rb') as file:
            #    SN = pickle.load(file)
            # with open('tmp2.pickle','rb') as file:
            #    mag = pickle.load(file)

            self.drawExampleSpectrum(ax, pfsConfig, visit, SN, mag)
            # self.drawTest(ax, text='spectrum')

            if self.verbose:
                print("plotting color-color diagrams...")
            ax = fig.add_subplot(5, 3, 13)
            if self.refCat == "PS1":
                self.drawTwoColorDiagram(ax, pfsConfig, SN, mag, 0, 1, 2)
                ax.set_xlabel("r - i")
                ax.set_ylabel("g - r")
                ax.set_xlim(-0.05, 0.2)
                ax.set_ylim(0.1, 0.45)
            else:
                self.drawTest(ax, text="refCat is not PS1")

            ax = fig.add_subplot(5, 3, 14)
            if self.refCat == "PS1":
                self.drawTwoColorDiagram(ax, pfsConfig, SN, mag, 1, 2, 3)
                ax.set_xlabel("i - z")
                ax.set_ylabel("r - i")
                ax.set_xlim(-0.1, 0.1)
                ax.set_ylim(-0.05, 0.2)
            else:
                self.drawTest(ax, text="refCat is not PS1")

            ax = fig.add_subplot(5, 3, 15)
            if self.refCat == "PS1":
                self.drawTwoColorDiagram(ax, pfsConfig, SN, mag, 2, 3, 4)
                ax.set_xlabel("z - y")
                ax.set_ylabel("i - z")
                ax.set_xlim(-0.1, 0.1)
                ax.set_ylim(-0.1, 0.1)
            else:
                self.drawTest(ax, text="refCat is not PS1")

            plt.subplots_adjust(hspace=0.40, wspace=0.4, top=0.8, bottom=0.2)
            # fig.tight_layout()

            if saveFigDir is None:
                fig.show()
            else:
                fig.savefig(f"{saveFigDir}/fluxCalQA_v{visit}.png", bbox_inches="tight")
                # plt.close()

            if self.verbose:
                print("all done")


# -------------------------------------------------------------
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


# -------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    # gen2
    # parser.add_argument('rerun')
    # parser.add_argument('calibRoot')
    # parser.add_argument('--repoDir', default='/work/drp')
    parser.add_argument("collections")
    parser.add_argument("visit")
    parser.add_argument("--datastore", default=BUTLER)
    parser.add_argument("--saveFigDir", default=".")
    parser.add_argument("--saveData", default=False, action="store_true")
    parser.add_argument("--skipFluxCal", default=False, action="store_true")
    parser.add_argument("--doAnonymize", default=True, type=str2bool)

    args = parser.parse_args()

    # gen2
    # rerun = os.path.join(args.repoDir, 'rerun', args.rerun)
    # butler = dafPersist.Butler(rerun, calibRoot=args.calibRoot)

    # gen3
    from lsst.daf.butler import Butler

    butler = Butler(args.datastore, collections=args.collections)

    # The opdb on pfsa-db, alongside the qadb, not OpDB's default host db-ics
    opdb = OpDB(host="pfsa-db")
    qadb = QaDB()

    fluxcalqa = FluxCalQA(butler, opdb, qadb, verbose=True, doAnonymize=args.doAnonymize)
    fluxcalqa.plot([int(args.visit)], saveFigDir=args.saveFigDir, skipFluxCal=args.skipFluxCal)
    res = fluxcalqa.results
    for k, v in res.items():
        if len(v) == 0:
            res[k] = [np.nan]

    if args.saveData:
        df = pd.DataFrame(res)
        df.to_csv(os.path.join(args.saveFigDir, f"fluxCalQA_data_v{args.visit}.csv"), index=False)
        df2 = pd.DataFrame(
            {
                "visit": fluxcalqa.visits,
                "fiberId": fluxcalqa.fids,
                "mag": fluxcalqa.mags,
                "color": fluxcalqa.cols,
                "mag_cat": fluxcalqa.mags_cat,
                "SNR": fluxcalqa.snrs,
            }
        )
        df2.to_csv(os.path.join(args.saveFigDir, f"fluxCalQA_data_v{args.visit}_snr.csv"), index=False)


# -------------------------------------------------------------


if __name__ == "__main__":
    main()
