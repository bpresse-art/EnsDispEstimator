# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.14.5
#   kernelspec:
#     display_name: phyocean-2023.11
#     language: python
#     name: phyocean-2023.11
# ---

# +
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as mticker
from matplotlib import ticker
from matplotlib.gridspec import GridSpec

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import seaborn as sns

import numpy as np
import xarray as xr
import pandas as pd

from scipy import signal
from scipy.stats import pearsonr
from scipy.signal import butter, sosfiltfilt

from scipy.ndimage import uniform_filter1d
from tqdm import tqdm

import itertools
import warnings

from sklearn.metrics import root_mean_squared_error

class Context:
    
    """ Plot the first figure (Context)."""

    def __init__(self,dsgs_vel,dsnasg_vel,dsgs_out,dsnasg_out,date="2002-07-12",figsize=(10, 17)):

        # DATASETS

        self.datasets_velocities = {"GS": dsgs_vel,"NASG": dsnasg_vel}
        self.datasets_out        = {"GS": dsgs_out,"NASG": dsnasg_out}

        self.date    = date
        self.figsize = figsize

        # CONFIGURATION

        self.mean_levels  = {"NASG": [-5., -2.5, 0, 2.5, 5, 7.5],"GS": [-10., 0, 10., 20.]}
        self.proj         = {"ortho": ccrs.Orthographic(-45, 25),"plate": ccrs.PlateCarree()}
        self.rows         = ["Member e16","Intrinsic","Horizontal velocities"]
        self.cols         = ["GS", "NASG"]
        self.cmaps        = ["RdBu_r", "cubehelix", "Spectral_r"]
        self.legends      = ["SSH anomaly (cm)","Ensemble spread (cm)","Mean surface\nvelocities " + r"(m.s$^{-1}$)"]
        self.panel_labels = ["(b)", "(c)", "(d)", "(e)", "(f)", "(g)"]
        self.fig          = None
        self.gs           = None

    # =========================
    # LEVELS
    # =========================

    @staticmethod
    def levels(x):

        max_val = np.nanmax(x)
        min_val = np.nanmin(x)

        clim = np.maximum(max_val, abs(min_val))

        if min_val > 0:
            dclim = max_val / 20
            levels = np.arange(0, max_val + 2*dclim, dclim)

        elif min_val < 0:
            dclim = 2 * clim / 20
            levels = np.arange(-clim, clim + dclim, dclim)

        else:
            levels = np.linspace(0, max_val, 21)

        return levels
    
    @staticmethod    
    def vel_norm(ds):
        return (ds.msuoce**2 + ds.msvoce**2)**0.5

    # =========================
    # PREPARE DATA
    # =========================

    def prepare_data(self, rows):

        gs = self.datasets_out["GS"]
        nasg = self.datasets_out["NASG"]

        if rows == "Member e16":
            return {
                "NASG": {"map"         : nasg.ssha_e.isel(ensemble=16).sel(time=self.date, method="nearest") * 100,
                         "mean"        : None,
                         "levels"      : np.unique(np.round(self.levels(nasg.ssha_e.isel(ensemble=16).sel(time=self.date, method="nearest") * 100), 0)),
                         "levels_mean" : None
                        },
                "GS": {"map"         : gs.ssha_e.isel(ensemble=16).sel(time=self.date, method="nearest") * 100,
                       "mean"        : None,
                       "levels"      : np.unique(np.round(self.levels(gs.ssha_e.isel(ensemble=16).sel(time=self.date, method="nearest") * 100), 0)),
                       "levels_mean" : None
                      }
            }

        elif rows == "Intrinsic":

            return {
                "NASG": {"map"         : (nasg.estd * 100).sel(time=self.date, method="nearest"),
                         "mean"        : (nasg.emean * 100).sel(time=self.date, method="nearest"),
                         "levels"      : np.unique(np.round(self.levels((nasg.estd * 100).isel(y=slice(10, -1)).sel(time=self.date, method="nearest")), 1)),
                         "levels_mean" : self.mean_levels["NASG"]
                        },

                "GS": {"map"         : (gs.estd * 100).sel(time=self.date, method="nearest"),
                       "mean"        : (gs.emean * 100).sel(time=self.date, method="nearest"),
                       "levels"      : np.unique(np.round(self.levels((gs.estd * 100).sel(time=self.date, method="nearest")), 0)),
                       "levels_mean" : self.mean_levels["GS"]
                      }
            }

        elif rows == "Horizontal velocities":
            
            result = {}
            for region, ds in self.datasets_velocities.items():
                velocity = self.vel_norm(ds)
                decimals = 3 if region == "NASG" else 2
                result[region] = {
                    "map"         : velocity,
                    "mean"        : None,
                    "levels"      : np.round(np.unique(self.levels(velocity)),decimals),
                    "levels_mean" : None
                }
            return result
        else:
            raise ValueError(f"Unknown case: {rows}")

    # =========================
    # TOP PANEL
    # =========================

    def plot_top_panel(self):

        Cap_Hatteras_pos = (35.1321, -75.3148)

        ax = self.fig.add_subplot(self.gs[0, :],projection=self.proj["ortho"])

        for region, ds in self.datasets_out.items():

            lon = ds.nav_lon.values
            lat = ds.nav_lat.values

            ax.plot(
                [lon[0, 0], lon[0, -1],
                 lon[-1, -1], lon[-1, 0], lon[0, 0]],
                [lat[0, 0], lat[0, -1],
                 lat[-1, -1], lat[-1, 0], lat[0, 0]],
                transform = self.proj["plate"],
                c         = "k",
                linewidth = 3
            )

        ax.scatter(
            Cap_Hatteras_pos[1],
            Cap_Hatteras_pos[0],
            transform=self.proj["plate"],
            c="r",
            edgecolor="k",
            s=150
        )

        ax.text(0.01, 0.65,"Cap Hatteras",
                transform=ax.transAxes,
                fontsize=13,
                bbox=dict(
                    facecolor="white",
                    edgecolor="red",
                    alpha=0.5),
                va="top",
                ha="left"
               )

        ax.set_extent([-80, -12, 23.5, 47.5],crs=self.proj["plate"])

        ax.stock_img()
        ax.coastlines(alpha=1)
        ax.add_feature(cfeature.LAND)
        ax.add_feature(cfeature.OCEAN)

        gl = ax.gridlines(
            crs=self.proj["plate"],
            linewidth=1,
            color="black",
            alpha=0.2,
            linestyle="--"
        )

        gl.ylocator = mticker.FixedLocator(np.arange(-90, 90, 5))
        gl.xlocator = mticker.FixedLocator(np.arange(-180, 180, 10))

        gl.bottom_labels = True
        gl.left_labels = True

        gl.xlabel_style = {"size": 15, "color": "k"}
        gl.ylabel_style = {"size": 15, "color": "k"}

        ax.text(0.01, 0.95,"(a)",
            transform=ax.transAxes,
            fontsize=20,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.75),
            va="top",
            ha="left"
        )

        ax.text(0.1, 0.9,"(a.1) Gulf Stream (GS)",
            transform=ax.transAxes,
            bbox=dict(facecolor="white", alpha=0.75),
            fontsize=15
        )

        ax.text(0.55, 0.625,"(a.2) North Atlantic\nSubtropical Gyre (NASG)",
            transform=ax.transAxes,
            bbox=dict(facecolor="white", alpha=0.75),
            fontsize=15
        )

    # =========================
    # BOTTOM PANELS
    # =========================

    def plot_bottom_panels(self):

        label_idx = 0
        for row, case in enumerate(self.rows):
            raw_data = self.prepare_data(case)
            for col, region in enumerate(self.cols):

                ax = self.fig.add_subplot(self.gs[row + 1, col],projection=self.proj["plate"])
                ds = self.datasets_out[region]
                data = raw_data[region]

                lon = ds.nav_lon
                lat = ds.nav_lat

                cf = ax.contourf(lon,lat,data["map"],cmap=self.cmaps[row],levels=data["levels"])

                if data["levels_mean"] is not None:

                    c = ax.contour(lon,lat,data["mean"],transform=self.proj["plate"],levels=data["levels_mean"],colors="white",alpha=0.75)

                    ax.clabel(c,fmt="%.1f",fontsize=8)

                ax.coastlines(alpha=1)
                ax.add_feature(cfeature.LAND)
                ax.add_feature(cfeature.OCEAN)

                gl = ax.gridlines(crs=self.proj["plate"],linewidth=1,color="black",alpha=0.2,linestyle="--")
                gl.ylocator = mticker.FixedLocator(np.arange(-90, 90, 2.5))
                gl.xlocator = mticker.FixedLocator(np.arange(-180, 180, 5))
                gl.bottom_labels = True
                gl.left_labels = True
                gl.xlabel_style = {"size": 14, "color": "k"}
                gl.ylabel_style = {"size": 14, "color": "k"}

                # Panel label

                ax.text(0.05, 0.95,self.panel_labels[label_idx],
                    transform=ax.transAxes,
                    fontsize=20,
                    fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.75),
                    va="top",
                    ha="left"
                )

                # Date and member

                if row == 0:
                    title = f"{self.date}\nMember 16"
                else:
                    title = f"{self.date}"
                ax.text(0.95, 0.95,title,
                    transform=ax.transAxes,
                    fontsize=12,
                    fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.75),
                    va="top",
                    ha="right"
                )

                # Colorbar

                cb = plt.colorbar(cf,ax=ax,shrink=0.9)

                cb.set_label(self.legends[row],fontsize=14)

                label_idx += 1

    # =========================
    # MAIN PLOT METHOD
    # =========================

    def plot(self, show=True, save=None, dpi=300):

        self.fig = plt.figure(figsize=self.figsize)
        self.gs = self.fig.add_gridspec(4, 2,height_ratios=[1.5, 1, 1, 1],wspace=0.5,hspace=0.15)
        self.plot_top_panel()
        self.plot_bottom_panels()
        if save is not None:
            self.fig.savefig(save,dpi = dpi,bbox_inches = "tight")

        if show:
            plt.show()

        return self.fig
    
    
class PCAnalysis:

    def __init__(self, ds, n_pc=3, projection=None,
                 levels=None, figsize=(15, 9)):

        self.ds = ds
        self.n_pc = n_pc
        self.figsize = figsize

        self.proj = projection or ccrs.PlateCarree()
        self.levels = levels if levels is not None else np.arange(-0.14, 0.16, 0.02)

    # =========================
    # DATA PREPARATION
    # =========================

    def prepare_data(self, row):

        return {
            "time"    : self.ds.time,
            "lon"     : self.ds.nav_lon,
            "lat"     : self.ds.nav_lat,
            "ts"      : self.ds.alpha_e[..., row].T,
            "mean_ts" : np.mean(self.ds.alpha_e[..., row], axis=0),
            "std_ts"  : np.std(self.ds.alpha_e[..., row], axis=0),
            "map"     : self.ds.u[row]
        }

    # =========================
    # TIME SERIES
    # =========================

    def plot_timeseries(self, ax, data, row):

        ax.plot(data["time"], data["ts"], alpha=0.1)

        ax.plot(
            data["time"], data["mean_ts"],
            c="yellow",
            label=r"Ensemble mean ($\alpha_F(t)$)"
        )

        ax.set_ylabel(fr"$\alpha_{row+1}(t,m)$", fontsize=15)
        ax.set_ylim(-4, 4)
        ax.grid()
        ax.legend(loc="upper right", fontsize=12)

        if row == self.n_pc - 1:
            ax.set_xlabel("Time axis", fontsize=15)

    # =========================
    # SPATIAL MAP
    # =========================

    def plot_map(self, ax, data, row):

        cf = ax.contourf(
            data["lon"], data["lat"], data["map"],
            cmap="RdBu_r",
            levels=self.levels,
            transform=ccrs.PlateCarree()
        )

        ax.coastlines(alpha=1)
        
        variance = float(self.ds.exp_variance_ratio[row].values * 100)

        ax.text(
            0.1, 0.1,
            fr"$\lambda$ = {variance:2.2f}%",
            transform=ax.transAxes,
            bbox=dict(facecolor="white", alpha=0.75),
            fontsize=15
        )

        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            linewidth=1,
            color="black",
            alpha=0.2,
            linestyle="--"
        )

        gl.ylocator = mticker.FixedLocator(np.arange(-90, 90, 2.5))
        gl.xlocator = mticker.FixedLocator(np.arange(-180, 180, 5))
        gl.bottom_labels = True
        gl.left_labels = True
        gl.xlabel_style = {"size": 14, "color": "k"}
        gl.ylabel_style = {"size": 14, "color": "k"}

        return cf

    # =========================
    # COMPLETE FIGURE
    # =========================

    def plot(self, save_path=None):

        fig = plt.figure(figsize=self.figsize)

        gs = fig.add_gridspec(
            self.n_pc, 2,
            width_ratios=[15, 5],
            wspace=0.2,
            hspace=0.15
        )

        panel_labels = [f"({chr(97+i)})" for i in range(2*self.n_pc)]

        for row in range(self.n_pc):

            data = self.prepare_data(row)

            # Time series
            ax0 = fig.add_subplot(gs[row, 0])
            self.plot_timeseries(ax0, data, row)

            ax0.text(
                0.01, 0.95, panel_labels[2*row],
                transform=ax0.transAxes,
                fontsize=16, fontweight="bold",
                va="top"
            )

            # Spatial map
            ax1 = fig.add_subplot(gs[row, 1], projection=self.proj)
            cf = self.plot_map(ax1, data, row)

            ax1.text(
                0.01, 0.95, panel_labels[2*row+1],
                transform=ax1.transAxes,
                fontsize=16, fontweight="bold",
                va="top"
            )

            cbar = fig.colorbar(cf, ax=ax1)
            cbar.set_label(fr"$u_{row+1}(x,y)$", fontsize=15)

        plt.tight_layout()

        if save_path is not None:
            fig.savefig(save_path + ".png", dpi=300, bbox_inches="tight")
            # fig.savefig(save_path + ".pdf", dpi=300, bbox_inches="tight")

        plt.show()

        return fig
    
    
    
class CorrelationPlotter:

    def __init__(self,dsgs_out,dsnasg_out,pc_max_corr=10,figsize=(13, 6),cmap="RdBu_r"):

        # DATASETS

        self.datasets = {"GS" : dsgs_out,"NASG" : dsnasg_out}

        # PARAMETERS

        self.pc_max_corr = pc_max_corr
        self.figsize     = figsize
        self.cmap        = cmap

        self.corr_matrices  = {}
        self.std_timeseries = {}

        self.fig = None

    # COMPUTE STANDARD DEVIATIONS

    def compute_std(self):

        for region, ds in self.datasets.items():

            C = ds.C_true.isel(pc_i=slice(0, self.pc_max_corr),pc_j=slice(0, self.pc_max_corr)).values

            # Standard deviation of each principal component
            std = np.sqrt(np.diagonal(C, axis1=1, axis2=2))
            self.std_timeseries[region] = std

        return self.std_timeseries

    # COMPUTE CORRELATION MATRICES

    def compute_correlations(self):

        # Compute standard deviations if necessary
        if not self.std_timeseries:
            self.compute_std()

        for region, std in self.std_timeseries.items():
            n_pc = self.pc_max_corr
            corr = np.zeros((n_pc, n_pc))
            for i in range(n_pc):
                for j in range(n_pc):
                    corr[i, j] = np.corrcoef(std[:, i],std[:, j])[1, 0]
            self.corr_matrices[region] = corr

        return self.corr_matrices

    # =========================
    # PLOT ONE HEATMAP
    # =========================

    def plot_heatmap(self, ax, corr, title):

        h = sns.heatmap(corr,vmin=-1,vmax=1,cmap=self.cmap,annot=True,fmt=".2f",ax=ax,cbar=False)

        ax.set_title(title, fontsize=26)
        ax.set_xlabel("Principal Components",fontsize=22)
        ax.set_ylabel("Principal Components",fontsize=22)

        # Principal component labels
        ticks = np.arange(0.5, self.pc_max_corr + 0.5)
        labels = np.arange(1, self.pc_max_corr + 1)

        ax.set_xticks(ticks, labels)
        ax.set_yticks(ticks, labels)

        # Colorbar
        cbar = self.fig.colorbar(h.collections[0],ax=ax)
        cbar.set_label(r"Correlation ($\rho$)",fontsize=22)

        return ax

    # =========================
    # MAIN PLOT
    # =========================

    def plot(self,show=True,save=None,dpi=300):

        # Compute correlation matrices
        self.compute_correlations()

        # Create figure
        self.fig, axes = plt.subplots(1, 2,figsize=self.figsize)
        # GS
        self.plot_heatmap(ax=axes[0],corr=self.corr_matrices["GS"],title="(a) GS")
        # NASG
        self.plot_heatmap(ax=axes[1],corr=self.corr_matrices["NASG"],title="(b) NASG")

        plt.tight_layout()

        # Save figure
        if save is not None:
            self.fig.savefig(save,dpi=dpi,bbox_inches="tight")
        if show:
            plt.show()

        return self.fig
    
class SnapshotPlotter:

    def __init__(self, dsgs_out, dsnasg_out, dsgs_vel, dsnasg_vel,
                 date="2002-07-12", m_practical=0, points=None,
                 figsize=(13, 7), cmap="cubehelix", velocity_percentile=90):

        self.datasets_out = {"GS": dsgs_out, "NASG": dsnasg_out}
        self.datasets_velocities = {"GS": dsgs_vel, "NASG": dsnasg_vel}

        self.date = date
        self.m_practical = m_practical
        self.figsize = figsize
        self.cmap = cmap
        self.velocity_percentile = velocity_percentile

        self.proj = ccrs.PlateCarree()
        self.transform = ccrs.PlateCarree()
        self.points = points if points is not None else {}

        self.mean_levels = {
            "NASG": [-5., -2.5, 0, 2.5, 5, 7.5],
            "GS": [-10., 0, 10., 20.]
        }

        self.cases = ["OCCIPUT", "Control", "Practical", "Altimetry"]
        self.rows = ["GS", "NASG"]
        self.panel_labels = ["(a)", "(e)", "(b)", "(f)", "(c)", "(g)", "(d)", "(h)"]

        self.fig = None
        self.axes = {}
        self.vmax = {}
        self.cfs = {}

        plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12})

    # =========================
    # COMPUTE MAXIMUM VALUES
    # =========================

    def compute_vmax(self):
        for key, ds in self.datasets_out.items():
            self.vmax[key] = np.nanmax(ds.estd.sel(time=self.date, method="nearest").values) * 100
        return self.vmax

    # =========================
    # PREPARE DATA
    # =========================

    def prepare_data(self, case):
        result = {}

        for key, ds in self.datasets_out.items():

            if case == "OCCIPUT":
                std  = ds.estd.sel(time=self.date, method="nearest")
                mean = ds.emean.sel(time=self.date, method="nearest")

            elif case == "Control":
                std  = ds.epsilon_control.sel(time=self.date, method="nearest")
                mean = ds.emean.sel(time=self.date, method="nearest")

            elif case == "Practical":
                std  = ds.epsilon_practical.sel(time=self.date, method="nearest").isel(member=self.m_practical)
                mean = ds.ssha_emean_kb.sel(time=self.date, method="nearest").isel(ensemble=self.m_practical)

            elif case == "Altimetry":
                std  = ds.epsilon_altimetry.sel(time=self.date, method="nearest")
                mean = ds.ssha_altimetry_kb.sel(time=self.date, method="nearest")

            else:
                raise ValueError(f"Unknown case: {case}")

            result[key] = {"std": std, "mean": mean}

        return result
    
    @staticmethod
    def vel_norm(ds):
        return (ds.msuoce**2 + ds.msvoce**2)**0.5

    # PLOT SNAPSHOT

    def plot_snapshot(self, ax, data, velocity, key):
        levels = np.linspace(0, self.vmax[key], 20)

        cf = ax.contourf(data["lon"], data["lat"], data["std"] * 100,
                         transform=self.transform, cmap=self.cmap, levels=levels)

        v_norm = self.vel_norm(velocity)
        level = [np.nanpercentile(v_norm, q=self.velocity_percentile)]

        c = ax.contour(data["lon"], data["lat"], v_norm, levels=level,
                       colors="k", transform=self.transform)
        ax.clabel(c, inline=True, fmt="%1.2f", use_clabeltext=True)

        if key in self.points:
            p = self.points[key]
            ax.scatter(data["lon"][p["iy"], p["ix"]], data["lat"][p["iy"], p["ix"]],
                       marker="*", c="white", s=120, edgecolors="k",
                       transform=self.transform, zorder=5)

        return cf

    # =========================
    # MAP STYLING
    # =========================

    def style_map(self, ax, col, key):
        gl = ax.gridlines(crs=self.proj, linewidth=1, color="black",
                          alpha=0.2, linestyle="--")

        gl.ylocator = mticker.FixedLocator(np.arange(-90, 90, 5))
        gl.xlocator = mticker.FixedLocator(np.arange(-180, 180, 2.5))
        gl.bottom_labels = True
        gl.xlabel_style = {"size": 15, "color": "k"}
        gl.ylabel_style = {"size": 15, "color": "k"}

        ax.coastlines(alpha=0.5)
        ax.add_feature(cfeature.LAND)

        if col == 0:
            ax.text(-0.5, 0.5, key, transform=ax.transAxes, fontsize=26,
                    rotation=90, va="center")
            gl.left_labels = True
        else:
            gl.left_labels = False

    # =========================
    # COLORBARS
    # =========================

    def plot_colorbars(self):
        cax_gs = self.fig.add_subplot(self.gs[0, 4])
        cax_nasg = self.fig.add_subplot(self.gs[1, 4])

        ticks_gs = np.arange(0, np.round(self.vmax["GS"], 1), 5)
        ticks_nasg = np.arange(0, np.round(self.vmax["NASG"], 1), 0.5)

        cb_gs = self.fig.colorbar(self.cfs["GS"], cax=cax_gs, shrink=0.65, ticks=ticks_gs)
        cb_nasg = self.fig.colorbar(self.cfs["NASG"], cax=cax_nasg, shrink=0.65, ticks=ticks_nasg)

        cb_gs.set_label(r"$\epsilon$(x,y) (cm)", fontsize=18)
        cb_nasg.set_label(r"$\epsilon$(x,y) (cm)", fontsize=18)

    # =========================
    # MAIN PLOT
    # =========================

    def plot(self, show=True, save=None, dpi=300):
        self.compute_vmax()
        self.fig = plt.figure(figsize=self.figsize)

        self.gs = self.fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.05],
                                        wspace=0.15, hspace=0.08)

        label_idx = 0

        for col, case in enumerate(self.cases):
            raw_data = self.prepare_data(case)

            for row, key in enumerate(self.rows):
                ax = self.fig.add_subplot(self.gs[row, col], projection=self.proj)
                ds = self.datasets_out[key]

                data = {
                    "std": raw_data[key]["std"],
                    "mean": raw_data[key]["mean"],
                    "lon": ds.nav_lon,
                    "lat": ds.nav_lat,
                    "mean_levels": self.mean_levels[key]
                }

                cf = self.plot_snapshot(ax, data, self.datasets_velocities[key], key)

                if key not in self.cfs:
                    self.cfs[key] = cf

                ax.text(0.05, 0.95, self.panel_labels[label_idx], transform=ax.transAxes,
                        fontsize=20, fontweight="bold",
                        bbox=dict(facecolor="white", alpha=0.75), va="top", ha="left")

                ax.text(0.95, 0.075, case, transform=ax.transAxes, fontsize=18,
                        bbox=dict(facecolor="white", alpha=0.75), va="bottom", ha="right")

                self.style_map(ax, col, key)
                self.axes[(case, key)] = ax
                label_idx += 1

        self.plot_colorbars()

        self.fig.suptitle(f"Date = {self.date}", fontsize=28, y=0.95)
        plt.subplots_adjust(hspace=0.55)

        if save is not None:
            self.fig.savefig(save, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()

        return self.fig
    
    
class FrequencyPlotter:

    def __init__(self, dsgs_out, dsnasg_out, sampling_days=5, periods=(18, 72),
                 order=5, figsize=(10, 15), bins=200, cmap="Spectral_r"):

        self.datasets      = {"GS": dsgs_out, "NASG": dsnasg_out}
        self.sampling_days = sampling_days
        self.order         = order
        self.figsize       = figsize
        self.bins          = bins
        self.cmap          = cmap

        self.ts            = sampling_days * 86400
        self.fs            = 1 / self.ts

        self.t_range = np.array([
            [np.nan, periods[0]],
            [periods[0], periods[1]],
            [periods[1], np.nan]
        ]) * self.ts

        self.freq_range = 1 / self.t_range
        self.bands = ["All frequencies", "< 3m", "3m – 1y", "> 1y"]

        self.band_labels = [
            ["(a) ", "(b) "], ["(c) ", "(d) "],
            ["(e) ", "(f) "], ["(g) ", "(h) "]
        ]

        self.filtered = {}
        self.data     = {}
        self.scores   = {}
        self.fig      = None
        self.axes     = None

    # =========================
    # RMSE
    # =========================

    @staticmethod
    def rmse(x, y):
        return np.sqrt(np.nanmean((x - y)**2)) * 100

    # =========================
    # BUTTERWORTH FILTER
    # =========================

    def butter_filter(self, data, cutoff, btype="low"):
        sos = butter(self.order, cutoff, btype=btype, fs=self.fs, output="sos")
        return sosfiltfilt(sos, data, axis=0)

    def apply_filters(self, data):
        return {
            "All frequencies": data,
            "< 3m"    : self.butter_filter(data, self.freq_range[0, 1], "high"),
            "3m – 1y" : self.butter_filter(data, [self.freq_range[1, 1], self.freq_range[1, 0]], "bandpass"),
            "> 1y"    : self.butter_filter(data, self.freq_range[2, 0], "low")
        }

    # FILTER DATASETS

    def filter_datasets(self):
        for region, ds in self.datasets.items():
            self.filtered[region] = {
                "control": self.apply_filters(ds.epsilon_control.values),
                "occiput": self.apply_filters(ds.estd.values)
            }
        return self.filtered

    # EXTRACT T1

    def prepare_data(self):
        if not self.filtered:
            self.filter_datasets()

        for region, ds in self.datasets.items():
            self.data[region] = {
                "control": [self.filtered[region]["control"][b][ds.t1].ravel() for b in self.bands],
                "occiput": [self.filtered[region]["occiput"][b][ds.t1].ravel() for b in self.bands]
            }
        return self.data

    # COMPUTE STATISTICS
    def compute_statistics(self, occ, ctrl):
        good = np.isfinite(occ) & np.isfinite(ctrl)

        if good.sum() < 2:
            return np.nan, np.nan, np.nan, good

        r, p = pearsonr(occ[good], ctrl[good])
        rms = root_mean_squared_error(occ[good], ctrl[good]) * 100

        return r, p, rms, good

    # PLOT ONE PANEL

    def plot_panel(self, ax, occ, ctrl, band, region, label):
        occ  = occ * 100
        ctrl = ctrl * 100

        vmin = min(np.nanmin(occ), np.nanmin(ctrl))
        vmax = max(np.nanmax(occ), np.nanmax(ctrl))

        r, p, rms, good = self.compute_statistics(occ, ctrl)

        h = ax.hist2d(occ[good], ctrl[good], bins=self.bins, cmap=self.cmap,
                      norm=mpl.colors.LogNorm(), cmin=1)

        ax.text(0.05, 0.97, label + band, transform=ax.transAxes,
                ha="left", va="top", fontsize=14, fontweight="bold")

        ax.text(0.95, 0.05, rf"$\rho={r:.2f}$", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=14,
                bbox=dict(facecolor="white", alpha=0.65, edgecolor="black", boxstyle="round"))

        ax.set_title(region, fontsize=20)
        ax.set_xlabel(r"$\epsilon$ - OCCIPUT", fontsize=16)
        ax.set_ylabel(r"$\hat{\epsilon}$ - Control", fontsize=16)

        if band in ["All frequencies", "> 1y"]:
            vmin = 0
            vmax *= 1.05

        ax.plot([vmin, vmax], [vmin, vmax], "--", color="k", lw=2, label="y=x")
        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)
        ax.grid(True)

        cbar = self.fig.colorbar(h[3], ax=ax)
        cbar.set_label("Count", fontsize=16)

        return {"r": r, "p": p, "rmse": rms, "n": good.sum()}

    # =========================
    # MAIN PLOT
    # =========================

    def plot(self, show=True, save=None, dpi=300):
        self.filter_datasets()
        self.prepare_data()

        self.fig, self.axes = plt.subplots(4, 2, figsize=self.figsize)
        self.scores = {}

        for i, band in enumerate(self.bands):
            for j, region in enumerate(["GS", "NASG"]):
                ax = self.axes[i, j]
                occ = self.data[region]["occiput"][i]
                ctrl = self.data[region]["control"][i]

                scores = self.plot_panel(ax, occ, ctrl, band, region, self.band_labels[i][j])
                self.scores[(region, band)] = scores

        plt.tight_layout()

        if save is not None:
            self.fig.savefig(save, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()

        return self.fig


    
class TimeSeriesPlotter:

    def __init__(self,dsgs_out,dsnasg_out,points=None,window=73,figsize=(10, 5),color_cycle=None):

        # DATASETS

        self.datasets = {"GS" : dsgs_out,"NASG" : dsnasg_out}

        # SNAPSHOT LOCATIONS

        if points is None:
            self.points = {"NASG": {"iy": 20, "ix": 13},"GS": {"iy": 49, "ix": 28}}

        else:
            self.points = points

        # =========================
        # PARAMETERS
        # =========================

        self.window = window
        self.figsize = figsize

        if color_cycle is None:
            self.colors = ['#377eb8', '#ff7f00', '#4daf4a',
                           '#984ea3', '#a65628','#dede00',
                           '#999999', '#e41a1c', '#f781bf']
                        
        else:
            self.colors = color_cycle

        self.fig  = None
        self.axes = None

        # Labels and colors
        self.variables = {"OCCIPUT":
                          {"variable" : "estd","color": 0},
                          "Control" : {
                              "variable" : "epsilon_control",
                              "color"    : 1
                          },
                          "Practical" : {
                              "variable" : "epsilon_practical",
                              "color"    : 2
                          },
                          "Altimetry" : {
                              "variable" : "epsilon_altimetry",
                              "color"    : 3
                          }
                         }

    # =========================
    # PLOT ONE TIMESERIES
    # =========================

    def plot_timeseries(self,ax,ds_out,iy,ix,title_label,window=None,lw=None):

        if window is None:
            window = self.window

        time = ds_out.time

        # =========================
        # SMOOTHING
        # =========================

        estd_smooth = (ds_out.estd[:, iy, ix].rolling(time=window, center=True).mean())

        vmax_std = np.nanmax(estd_smooth.values) * 100
        vmin_std = np.nanmin(estd_smooth.values) * 100

        epsilon_control_smooth   = (ds_out.epsilon_control[:, iy, ix].rolling(time=window, center=True).mean())
        epsilon_practical_smooth = (ds_out.epsilon_practical[0, :, iy, ix].rolling(time=window, center=True).mean())
        epsilon_alti_smooth      = (ds_out.epsilon_altimetry[:, iy, ix].rolling(time=window, center=True).mean())

        # =========================
        # PLOTTING
        # =========================

        # Control
        ax.plot(time[ds_out.t0],epsilon_control_smooth[ds_out.t0] * 100,c=self.colors[1],lw=lw,linestyle="--")
        ax.plot(time[ds_out.t1],epsilon_control_smooth[ds_out.t1] * 100,c=self.colors[1],lw=lw,label="Control")

        # Practical
        ax.plot(time[ds_out.t0],epsilon_practical_smooth[ds_out.t0] * 100,c=self.colors[2],lw=lw,linestyle="--")
        ax.plot(time[ds_out.t1],epsilon_practical_smooth[ds_out.t1] * 100,c=self.colors[2],lw=lw,label="Practical")

        # Altimetry
        ax.plot(time[ds_out.t0],epsilon_alti_smooth[ds_out.t0] * 100,c=self.colors[3],lw=lw,linestyle="--")
        ax.plot(time[ds_out.t1],epsilon_alti_smooth[ds_out.t1] * 100,c=self.colors[3],lw=lw,label="Altimetry")

        # OCCIPUT
        ax.plot(time[ds_out.t0],estd_smooth[ds_out.t0] * 100,c=self.colors[0],lw=lw,linestyle="--")
        ax.plot(time[ds_out.t1],estd_smooth[ds_out.t1] * 100,c=self.colors[0],lw=lw,label="OCCIPUT")

        # =========================
        # AXIS CONFIGURATION
        # =========================

        ax.set_ylabel(r"$\epsilon$(t) (cm)",fontsize=16)

        ax.grid()

        # Vertical limits
        if title_label == "GS":
            text = "(a) GS"
            ax.set_ylim(vmin_std * 0.8,vmax_std * 1.20)

        else:

            text = "(b) NASG"
            ax.set_ylim(vmin_std * 0.6,vmax_std * 1.20)

        # Panel label
        ax.text(0.02, 0.92,text,
            transform  = ax.transAxes,
            fontsize   = 20,
            fontweight = "bold",
            va         = "top"
        )

        # Geographic coordinates
        lat = ds_out.nav_lat[iy, ix].values
        lon = ds_out.nav_lon[iy, ix].values

        ax.text(0.95, 0.92,f"{lat:2.2f}°N, {-lon:2.2f}°W",
            transform  = ax.transAxes,
            va         = "top",
            ha         = "right",
            fontweight = "bold",
            fontsize   = 14
        )

        return ax

    # =========================
    # MAIN PLOT
    # =========================

    def plot(self,show=True,save=None,dpi=300,legend=True):

        # Figure
        self.fig = plt.figure(figsize=self.figsize)
        gs = self.fig.add_gridspec(2, 1)

        # Axes
        ax0 = self.fig.add_subplot(gs[0])
        ax1 = self.fig.add_subplot(gs[1],sharex=ax0)

        self.axes = {"GS": ax0,"NASG": ax1}

        # GS
        self.plot_timeseries(ax=ax0,ds_out=self.datasets["GS"],iy=self.points["GS"]["iy"],ix=self.points["GS"]["ix"],title_label="GS")

        # NASG
        self.plot_timeseries(ax=ax1,ds_out=self.datasets["NASG"],iy=self.points["NASG"]["iy"],ix=self.points["NASG"]["ix"],title_label="NASG")

        # =========================
        # LABELS AND LEGEND
        # =========================

        ax1.set_xlabel("Time axis",fontsize=16)

        if legend:

            ax0.legend(loc="upper center",fontsize=12,ncol=2)

        # =========================
        # SAVE FIGURE
        # =========================

        plt.tight_layout()

        if save is not None:
            self.fig.savefig(save,dpi=dpi,bbox_inches="tight")
        if show:
            plt.show()

        return self.fig


class PSDSpectralPlotter:

    def __init__(self, dsgs_out, dsnasg_out, fs=None, sampling_days=5,
                 nperseg=256, member=0, figsize=(9, 5), cmap=None):

        self.datasets             = {"GS": dsgs_out, "NASG": dsnasg_out}
        self.fs                   = fs if fs is not None else 1 / (sampling_days * 86400)
        self.nperseg, self.member = nperseg, member
        self.figsize              = figsize
        self.cmap                 = cmap if cmap is not None else ['#377eb8', '#ff7f00', '#4daf4a',
                                                                   '#984ea3', '#a65628','#dede00',
                                                                   '#999999', '#e41a1c', '#f781bf']
        self.regions              = ["GS", "NASG"]
        self.experiments          = ["OCCIPUT", "Control", "Practical", "Altimetry"]
        self.data, self.psd_3d    = {}, {}
        self.fig, self.axes       = None, None
        self.seconds_per_month    = 86400 * 365.25 / 12

    # COMPUTE PSD

    def compute_psd_3d(self, da, time_dim="t1"):
        n_time = da.sizes[time_dim]
        f_dummy, _ = signal.welch(np.zeros(n_time), fs=self.fs, nperseg=self.nperseg)

        psd = xr.apply_ufunc(
            lambda arr: signal.welch(arr, fs=self.fs, nperseg=self.nperseg, scaling="density", axis=-1)[1],da, input_core_dims=[[time_dim]], output_core_dims=[["frequency"]]
        )
        return psd.assign_coords(frequency=f_dummy)

    # CONVERT TO CYCLES PER MONTH

    def convert_cpw(self, da):
        psd_3d = self.compute_psd_3d(da)
        freq_cpw = psd_3d.frequency * self.seconds_per_month
        psd_cpw = psd_3d / self.seconds_per_month

        with np.errstate(divide="ignore", invalid="ignore"):
            period_w = 1.0 / freq_cpw

        psd_cpw = psd_cpw.assign_coords(period=period_w)
        psd_cpw = psd_cpw.where(np.isfinite(psd_cpw.period))
        psd_cpw.frequency.attrs["units"] = "cycles per month"
        psd_cpw.period.attrs["units"] = "months"
        psd_cpw.attrs["units"] = f"({psd_3d.attrs.get('units', 'var')}) / cpm"

        return psd_cpw

    # PREPARE DATA

    def prepare_data(self):
        for region, ds in self.datasets.items():
            self.data[region] = {
                "OCCIPUT"   : ds.estd.isel(time=ds.t1).load(),
                "Control"   : ds.epsilon_control.isel(time=ds.t1).load(),
                "Practical" : ds.epsilon_practical.isel(time=ds.t1).isel(member=self.member).load(),
                "Altimetry" : ds.epsilon_altimetry.isel(time=ds.t1).load()
            }
        return self.data

    # COMPUTE ALL PSD

    def compute_all_psd(self):
        if not self.data:
            self.prepare_data()

        self.psd_3d = {}
        for region in self.regions:
            self.psd_3d[region] = {}
            for exp in self.experiments:
                self.psd_3d[region][exp] = self.convert_cpw(self.data[region][exp])

        return self.psd_3d

    # PLOT ONE REGION

    def plot_region(self, ax, region):
        for k, exp in enumerate(self.experiments):
            da_plot = self.psd_3d[region][exp].mean(["x", "y"], skipna=True)
            da_plot.plot(ax=ax, x="period", xscale="log", yscale="log",
                         xincrease=True, label=exp, color=self.cmap[k])

        ax.set_title(f"({chr(97 + self.regions.index(region))}) {region}", fontsize=14)
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(loc="lower right")
        ax.set_xticks([1, 5, 12, 24], ["1 month", "6 months", "1 year", "2 years"], rotation=25)
        ax.set_xlabel("Period", fontsize=14)
        ax.set_ylabel("PSD Density", fontsize=14)

    # MAIN PLOT

    def plot(self, show=True, save=None, dpi=300):
        self.compute_all_psd()
        self.fig, self.axes = plt.subplots(1, 2, figsize=self.figsize, sharex=True, sharey=True)

        for i, region in enumerate(self.regions):
            self.plot_region(self.axes[i], region)

        plt.tight_layout()

        if save is not None:
            self.fig.savefig(save, dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()

        return self.fig

class StatisticalComparison:

    def __init__(self, dsgs_out, dsnasg_out, t_init_aviso=1022,
                 fs=None, freq_range=None, order=5):

        self.datasets = {"GS": dsgs_out, "NASG": dsnasg_out}
        self.t_init_aviso = t_init_aviso
        self.fs = fs
        self.freq_range = freq_range
        self.order = order

        self.cases = {
            "Control"   : lambda ds: ds.epsilon_control.values[self.t_init_aviso:],
            "Practical" : lambda ds: ds.epsilon_practical[0].values[self.t_init_aviso:],
            "Altimetry" : lambda ds: ds.epsilon_altimetry.values[self.t_init_aviso:]
        }

        self.results = None

    # STATISTICAL METRICS

    @staticmethod
    def rmse(x, y):
        return np.sqrt(np.nanmean((x - y)**2))

    @classmethod
    def nrmse(cls, x, y):
        return cls.rmse(x, y) / np.nanmean(y)

    @staticmethod
    def correlation(x, y):
        if len(x) < 2:
            return np.nan
        return pearsonr(x, y)[0]

    # FILTERING

    def butter_filter(self, data, cutoff, btype="low"):
        sos = butter(self.order, cutoff, btype=btype, fs=self.fs, output="sos")
        return sosfiltfilt(sos, data, axis=0)

    def apply_filters(self, data):
        return {
            "All frequencies": data,
            "< 3m": self.butter_filter(data, self.freq_range[0, 1], "high"),
            "3m – 1y": self.butter_filter(data, [self.freq_range[1, 1], self.freq_range[1, 0]], "bandpass"),
            "> 1y": self.butter_filter(data, self.freq_range[2, 0], "low")
        }

    def filter_data(self, data):
        if self.fs is None or self.freq_range is None:
            raise ValueError("fs and freq_range must be defined.")
        return self.apply_filters(data)

    # COMPUTE STATISTICS

    def compute_statistics(self, x, y):
        good = np.isfinite(x) & np.isfinite(y)
        x, y = x[good], y[good]

        if len(x) < 2:
            return {"Correlation": np.nan, "RMSE": np.nan, "NRMSE": np.nan, "N": len(x)}

        r = self.correlation(x, y)
        rms = self.rmse(x, y) * 100
        nrms = self.nrmse(x, y) * 100

        return {
            "Correlation": np.round(r, 2),
            "RMSE": np.round(rms, 2),
            "NRMSE": np.round(nrms, 2) if np.isfinite(nrms) and abs(nrms) < 100 else ">100%",
            "N": len(x)
        }

    # COMPUTE ALL RESULTS

    def compute(self):
        results = []

        for dataset_name, ds in self.datasets.items():
            estd = ds.estd.values
            estd_bands = self.filter_data(estd)

            for case_name, get_signal in self.cases.items():
                signal_data = get_signal(ds)
                signal_bands = self.filter_data(signal_data)

                for band in estd_bands:
                    x = signal_bands[band][-ds.t1.size:].ravel()
                    y = estd_bands[band][-ds.t1.size:].ravel()

                    stats = self.compute_statistics(x, y)

                    results.append({
                        "Dataset": dataset_name,
                        "Case": case_name,
                        "Band": band,
                        **stats
                    })

        self.results = pd.DataFrame(results)
        return self.results

    # DISPLAY RESULTS

    def display(self, round_digits=2):
        if self.results is None:
            self.compute()
        return self.results

    
class ProjectionCoefficientPlotter:

    def __init__(self, dsgs_out, dsnasg_out, dsgs_vel, dsnasg_vel,
                 mode="control", nb_plots=5, figsize=(20, 7),
                 cmap="RdBu_r", dpi=300):

        self.datasets = {"GS": dsgs_out, "NASG": dsnasg_out}
        self.velocities = {"GS": dsgs_vel, "NASG": dsnasg_vel}
        self.mode = mode
        self.nb_plots = nb_plots
        self.figsize = figsize
        self.cmap = cmap
        self.dpi = dpi
        self.proj = ccrs.PlateCarree()

        self.rows = ["GS", "NASG"]
        self.panel_labels = ["(a)", "(f)", "(b)", "(g)", "(c)", "(h)", "(d)", "(i)", "(e)", "(j)"]

        self.fig = None
        self.axes = None
        self.coefficients = {}
        self.intercepts = {}

    # =========================
    # NICE TICKS
    # =========================

    @staticmethod
    def nice_ticks(clim, nticks=5):
        if not np.isfinite(clim) or clim == 0:
            clim = 1e-10

        exp = np.floor(np.log10(clim))
        base = clim / 10**exp

        if base <= 1: nice = 1
        elif base <= 2: nice = 2
        elif base <= 4: nice = 4
        elif base <= 6: nice = 6
        elif base <= 8: nice = 8
        else: nice = 10

        vmax = nice * 10**exp
        return vmax, np.linspace(-vmax, vmax, nticks)
    
    @staticmethod    
    def vel_norm(ds):
        return (ds.msuoce**2 + ds.msvoce**2)**0.5

    # =========================
    # PREPARE DATA
    # =========================

    @staticmethod
    def prepare(ds):
        mask = ~np.isnan(ds.estd.mean("time").values)
        iy, ix = np.where(mask)
        y = ds.estd.values**2
        y = y[ds.t1][:, mask]
        return mask, iy, ix, y

    # =========================
    # COMPUTE PROJECTION
    # =========================

    def prj_fast(self, ds, y, mask, ipc):
        if self.mode == "control":
            x = ds.C_hat_control[ds.t1, ipc, ipc].values * ds.scaled_factor[ipc].values
        elif self.mode == "practical":
            x = ds.C_hat_practical[0, ds.t1, ipc, ipc].values * ds.scaled_factor[ipc].values
        elif self.mode == "benchmark":
            x = ds.C_true[ds.t1, ipc, ipc].values * ds.scaled_factor[ipc].values
        else:
            raise ValueError("mode must be 'control', 'practical' or 'benchmark'")

        xm, ym = np.nanmean(x), np.nanmean(y)
        xc, yc = x - xm, y - ym

        a = np.nansum(xc[:, None] * yc, axis=0) / (xc @ xc)
        b = ym - a * xm

        A, B = np.full(mask.shape, np.nan), np.full(mask.shape, np.nan)
        A[mask], B[mask] = a, b

        return A, B

    # =========================
    # CARTOPY FEATURES
    # =========================

    def cartopy_features(self, ax):
        ax.coastlines(alpha=0.5)
        ax.add_feature(cfeature.LAND)

        gl = ax.gridlines(crs=self.proj, linewidth=1, color="black",
                          alpha=0.2, linestyle="--")
        gl.ylocator = mticker.FixedLocator(np.arange(-90, 90, 5))
        gl.xlocator = mticker.FixedLocator(np.arange(-180, 180, 2.5))
        gl.bottom_labels = True
        gl.left_labels = True
        gl.xlabel_style = {"size": 15, "color": "k"}
        gl.ylabel_style = {"size": 15, "color": "k"}

        return gl

    # =========================
    # PLOT ONE PANEL
    # =========================

    def plot_panel(self, ax, label, ipc, panel_label):
        ds = self.datasets[label]
        lon, lat = ds.nav_lon, ds.nav_lat

        mask, iy, ix, y = self.prepare(ds)
        A, B = self.prj_fast(ds, y, mask, ipc)

        self.coefficients.setdefault(label, {})[ipc] = A
        self.intercepts.setdefault(label, {})[ipc] = B

        clim = np.nanmax(np.abs(A))
        vmax, ticks = self.nice_ticks(clim)
        levels = np.linspace(-vmax, vmax, 20)

        cf = ax.contourf(lon, lat, A, cmap=self.cmap, levels=levels,
                         transform=self.proj, extend="both")

        v_norm = self.vel_norm(self.velocities[label])
        level = [np.nanpercentile(v_norm, 90)]

        c = ax.contour(lon, lat, v_norm, levels=level, colors="k",
                       transform=self.proj)
        ax.clabel(c, inline=True, fmt="%1.2f", use_clabeltext=True)

        ax.text(0.05, 0.97, panel_label, transform=ax.transAxes,
                ha="left", va="top", fontsize=16, fontweight="bold")

        gl = self.cartopy_features(ax)
        cbformat = ticker.ScalarFormatter(useMathText=True)
        cbformat.set_scientific(True)
        cbformat.set_powerlimits((0, 0))

        cbar = self.fig.colorbar(cf, ax=ax, shrink=1, format=cbformat,
                                 aspect=20, pad=0.05, ticks=ticks)
        cbar.update_ticks()
        cbar.set_label(fr"$\hat{{a}}_{ipc+1}(x,y)$", fontsize=16, labelpad=-5)

        return cf, gl

    # MAIN PLOT

    def plot(self, save=None, show=True):
        self.fig = plt.figure(figsize=self.figsize)
        gs = self.fig.add_gridspec(
            2, self.nb_plots+1,
            width_ratios=[1]*self.nb_plots+[0.05],
            hspace=0.2, wspace=0.25
        )

        self.axes = {}
        k = 0

        for col in range(self.nb_plots):
            for row, label in enumerate(self.rows):
                ax = self.fig.add_subplot(gs[row, col], projection=self.proj)
                cf, gl = self.plot_panel(ax, label, col, self.panel_labels[k])
                self.axes[(label, col)] = ax

                if col == 0:
                    ax.text(-0.5, 0.5, label, transform=ax.transAxes,
                            fontsize=26, rotation=90, va="center")
                    gl.left_labels = True

                k += 1

        if save is not None:
            self.fig.savefig(save, dpi=self.dpi, bbox_inches="tight")

        if show:
            plt.show()

        return self.fig

    
class CorrelationAnalysis:

    def __init__(self, ds_gs, ds_nasg, subset=10, selection_size=100, window=None, batch_size=256, rng=42, color_cycle=None):
        self.ds_gs          = ds_gs
        self.ds_nasg        = ds_nasg
        self.subset         = subset
        self.selection_size = selection_size
        self.window         = window
        self.batch_size     = batch_size
        self.rng            = rng
        self.color_cycle    = color_cycle if color_cycle is not None else plt.rcParams["axes.prop_cycle"].by_key()["color"]
        self.results        = {}

    # =========================================================
    # Filtering
    # =========================================================

    @staticmethod
    def filtering(ds, window):
        variables = ["estd", "epsilon_control", "epsilon_practical", "epsilon_altimetry"]
        return tuple(ds[var].rolling(time=window, center=True).mean() for var in variables)

    @staticmethod
    def rolling_mean(x, window):
        """x.shape = (time, y, x)"""
        y = uniform_filter1d(x.astype(np.float64, copy=False), size=window, axis=0, mode="nearest")
        pad_left = window // 2
        pad_right = window - 1 - pad_left
        if pad_left:
            y[:pad_left] = np.nan
        if pad_right:
            y[-pad_right:] = np.nan
        return y

    # =========================================================
    # Pearson correlation
    # =========================================================

    @staticmethod
    def pearson_vectorized(X, y):
        X = np.asarray(X).reshape(X.shape[0], -1)
        y = np.asarray(y).ravel()

        if X.shape[1] != y.size:
            raise ValueError(f"Dimensions incompatibles : X={X.shape}, y={y.shape}")

        mask = np.isfinite(X) & np.isfinite(y[None, :])
        n = mask.sum(axis=1)
        X_clean = np.where(mask, X, 0.0)
        y_clean = np.where(mask, y[None, :], 0.0)

        sum_x = X_clean.sum(axis=1)
        sum_y = y_clean.sum(axis=1)
        sum_x2 = (X_clean**2).sum(axis=1)
        sum_y2 = (y_clean**2).sum(axis=1)
        sum_xy = (X_clean * y_clean).sum(axis=1)

        n_safe = np.maximum(n, 1)
        numerator = sum_xy - sum_x * sum_y / n_safe
        denominator = np.sqrt((sum_x2 - sum_x**2 / n_safe) * (sum_y2 - sum_y**2 / n_safe))

        corr = np.full(X.shape[0], np.nan)
        valid = (n >= 2) & (denominator > 0)
        corr[valid] = numerator[valid] / denominator[valid]

        return corr

    # =========================================================
    # Correlation: random subsets of members
    # =========================================================

    def correlation_poorman(self, ds_out, window=None, selection_size=None, rng=None):
        subset = self.subset
        if selection_size is None:
            selection_size = self.selection_size
        if window is None:
            window = self.window

        rng = np.random.default_rng(self.rng if rng is None else rng)
        ssha_e = ds_out.ssha_e.values
        t1 = ds_out.t1.values

        estd = ds_out.estd
        if window is not None:
            estd = estd.rolling(time=window, center=True).mean()
        estd = estd[t1].values.ravel()

        corr = np.full((selection_size, subset), np.nan)
        n_pool = min(50, subset)

        for no in tqdm(range(3, subset + 1)):
            for iteration in range(selection_size):
                rolls = rng.integers(0, n_pool, size=no)
                x = np.std(ssha_e[rolls], axis=0)

                if window is not None:
                    x = self.rolling_mean(x, window)

                x = x[t1].ravel()
                corr[iteration, no - 1] = self.pearson_vectorized(x[None, :], estd)[0]

        return corr

    # =========================================================
    # Correlation: combinations of practical predictions
    # =========================================================

    def correlation_multi_predictions(self, ds_out, window=None, selection_size=None, batch_size=None):
        subset = self.subset
        if selection_size is None:
            selection_size = self.selection_size
        if window is None:
            window = self.window
        if batch_size is None:
            batch_size = self.batch_size

        estd = ds_out.estd
        estd_p = ds_out.epsilon_practical

        if window is not None:
            estd = estd.rolling(time=window, center=True).mean()
            estd_p = estd_p.rolling(time=window, center=True).mean()

        estd = estd[ds_out.t1].values.ravel()
        estd_p = estd_p[:, ds_out.t1].values

        corr = np.full((selection_size, subset), np.nan)

        for no in tqdm(range(1, subset + 1)):
            comb = itertools.combinations(range(subset), no)
            iteration = 0

            while iteration < selection_size:
                batch = list(itertools.islice(comb, min(batch_size, selection_size - iteration)))
                if not batch:
                    break

                indices = np.asarray(batch)
                X = np.nanmean(estd_p[indices], axis=1)

                corr[iteration:iteration + len(batch), no - 1] = self.pearson_vectorized(X, estd)
                iteration += len(batch)

        return corr

    # =========================================================
    # Run all analyses
    # =========================================================

    def run_analysis(self):
        datasets = {"gs": self.ds_gs, "nasg": self.ds_nasg}

        for name, ds in datasets.items():
            print(f"\nProcessing {name.upper()}...")
            self.results[f"poorman_{name}"] = self.correlation_poorman(ds)
            self.results[f"practical_{name}"] = self.correlation_multi_predictions(ds)

        return self.results

    # =========================================================
    # Plotting
    # =========================================================

    def plot_panel(self, ax, size, corr_practical, corr_poorman, title="", text="", ylim=None, show_ylabel=True):
        x = np.arange(size)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean_poorman = np.nanmean(corr_poorman, axis=0)
            std_poorman = np.nanstd(corr_poorman, axis=0)
            mean_practical = np.nanmean(corr_practical, axis=0)
            std_practical = np.nanstd(corr_practical, axis=0)

        ax.scatter(x, mean_poorman, s=100, lw=3, marker=".", label="Subsets estimates", c=self.color_cycle[0])
        ax.scatter(x, mean_practical, s=100, lw=3, marker=".", label="Practical", c=self.color_cycle[2])

        ax.errorbar(x, mean_poorman, xerr=np.zeros(x.size), yerr=std_poorman, capsize=10, elinewidth=2, capthick=2, dash_capstyle="butt", ecolor=self.color_cycle[0], marker=".", markersize=5, mec=self.color_cycle[0], mfc=self.color_cycle[0], linestyle="none")
        ax.errorbar(x, mean_practical, xerr=np.zeros(x.size), yerr=std_practical, capsize=10, elinewidth=2, capthick=2, dash_capstyle="butt", ecolor=self.color_cycle[2], marker=".", markersize=5, mec=self.color_cycle[2], mfc=self.color_cycle[0], linestyle="none")

        ax.text(0.05, 0.9, text, weight="bold", fontsize=16, transform=ax.transAxes)

        ax.set_title(title, fontsize=22)
        ax.set_xlabel("Number of members", fontsize=15)
        if show_ylabel:
            ax.set_ylabel("Correlation", fontsize=15)

        ax.set_xticks(x, x + 1)
        ax.grid()

        if ylim is not None:
            ax.set_ylim(*ylim)
            ticks = np.arange(ylim[0], ylim[1], 0.05).astype(np.float32)
            ax.set_yticks(ticks, ticks)

    # =========================================================
    # Plot all results
    # =========================================================

    def plot_results(self, filename=None, dpi=300):
        if not self.results:
            raise RuntimeError("Run run_analysis() before plotting results.")

        fig = plt.figure(figsize=(10, 4))
        gs = fig.add_gridspec(1, 2)

        ax0 = fig.add_subplot(gs[0, 0])
        self.plot_panel(ax0, self.subset, self.results["practical_gs"], self.results["poorman_gs"], title="(a) GS", text=" ", ylim=(0.6, 1.0))

        ax1 = fig.add_subplot(gs[0, 1])
        self.plot_panel(ax1, self.subset, self.results["practical_nasg"], self.results["poorman_nasg"], title="(b) NASG", text=" ", ylim=(0.25, 0.7))

        ax0.legend(fontsize=12, loc="lower right", ncols=1)
        plt.tight_layout()
        
        if filename is not None:
            fig.savefig(f"{filename}.png", dpi=dpi, bbox_inches="tight")

        plt.show()
        return fig

    # =========================================================
    # Complete workflow
    # =========================================================

    def run(self, filename=None):
        self.run_analysis()
        fig = self.plot_results(filename=filename)
        return self.results, fig

