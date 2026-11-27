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
__author__ = "Benoît Presse"
__version__ = "1.0"
__date__ = "2026-11-23"
__maintainer__ = "Benoît Presse"
__email__ = "benoit.presse@univ-brest.fr"


import os
import xarray as xr
from scipy.interpolate import griddata
from scipy.spatial import QhullError
from tqdm import tqdm
import numpy as np
from dask.diagnostics import ProgressBar


class Data:

    def __init__(
        self,
        rep="/data0/user/sclose/OCCIPUT_tiles/",
        file="gulfstream/AVISO_fakeemean_gs_1993_2017.nc",
        period=slice("1979-01-01", "2013-01-10")
    ):
        self.paths  = os.path.join(rep, file)
        self.period = period

    def preprocess(self, ds):
        """Select the desired time period based on the name of the time variable"""

        if "time_counter" in ds.coords:
            return ds.sel(time_counter = self.period)

        elif "time" in ds.coords:
            return ds.sel(time = self.period)

        return ds

    def call(self, period = None, **kwargs):
        """Calls the datasets"""
        if period is not None:
            self.period = period

        return xr.open_mfdataset(
            self.paths,
            preprocess = self.preprocess,
            **kwargs
        )
    

class Interpolation:
    """This class interpolates and regrids data on the same aligned grid as the OCCIPUT ensemble."""

    def __init__(self, datasets):
        self.datasets = datasets

    def rename_dim(self):
        """Rename time_counter to time"""
        for source, dataset in self.datasets.items():

            if "time_counter" in dataset.dims:
                dataset = dataset.rename(
                    {"time_counter": "time"}
                )

            self.datasets[source] = dataset

        return self.datasets

    def interp_na(self):
        """Linearly interpolates the potential values for missing data points in the time series for each dataset."""
        self.rename_dim()

        for source, dataset in self.datasets.items():

            dataset = dataset.sortby("time")

            dataset["ssh"] = dataset.ssh.interpolate_na(
                dim    = "time",
                method = "linear"
            )

            self.datasets[source] = dataset

        return self.datasets

    def interp_altimetry(self):
        
        """Interpolate the SSH altimetry data onto the same grid as that of the OCCIPUT dataset, using griddata at each timestep. """

        self.interp_na()

        # Calls datasets
        altimetry = self.datasets["altimetry"]
        ensemble  = self.datasets["ensemble"]
        close2020 = self.datasets["close2020"]


        # Align temporal coordinates
        nt = ensemble.sizes["time"]
        na = altimetry.sizes["time"]

        ssh_altimetry_aligned = np.full((nt, *altimetry.ssh.shape[1:]),np.nan)
        
        ssh_altimetry_aligned[-na:] = altimetry.ssh.values

        # Define source and target grids
        lon_alt = altimetry.lon.values
        lat_alt = altimetry.lat.values

        lon_target = ensemble.nav_lon.values
        lat_target = ensemble.nav_lat.values

        # Normalize longitude to (-180, 180)
        lon_alt = (lon_alt + 180) % 360 - 180
        lon_target = (lon_target + 180) % 360 - 180

        grid_x_alt, grid_y_alt = np.meshgrid(lon_alt, lat_alt)

        source_points = np.column_stack((grid_x_alt.ravel(),grid_y_alt.ravel()))
        target_points = np.column_stack((lon_target.ravel(),lat_target.ravel()))

        # Spatial interpolation
        nt = ensemble.time.size
        ny, nx = ensemble.sizes["y"], ensemble.sizes["x"]

        ssh_interpolated = np.full((nt, ny, nx), np.nan, dtype=np.float32)

        for t in tqdm(range(nt)):

            ssh_t = ssh_altimetry_aligned[t].ravel()

            valid = (np.isfinite(ssh_t) & np.isfinite(source_points).all(axis=1))

            if np.nansum(valid) < 3:
                continue

            try:

                ssh_interpolated[t] = griddata(
                    source_points[valid],
                    ssh_t[valid],
                    target_points,
                    method="linear"
                ).reshape(ny, nx)

            except QhullError:
                continue

        
        # True = ocean, False = land
        land_mask = np.isfinite(close2020.ssh.isel(ensemble=0, time=0).values)

        # Apply mask to ensemble
        ensemble["ssh"] = ensemble.ssh.where(land_mask)

        # Apply mask to altimetry
        ssh_interpolated[:, ~land_mask] = np.nan

        # Rebuild altimetry dataset on OCCIPUT grid
        self.datasets["altimetry"] = xr.Dataset(
            data_vars={
                "ssh": (
                    ("time", "y", "x"),
                    ssh_interpolated
                )
            },
            coords={
                "time": ensemble.time,
                "nav_lat": (
                    ("y", "x"),
                    ensemble.nav_lat.data
                ),
                "nav_lon": (
                    ("y", "x"),
                    ensemble.nav_lon.data
                )
            }
        )

        return self.datasets


class Anomalies:
    
    """Calculate the SSH anomalies for the ensemble simulation for each member of the ensemble"""

    def __init__(self, datasets):
        self.datasets = datasets
        self.dt_outputs = 5 #days

    def compute(self):

        # Sort ensemble along time
        ensemble = self.datasets["ensemble"].sortby("time")
        
        # Define 5-day climatological bins
        dayofyear = ensemble.time.dt.dayofyear
        pentad = ((dayofyear - 1) // self.dt_outputs) + 1

        # Compute daily climatology
        seasonal_cycle = (
            ensemble.ssh
            .groupby(pentad)
            .mean("time")
        )

        # Compute SSH anomalies
        self.datasets["ensemble"]["ssha"] = (
            ensemble.ssh.groupby(pentad)
            - seasonal_cycle
        )

        # Other datasets
        # /!\ It should be noted that these are not SSH logs, even though the variable is called ‘ssha’;
        # we have renamed it as such to simplify the estimation process later on. /!\
        for source in ["close2020", "altimetry"]:
            self.datasets[source]["ssha"] = (
                self.datasets[source].ssh
            )

        # Compute datasets
        with ProgressBar():
            for source, dataset in self.datasets.items():
                if isinstance(dataset, xr.Dataset):
                    for variable in ["ssh", "ssha"]:
                        if variable in dataset:
                            self.datasets[source][variable] = (
                                dataset[variable].compute()
                            )

        return self.datasets
    
    
class Checkpoint:
    
    """This class acts as a checkpoint by storing pre-processed data in a checkpoint file. 
    Re-processing may require a certain amount of RAM.
    This class therefore enables the progress of the process to be saved while allowing the RAM to be cleared."""
    
    def __init__(self,
                 Datasets,
                ):
        self.Datasets = Datasets
        
    def save(self,region):
        
        # Ensures that the folder exists, if not, it creates it
        os.makedirs("./checkpoint", exist_ok=True)
        for source,dataset in self.Datasets.items():

            file_path = f"./checkpoint/{source}-checkpoint-datasets-{region}-1979-2013.nc"
            
            # Raise error if file already exists
            if os.path.exists(file_path):
                raise FileExistsError(
                    f"The file already exists in the folder ({file_path})."
                    "If you want to generate a new checkpoint, make sure you've deleted the old versions."
                )
            
            # Otherwise, save the dataset
            dataset.to_netcdf(file_path)
            print(f"Checkpoint saved : {file_path}")
# -


