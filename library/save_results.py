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


class ExperimentExporter:
    def __init__(self, rep_save, overwrite=False):
        self.rep_save = rep_save
        self.overwrite = overwrite
        self.ds = None

    def build_dataset(
        self,
        ds_ensemble,
        ensemble_train,
        ensemble_test,
        time_train,
        time_test,
        ssha_e,
        ssha_emean_kb,
        ssha_altimetry_kb,
        estd,
        emean,
        alpha_e,
        u,
        exp_variance_ratio,
        std_alpha_train,
        Ct,
        C_hat_control,
        C_hat_practical,
        C_hat_altimetry,        
        epsilon_control,
        epsilon_practical,
        epsilon_altimetry,
    ):
        """Constructs and stores the complete output variables along with its coordinates."""
        data_vars = dict(
            ensemble_test      = (["ensemble_test"], ensemble_test),
            ensemble_train     = (["ensemble_train"], ensemble_train),
            t0                 = (["t0"], time_train),
            t1                 = (["t1"], time_test),
            time_train         = (["time_train"], ds_ensemble.time[time_train].data),
            time_test          = (["time_test"], ds_ensemble.time[time_test].data),
            ssha_e             = (["ensemble", "time", "y", "x"], ssha_e),
            ssha_emean_kb      = (["ensemble", "time", "y", "x"], ssha_emean_kb),
            ssha_altimetry_kb  = (["time", "y", "x"], ssha_altimetry_kb),
            estd               = (["time", "y", "x"], estd),
            emean              = (["time", "y", "x"], emean),
            alpha_e            = (["ensemble","time","pc"],alpha_e),
            u                  = (["pc", "y", "x"], u),
            exp_variance_ratio = (["pc"], exp_variance_ratio), 
            scaled_factor      = (["pc"], std_alpha_train),
            C_true             = (["time", "pc_i", "pc_j"], Ct),
            C_hat_control      = (["time", "pc_i", "pc_j"], C_hat_control),
            C_hat_practical    = (["member", "time", "pc_i", "pc_j"], C_hat_practical),
            C_hat_altimetry    = (["time", "pc_i", "pc_j"], C_hat_altimetry),
            epsilon_control    = (["time", "y", "x"], epsilon_control),
            epsilon_practical  = (["member", "time", "y", "x"], epsilon_practical),
            epsilon_altimetry  = (["time", "y", "x"], epsilon_altimetry),
        )

        coords = dict(
            time    = ds_ensemble.time,
            nav_lat = ds_ensemble.nav_lat,
            nav_lon = ds_ensemble.nav_lon,
        )

        self.ds = xr.Dataset(data_vars=data_vars, coords=coords)
        return self.ds

    def save(self, region, K, J, n_training_members):
        """Generates the file name and saves the dataset in netCDF format."""
        if self.ds is None:
            raise RuntimeError("The dataset must be constructed using .build_dataset() before saving.")
        
        # Ensures that the folder exists, if not, it creates it
        os.makedirs(self.rep_save, exist_ok=True)

        file_name = f"estd_{region}_{K}inputs-{J}outputs-{n_training_members}training_1979-2013.nc"
        full_path = os.path.join(self.rep_save, file_name)

        if os.path.exists(full_path) and not self.overwrite:
            raise FileExistsError(
                f"File already exists in the folder ({full_path}).  "
                "If you want to create a new file, delete the old one or set overwrite=True."
            )

        self.ds.to_netcdf(path=full_path)
        print(f"File saved : {full_path}")
        return full_path

