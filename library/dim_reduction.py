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


from sklearn.decomposition import PCA
import numpy as np
from tqdm import tqdm

class PCAProjector:
    """This class enables the generation of the basis associated with the ensemble mean in the principal component space and the projection of datasets of any kind into this space :
    - The simulation set (control or training) via the `transform_ensemble` function.
    - A single time series (altimetry) via the `transform_altimetry` function."""
    
    
    def __init__(self, n_components=100):
        self.J           = n_components
        self.model_emean = PCA(n_components=self.J)
        self.mask        = None
        self.u           = None

    def fit(self, emean_train):
        """Entraîne le modèle PCA sur emean_train et calcule les composantes spatiales u."""
        self.mask = np.isfinite(emean_train).all(axis=0)
        emean_train_reshape = emean_train[:, self.mask]

        self.model_emean.fit(emean_train_reshape)

        # econstruction of spatial components on the full grid
        self.u = np.full((self.J, *self.mask.shape), np.nan)
        self.u[:, self.mask] = self.model_emean.components_

        return self

    def transform_emean(self, emean_data):
        """Project the ensemble mean (training or test) onto the PCA space."""
        self._check_is_fitted()
        emean_reshape = emean_data[:, self.mask]
        return self.model_emean.transform(emean_reshape)

    def transform_ensemble(self, ssha_e, fake_emean_kb):
        """Project all members of the OCCIPUT ensemble (train or test)."""
        self._check_is_fitted()
        nb_members, n_times = ssha_e.shape[0], ssha_e.shape[1]

        alpha_e = np.zeros((nb_members, n_times, self.J))
        alpha_emean_kb = np.zeros_like(alpha_e)

        for member in tqdm(range(nb_members), desc="Members projection"):
            # Projection of each member of the ensemble
            alpha_e[member] = self.model_emean.transform(ssha_e[member][:, self.mask])
            # Projection of each filtered member of the ensemble
            alpha_emean_kb[member] = self.model_emean.transform(fake_emean_kb[member][:, self.mask])

        return alpha_e, alpha_emean_kb

    def transform_altimetry(self, ssh_altimetry_kb, filter_nonan=False):
        """Project altimetry data (with optional filtering of NaN time steps)."""
        self._check_is_fitted()
        
        if filter_nonan:
            # t_nonan corresponds to the first timestep of no NaN time steps in altimetry data
            t_nonan = np.where(np.isfinite(ssh_altimetry_kb).any(axis=(1, 2)))[0]
            data_clean = ssh_altimetry_kb[t_nonan]
        else:
            t_nonan = np.arange(ssh_altimetry_kb.shape[0])
            data_clean = ssh_altimetry_kb

        data_reshape = data_clean[:, self.mask].reshape(len(t_nonan), -1)
        alpha_alti = self.model_emean.transform(data_reshape)

        if filter_nonan:
            return alpha_alti, t_nonan
        return alpha_alti

    def _check_is_fitted(self):
        """Check that the model has been trained correctly before running any simulations."""
        if self.mask is None:
            raise RuntimeError("The model must be trained using .fit() before calling transform.")

class PCANormalizer:
    
    """This class normalises the data set for each mode using population standard deviation (ensemble and time).
    This enables ensemble dispersion values for the modes to be obtained that are of the same order of magnitude."""
    
    def __init__(self):
        self.std = None

    def fit(self, alpha_e_train):
        """Calculates the ensemble dispersion for the members and time (axes 0 and 1)."""
        self.std = np.std(alpha_e_train, axis=(0, 1))
        return self

    def transform(self, alpha):
        """Normalises any alpha array (2D or 3D) along its last dimension."""
        self._check_is_fitted()
        # NumPy’s broadcasting automatically aligns the last dimension (J)
        return alpha / self.std

    def transform_and_concat(self, alpha_train, alpha_test, axis=0):
        """Normalises the train and test data, then concatenates them along the specified axis."""
        train_s  = self.transform(alpha_train)
        test_s   = self.transform(alpha_test)
        concat_s = np.concatenate((train_s, test_s), axis=axis)
        return train_s, test_s, concat_s

    def transform_altimetry(self, alpha_alti_train, alpha_alti_test, total_time_size):
        """Normalises the altimetry data and aligns it to the end of the complete time series."""
        
        train_s, test_s, tmp_s = self.transform_and_concat(alpha_alti_train, alpha_alti_test, axis=0)
        J = self.std.shape[0]
        alti_full_s = np.full((total_time_size, J), np.nan)
        alti_full_s[-tmp_s.shape[0]:, :] = tmp_s
        
        return train_s, test_s, alti_full_s

    def scale_components(self, u):
        """Scales the spatial components u (J, lat, lon)."""
        self._check_is_fitted()
        return u * self.std[:, None, None]

    def _check_is_fitted(self):
        if self.std is None:
            raise RuntimeError("The normaliser must first be trained using .fit(alpha_e_train).")
