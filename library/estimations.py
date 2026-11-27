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


from statsmodels.stats.correlation_tools import cov_nearest
from sklearn.linear_model import LinearRegression
import numpy as np
import random

class Split:
    
    """ This class is used to split the data sets into training and test data sets : 
    - The 'draw_members' function is used solely in the practical example and allows a random subset of a desired size to be selected from a set of size N = 50.
    - The 'draw_time_period' function is used to select the time period allocated to training and that allocated to testing.
    By default, 70 percent of the total period is allocated to the training set."""
    
    @staticmethod
    def draw_members(number_members,ensemble_size = 50,seed = 13):
        random.seed(seed)
        ensemble_test  = np.array(random.sample(list(np.arange(ensemble_size-1)), number_members))
        ensemble_train = np.zeros((ensemble_size-number_members,))

        j = 0
        for index_members in range(ensemble_size):
            if index_members not in ensemble_test:
                ensemble_train[j] = index_members
                j += 1
        return [ensemble_test.astype(int),ensemble_train.astype(int)]
    
    @staticmethod
    def draw_time_period(time_length,percentage = 0.7):
        
        nb_timesteps = int(percentage * time_length)
        time_values = [i for i in range(time_length)]

        time_train = np.arange(0,nb_timesteps,1)
        time_test  = np.arange(nb_timesteps,time_length,1)
            
        time_test = np.array(time_test)
        time_train = np.array(time_train)
            
        return [np.sort(time_test.astype(int)),np.sort(time_train.astype(int))]

class Target:
    
    """Calculates the target of the linear regression model, corresponding to the ensemble covariance matrix denoted by C(t).
    C(t) = E_m[(alpha_i(t,m) * E_m[alpha_i(t,m)]) * (alpha_j(t,m) * E_m[alpha_j(t,m)])].
    The function 'adjust' is used to determinethe covariance matrix that most closely matches the numerically calculated one.
    This ensures that the target is well-defined, symmetric and semi-positive, and avoids any potential numerical errors."""
    
    def __init__(self,alpha):
        
        self.alpha = alpha
        
    # Compute Ensemble mean of modes
    def alpha_emean(self):
        return np.mean(self.alpha, axis=0)
    
    # Adjust values of C(t)
    def adjust(self, C):
        C_adjust = np.zeros_like(C)
        for it in range(C.shape[0]):
            C_adjust[it] = cov_nearest(C[it])
        return C_adjust
        
    # Calculate C(t)
    def compute_ecov(self):
        emean = self.alpha_emean()
        C = (np.einsum(
            "mti,mtj->tij",
            self.alpha,
            self.alpha
        ) / self.alpha.shape[0]
        - np.einsum("ti,tj->tij", emean, emean)
        )
        C_adjust = self.adjust(C)
        return C_adjust


class EnsSTDEstimation:
    
    """This class enables predictions to be made of the ensemble dispersion of sea height based on the number of inputs
    (ensemble mean of the modes) and the number of outputs (size of the ensemble covariance matrix).
    The ensemble covariance matrix is then reconstructed in the form of the ensemble dispersion of sea height."""
    
    def __init__(self, n_inputs, n_outputs):
        self.n_inputs  = n_inputs
        self.n_outputs = n_outputs
        self.model     = None

    def fit(self, mean_train, C_train):
        mean_flat    = mean_train.reshape(-1, self.n_inputs)
        C_train_flat = C_train.reshape(-1, self.n_outputs ** 2)

        self.model = LinearRegression()
        self.model.fit(mean_flat, C_train_flat)
        return self

    def predict(self, emean):
        # Capture (t,) is 2D (control and altimetry), or (m, t) if 3D (practical)
        batch_shape = emean.shape[:-1]
        
        emean_flat = emean.reshape(-1, self.n_inputs)
        C_pred_flat = self.model.predict(emean_flat)
        
        return C_pred_flat.reshape(*batch_shape, self.n_outputs, self.n_outputs)

    @property
    def coef_(self):
        # returns linear coefficients of the regression model
        return self.model.coef_.reshape(self.n_outputs, self.n_outputs, self.n_inputs)

    @property
    def intercept_(self):
        # returns intercepts of the regression model
        return self.model.intercept_.reshape(self.n_outputs, self.n_outputs)

    def compute_C(self, emean):
        C = self.predict(emean)
        batch_shape = C.shape[:-2]

        # Correction of negative variances on the diagonal
        for j in range(self.n_outputs):
            x = C[..., j, j]
            if np.any(x > 0):
                x[x < 0] = np.min(x[x > 0])
            else:
                x[x < 0] = 1e-6
            C[..., j, j] = x

        C_flat = C.reshape(-1, self.n_outputs, self.n_outputs)
        C_final_flat = np.zeros_like(C_flat)

        for i in range(C_flat.shape[0]):
            C_final_flat[i] = cov_nearest(C_flat[i])

        return C_final_flat.reshape(*batch_shape, self.n_outputs, self.n_outputs)
    
    def compute(self, emean, subscripts, u):
        # Calculates the overall dispersion of sea level from the estimate of the overall covariance matrix obtained in principal component space: epsilon = u_i(x,y)^T C_ij(t) u_j(x,y)
        # The variable 'subscripts' is a string and determines the form of the operation depending on the form of the matrices. For example: subscripts = 'iyx,tij,jyx->tyx'
        C = self.compute_C(emean)
        return np.sqrt(np.einsum(subscripts, u, C, u))
