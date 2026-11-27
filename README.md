# EnsDispEstimator

This is the Python code associated with the article *Estimating the time-varying spread of an ocean model ensemble from an individual experiment using a low-cost data-driven approach* (GMD). This repository enables the estimation of variability in the standard deviation of a simulation ensemble at a low computational cost. The method is based on standard statistical techniques, such as principal component analysis (PCA) and linear regression. The ensemble mean is used as input for a linear regression model to estimate the variability of the ensemble standard deviation. We then extend this method's application to preprocessed single time series that serve as estimates of the ensemble mean.
This repository contains the source code and Jupyter notebooks accompanying a scientific manuscript currently **in preparation**.

## Repository Structure

* `library/` : Core Python modules and functions used by the estimator.
* `preprocessing.ipynb` : Data preparation and preprocessing steps.
* `test_estimator.ipynb` : Estimator execution and validation on test cases.
* `outputs_analysis.ipynb` : Analysis of estimator outputs and figure generation.
* `requirements.txt` : Python package dependencies required to run the code.

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com[YOUR_USERNAME]/EnsDispEstimator.git
   cd EnsDispEstimator
   ```

2. Create a virtual environment (optional but recommended) and install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the Jupyter notebooks in the following order to reproduce the workflow:
1. `preprocessing.ipynb`
2. `test_estimator.ipynb`
3. `outputs_analysis.ipynb`

## Status & Citation

The associated manuscript is currently **in preparation**. Citation details and a permanent archive (DOI) will be added to this repository upon submission and publication.

## Contact

For questions regarding the code or the methodology, please contact:
* **Benoît Presse** – [benoit.presse@univ-brest.fr]
