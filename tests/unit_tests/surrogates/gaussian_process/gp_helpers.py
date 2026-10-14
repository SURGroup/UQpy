"""Shared inputs and helpers for the Gaussian process tests."""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process import kernels as sk_kernels

from UQpy.surrogates.gaussian_process import (
    ConstantRegression,
    LinearRegression,
    QuadraticRegression,
)
from UQpy.utilities.kernels.euclidean_kernels import RBF, Matern
from UQpy.utilities.kernels.euclidean_kernels import TorchMatern, TorchRBF


NU_VALUES = {
    "rbf": None,
    "matern_0.5": 0.5,
    "matern_1": 1.0,
    "matern_1.5": 1.5,
    "matern_2": 2.0,
    "matern_2.5": 2.5,
    "matern_3.7": 3.7,
    "matern_inf": np.inf,
}


REGRESSIONS = {
    "none": lambda: None,
    "constant": ConstantRegression,
    "linear": LinearRegression,
    "quadratic": QuadraticRegression,
}

# Fixed hyperparameters for the predictions: length scales, then sigma, then noise.
THETA_PREDICT = {"1d": [1.2, 1.5], "2d": [1.0, 1.5, 2.0]}
NOISE_PREDICT = 0.05

NLL_CONFIGS = [
    f"{data}_{reg}_noise{noise}"
    for data in ("1d", "2d")
    for reg in REGRESSIONS
    for noise in (0, 1)
]

PREDICT_CONFIGS = [
    f"{data}_{reg}_noise{noise}_norm{norm}"
    for data in ("1d", "2d")
    for reg in REGRESSIONS
    for noise in (0, 1)
    for norm in (0, 1)
]


def datasets():
    x1 = np.linspace(0, 5, 20).reshape(-1, 1)
    rng = np.random.RandomState(0)
    x2 = rng.uniform(-2, 2, size=(30, 2))
    y2 = (np.sin(x2[:, 0]) + 0.5 * x2[:, 1] ** 2).reshape(-1, 1)
    return {"1d": (x1, np.cos(x1)), "2d": (x2, y2)}


def prediction_points():
    return {
        "1d": np.linspace(-0.5, 5.5, 50).reshape(-1, 1),
        "2d": np.random.RandomState(7).uniform(-2.2, 2.2, size=(50, 2)),
    }


def kernel_cases():
    x_2d = datasets()["2d"][0][:8]
    return {
        "1d": (np.array([[0], [1], [2]]), np.array([[-1], [0], [-1]]), np.array([1.5])),
        "2d": (
            np.array([[0, 0], [1, 1], [2, 2]]),
            np.array([[-1, 0], [1, 2], [0, -2]]),
            np.array([3.0, 1.0]),
        ),
        "sym": (x_2d, x_2d, np.array([0.8, 1.3])),
    }


def basis_inputs():
    rng = np.random.RandomState(3)
    return {f"{d}d": rng.uniform(-2, 2, size=(5, d)) for d in (1, 2, 3)}


def nll_points(dimension, noise):
    """Return 5 fixed points in log10 space. The values keep K well conditioned."""
    rng = np.random.RandomState(1234 + dimension + 10 * noise)
    length = rng.uniform(-0.7, 0.2, size=(5, dimension))
    sigma = rng.uniform(-0.3, 0.5, size=(5, 1))
    columns = [length, sigma]
    if noise:
        columns.append(rng.uniform(-2.5, -1.0, size=(5, 1)))
    return np.hstack(columns)


def predict_theta(data, noise):
    """Return the fixed hyperparameters of a prediction config."""
    return THETA_PREDICT[data] + ([NOISE_PREDICT] if noise else [])


def make_kernel(name):
    nu = NU_VALUES[name]
    return RBF() if nu is None else Matern(nu=nu)


def make_torch_kernel(name):
    nu = NU_VALUES[name]
    return TorchRBF() if nu is None else TorchMatern(nu=nu)


def parse_config(config):
    """Split a name such as '2d_linear_noise1_norm0' into its parts."""
    parts = config.split("_")
    result = {"data": parts[0], "regression": parts[1], "noise": parts[2] == "noise1"}
    if len(parts) > 3:
        result["normalize"] = parts[3] == "norm1"
    return result


def sklearn_model(kernel_name, theta, noise, x, y):
    """Return a fitted scikit-learn model with the same fixed hyperparameters.

    theta has the UQpy order: length scales, sigma, then the noise standard deviation.
    """
    d = x.shape[1]
    length = np.asarray(theta[:d], dtype=float)
    sigma = theta[d]
    nu = NU_VALUES[kernel_name]
    if nu is None:
        base = sk_kernels.RBF(length_scale=length, length_scale_bounds="fixed")
    else:
        base = sk_kernels.Matern(
            length_scale=length, length_scale_bounds="fixed", nu=nu
        )
    kernel = sk_kernels.ConstantKernel(sigma**2, constant_value_bounds="fixed") * base
    if noise:
        kernel = kernel + sk_kernels.WhiteKernel(
            theta[d + 1] ** 2, noise_level_bounds="fixed"
        )
    model = GaussianProcessRegressor(
        kernel=kernel, alpha=1e-10, optimizer=None, normalize_y=False
    )
    return model.fit(x, y)
