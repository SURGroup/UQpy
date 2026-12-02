import numpy as np
import pytest

import gp_helpers

from UQpy.surrogates.gaussian_process import (
    ConstantRegression,
    GaussianProcessRegression,
    NonNegative,
)
from UQpy.utilities.FminCobyla import FminCobyla
from UQpy.utilities.kernels.euclidean_kernels import RBF, Matern
from UQpy.utilities.MinimizeOptimizer import MinimizeOptimizer


@pytest.fixture(scope="session")
def datasets():
    return gp_helpers.datasets()


@pytest.fixture(scope="session")
def data_1d(datasets):
    return datasets["1d"]


@pytest.fixture(scope="session")
def data_2d(datasets):
    return datasets["2d"]


@pytest.fixture(scope="session")
def prediction_points():
    return gp_helpers.prediction_points()


@pytest.fixture
def fitted_rbf(data_1d):
    """Return a new model with fixed hyperparameters. Each test gets its own model."""
    x, y = data_1d
    gp = GaussianProcessRegression(
        kernel=RBF(), hyperparameters=[2.852, 2.959], random_state=1
    )
    gp.fit(x, y)
    return gp


# The fixtures below give the fitted models of the old test_gpr.py.
# Each model has its own optimizer object. A shared optimizer keeps the constraints
# of the previous model.


def _fmincobyla():
    """FminCobyla is deprecated, but it must keep working. The old test_gpr.py used it."""
    with pytest.warns(DeprecationWarning, match="FminCobyla is deprecated"):
        return FminCobyla()


@pytest.fixture(scope="module")
def gpr2(data_1d):
    x, y = data_1d
    gp = GaussianProcessRegression(
        kernel=Matern(nu=0.5),
        hyperparameters=[10, 4],
        optimizer=MinimizeOptimizer(method="L-BFGS-B"),
        bounds=[[0.01, 100], [0.1, 10]],
        optimizations_number=10,
        random_state=2,
    )
    gp.fit(x, y)
    return gp


@pytest.fixture(scope="module")
def nonnegative():
    return NonNegative(
        constraint_points=np.array([[1], [2], [3]]), observed_error=0.1, z_value=2
    )


@pytest.fixture(scope="module")
def gpr3(data_1d, nonnegative):
    x, y = data_1d
    gp = GaussianProcessRegression(
        regression_model=ConstantRegression(),
        kernel=RBF(),
        hyperparameters=[2.852, 2.959],
        random_state=1,
        optimizer=_fmincobyla(),
        optimize_constraints=nonnegative,
        bounds=[[0.1, 5], [0.1, 3]],
    )
    gp.fit(x, y + 1.05)
    return gp


@pytest.fixture(scope="module")
def gpr4(data_1d):
    x, y = data_1d
    gp = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[2.852, 2.959, 0.001],
        random_state=1,
        optimizer=MinimizeOptimizer(method="L-BFGS-B"),
        bounds=[[0.1, 5], [0.1, 3], [1e-6, 1e-1]],
        noise=True,
    )
    gp.fit(x, y)
    return gp
