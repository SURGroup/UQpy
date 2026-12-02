import numpy as np
import pytest

from gp_helpers import (
    NU_VALUES,
    kernel_cases,
    make_kernel,
)
from sklearn.gaussian_process import kernels as sk_kernels

KERNEL_CASES = kernel_cases()

# Regression test: Matern with a general nu gave NaN at zero distance. The cases "1d"
# and "sym" contain zero distances. The kernels matern_1, matern_2 and matern_3.7 use
# the general formula.


def kernel_matrix(name, x, s, length):
    kernel = make_kernel(name)
    kernel.kernel_parameter = length
    return kernel.calculate_kernel_matrix(x, s)


def sklearn_matrix(name, x, s, length):
    nu = NU_VALUES[name]
    if nu is None:
        kernel = sk_kernels.RBF(length_scale=length)
    else:
        kernel = sk_kernels.Matern(length_scale=length, nu=nu)
    return kernel(np.asarray(x, dtype=float), np.asarray(s, dtype=float))


@pytest.mark.parametrize("name", list(NU_VALUES))
@pytest.mark.parametrize("case", list(KERNEL_CASES))
def test_kernel_matches_sklearn(name, case):
    x, s, length = KERNEL_CASES[case]
    np.testing.assert_allclose(
        kernel_matrix(name, x, s, length),
        sklearn_matrix(name, x, s, length),
        rtol=1e-10,
        atol=1e-14,
    )


@pytest.mark.parametrize("name", list(NU_VALUES))
def test_kernel_symmetric_unit_diagonal(name):
    x, _, length = KERNEL_CASES["sym"]
    k = kernel_matrix(name, x, x, length)
    assert np.isfinite(k).all()
    np.testing.assert_allclose(k, k.T, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.diag(k), 1.0, rtol=0, atol=1e-14)
    assert np.linalg.eigvalsh(k).min() > -1e-10


# The values below come from the old test_gpr.py. They show sigma**2 * K with 3 decimals.
SIGMA_1D, SIGMA_2D = 10.0, 2.0
LEGACY_1D = {
    "rbf": [
        [80.074, 100.0, 80.074],
        [41.111, 80.074, 41.111],
        [13.534, 41.111, 13.534],
    ],
    "matern_inf": [
        [80.074, 100.0, 80.074],
        [41.111, 80.074, 41.111],
        [13.534, 41.111, 13.534],
    ],
    "matern_0.5": [
        [51.342, 100.0, 51.342],
        [26.36, 51.342, 26.36],
        [13.534, 26.36, 13.534],
    ],
    "matern_1.5": [
        [67.906, 100.0, 67.906],
        [32.869, 67.906, 32.869],
        [13.973, 32.869, 13.973],
    ],
    "matern_2.5": [
        [72.776, 100.0, 72.776],
        [35.222, 72.776, 35.222],
        [13.866, 35.222, 13.866],
    ],
    # The old test expected NaN at [0, 1]. The correct value is sigma**2 = 100.
    "matern_2": [
        [70.894, 100.0, 70.894],
        [34.25, 70.894, 34.25],
        [13.921, 34.25, 13.921],
    ],
}
LEGACY_2D = {
    "rbf": [[3.784, 0.512, 0.541], [1.943, 2.426, 0.042], [0.328, 3.784, 0.001]],
    "matern_inf": [[3.784, 0.512, 0.541], [1.943, 2.426, 0.042], [0.328, 3.784, 0.001]],
    "matern_0.5": [[2.866, 0.527, 0.541], [1.203, 1.472, 0.196], [0.428, 2.866, 0.069]],
}


@pytest.mark.parametrize("name", list(LEGACY_1D))
def test_legacy_covariance_1d(name):
    x, s, length = KERNEL_CASES["1d"]
    covariance = SIGMA_1D**2 * kernel_matrix(name, x, s, length)
    np.testing.assert_allclose(covariance, LEGACY_1D[name], rtol=0, atol=5e-4)


@pytest.mark.parametrize("name", list(LEGACY_2D))
def test_legacy_covariance_2d(name):
    x, s, length = KERNEL_CASES["2d"]
    covariance = SIGMA_2D**2 * kernel_matrix(name, x, s, length)
    np.testing.assert_allclose(covariance, LEGACY_2D[name], rtol=0, atol=5e-4)
