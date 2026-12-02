import numpy as np
import pytest

from gp_helpers import (
    NLL_CONFIGS,
    REGRESSIONS,
    nll_points,
    parse_config,
    sklearn_model,
)

from UQpy.surrogates.gaussian_process import GaussianProcessRegression
from UQpy.utilities.kernels.euclidean_kernels import RBF

nll = GaussianProcessRegression.log_likelihood

# log10 hyperparameters that make K not positive definite for data_1d.
NOT_POSITIVE_DEFINITE = np.array([3.0, 3.0])


def basis(regression_name, x):
    regression = REGRESSIONS[regression_name]()
    return None if regression is None else regression.r(x)


@pytest.mark.parametrize("config", [c for c in NLL_CONFIGS if "_none_" in c])
def test_nll_matches_sklearn(config, datasets):
    c = parse_config(config)
    x, y = datasets[c["data"]]
    for p in nll_points(x.shape[1], c["noise"]):
        model = sklearn_model("rbf", 10**p, c["noise"], x, y)
        np.testing.assert_allclose(
            nll(p, RBF(), x, y, c["noise"], None),
            -model.log_marginal_likelihood_value_,
            rtol=1e-6,
        )


# Regression test: the multi-output likelihood used only element [0, 0].
@pytest.mark.parametrize("regression_name", ["none", "linear"])
def test_nll_multi_output_is_sum_of_single(regression_name, data_1d):
    x, _ = data_1d
    y = np.hstack([np.cos(x), 10 * np.sin(x)])
    f = basis(regression_name, x)
    p = np.log10([1.0, 1.0])
    total = nll(p, RBF(), x, y, False, f)
    parts = nll(p, RBF(), x, y[:, :1], False, f) + nll(p, RBF(), x, y[:, 1:], False, f)
    np.testing.assert_allclose(total, parts, rtol=1e-10)


# Regression test: the multi-output likelihood used only element [0, 0].
def test_nll_multi_output_matches_sklearn(data_1d):
    x, _ = data_1d
    y = np.hstack([np.cos(x), 10 * np.sin(x)])
    model = sklearn_model("rbf", [1.0, 1.0], False, x, y)
    np.testing.assert_allclose(
        nll(np.log10([1.0, 1.0]), RBF(), x, y, False, None),
        -model.log_marginal_likelihood_value_,
        rtol=1e-6,
    )


# Regression test: a Cholesky error stopped the optimization.
def test_nll_not_positive_definite_returns_inf(data_1d):
    x, y = data_1d
    assert nll(NOT_POSITIVE_DEFINITE, RBF(), x, y, False, None) == np.inf


# Regression test: the call changed the kernel parameter.
def test_nll_does_not_change_kernel(data_1d):
    x, y = data_1d
    kernel = RBF()
    kernel.kernel_parameter = np.array([0.7])
    nll(np.log10([2.0, 1.5]), kernel, x, y, False, None)
    np.testing.assert_array_equal(kernel.kernel_parameter, [0.7])
