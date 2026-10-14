"""Tests for the PyTorch core of GaussianProcessRegression."""

import numpy as np
import pytest
import torch
from beartype.roar import BeartypeCallHintParamViolation
from gp_helpers import NLL_CONFIGS, REGRESSIONS, nll_points, parse_config

from UQpy.surrogates.gaussian_process import (
    GaussianProcessRegression,
    QuadraticRegression,
)
from UQpy.utilities.kernels import GaussianKernel
from UQpy.utilities.kernels.baseclass.DifferentiableKernel import DifferentiableKernel
from UQpy.utilities.kernels.euclidean_kernels import Matern, RBF, TorchMatern, TorchRBF
from UQpy.utilities.MinimizeOptimizer import MinimizeOptimizer

nll_tensor = GaussianProcessRegression._nll
nll_float = GaussianProcessRegression.log_likelihood

# 1-D configs without noise have cond(K) up to 6e11. Finite differences are not accurate there.
WELL_CONDITIONED = [
    c for c in NLL_CONFIGS if not (c.startswith("1d_") and "_noise0" in c)
]


def tensor(a):
    return torch.as_tensor(np.asarray(a, dtype=float), dtype=torch.float64)


def basis(regression_name, x):
    regression = REGRESSIONS[regression_name]()
    return None if regression is None else regression.r(x)


@pytest.mark.parametrize("config", NLL_CONFIGS)
def test_nll_tensor_matches_log_likelihood(config, datasets):
    c = parse_config(config)
    x, y = datasets[c["data"]]
    f = basis(c["regression"], x)
    for p in nll_points(x.shape[1], c["noise"]):
        value = nll_tensor(
            tensor(p),
            TorchRBF(),
            tensor(x),
            tensor(y),
            c["noise"],
            None if f is None else tensor(f),
        )
        assert value.dtype == torch.float64 and value.shape == ()
        assert value.item() == nll_float(p, TorchRBF(), x, y, c["noise"], f)


@pytest.mark.parametrize("config", WELL_CONDITIONED)
def test_nll_gradient_matches_finite_difference(config, datasets):
    """The autograd gradient of the likelihood is ready for Phase 3."""
    c = parse_config(config)
    x, y = datasets[c["data"]]
    f = basis(c["regression"], x)
    args = (
        TorchRBF(),
        tensor(x),
        tensor(y),
        c["noise"],
        None if f is None else tensor(f),
    )
    for p in nll_points(x.shape[1], c["noise"]):
        log_theta = tensor(p).requires_grad_(True)
        (gradient,) = torch.autograd.grad(nll_tensor(log_theta, *args), log_theta)
        assert torch.isfinite(gradient).all()
        step = 1e-6
        numeric = np.zeros(len(p))
        for i in range(len(p)):
            e = np.zeros(len(p))
            e[i] = step
            numeric[i] = (
                nll_tensor(tensor(p + e), *args).item()
                - nll_tensor(tensor(p - e), *args).item()
            ) / (2 * step)
        np.testing.assert_allclose(gradient.numpy(), numeric, rtol=1e-5, atol=1e-5)


def test_nll_not_positive_definite_is_inf_without_error(data_1d):
    x, y = data_1d
    log_theta = tensor([3.0, 3.0]).requires_grad_(True)
    value = nll_tensor(log_theta, TorchRBF(), tensor(x), tensor(y), False, None)
    assert value.item() == np.inf


def test_predict_variance_diagonal_only(monkeypatch):
    """predict must not build the m x m matrix k(x*, x*)."""
    rng = np.random.RandomState(0)
    x, points = rng.rand(30, 2), rng.rand(5000, 2)
    gp = GaussianProcessRegression(kernel=TorchRBF(), hyperparameters=[0.5, 0.5, 1.0])
    gp.fit(x, np.sin(x.sum(1)))
    shapes = []
    original = DifferentiableKernel.__call__

    def spy(self, a, b, hyperparameters=None):
        result = original(self, a, b, hyperparameters)
        shapes.append(tuple(result.shape))
        return result

    monkeypatch.setattr(DifferentiableKernel, "__call__", spy)
    _, std = gp.predict(points, return_std=True)
    assert std.shape == (5000, 1)
    assert (5000, 5000) not in shapes
    assert (5000, 30) in shapes and (5000,) in shapes


class _LowPriorRBF(TorchRBF):
    """Test kernel: the diagonal call gives a slightly smaller prior variance. This makes the
    predictive variance negative at the training points."""

    def __call__(self, x, x_prime, hyperparameters=None):
        result = super().__call__(x, x_prime, hyperparameters)
        if x is x_prime:
            result = result - 1e-3
        return result


def test_negative_variance_clipped(data_1d):
    x, y = data_1d
    gp = GaussianProcessRegression(kernel=_LowPriorRBF(), hyperparameters=[1.0, 1.5])
    gp.fit(x, y)
    _, std = gp.predict(x, return_std=True)
    assert np.isfinite(std).all()
    np.testing.assert_array_equal(std, 0.0)


class _CountingRBF(TorchRBF):
    """Test kernel that counts writes to kernel_parameter."""

    writes = []

    @property
    def kernel_parameter(self):
        return TorchRBF.kernel_parameter.fget(self)

    @kernel_parameter.setter
    def kernel_parameter(self, value):
        _CountingRBF.writes.append(np.copy(value))
        TorchRBF.kernel_parameter.fset(self, value)


def test_kernel_parameter_written_once(data_1d):
    x, y = data_1d
    kernel = _CountingRBF()
    _CountingRBF.writes = []
    gp = GaussianProcessRegression(
        kernel=kernel,
        hyperparameters=[1.0, 1.0],
        optimizer=MinimizeOptimizer(method="L-BFGS-B"),
        bounds=[[0.1, 10], [0.1, 10]],
        optimizations_number=3,
        random_state=0,
    )
    gp.fit(x, y)
    assert len(_CountingRBF.writes) == 1
    np.testing.assert_array_equal(_CountingRBF.writes[0], gp.hyperparameters[:-1])
    np.testing.assert_array_equal(kernel.kernel_parameter, gp.hyperparameters[:-1])


class _SharedLengthRBF(TorchRBF):
    """Test kernel with one length scale for all input dimensions."""

    def hyperparameter_count(self, dimension):
        return 1


@pytest.mark.parametrize("noise", [False, True])
def test_hyperparameter_layout_uses_kernel_count(noise, data_2d):
    x, y = data_2d
    shared = [0.8, 1.5] + ([0.05] if noise else [])
    full = [0.8, 0.8, 1.5] + ([0.05] if noise else [])
    a = GaussianProcessRegression(
        kernel=_SharedLengthRBF(), hyperparameters=shared, noise=noise
    )
    b = GaussianProcessRegression(kernel=TorchRBF(), hyperparameters=full, noise=noise)
    a.fit(x, y)
    b.fit(x, y)
    points = x[:5] + 0.1
    for value_a, value_b in zip(
        a.predict(points, return_std=True), b.predict(points, return_std=True)
    ):
        np.testing.assert_allclose(value_a, value_b, rtol=1e-14, atol=1e-15)


def test_rejects_kernel_without_torch_path():
    with pytest.raises(TypeError, match="needs a DifferentiableKernel"):
        GaussianProcessRegression(kernel=GaussianKernel(), hyperparameters=[1.0, 1.0])


def test_rejects_object_that_is_not_a_kernel():
    with pytest.raises(BeartypeCallHintParamViolation):
        GaussianProcessRegression(kernel="RBF", hyperparameters=[1.0, 1.0])


def _quadratic_loop(s):
    """The loop implementation of QuadraticRegression before the vectorization."""
    s = np.atleast_2d(s)
    fx = np.zeros([s.shape[0], (s.shape[1] + 1) * (s.shape[1] + 2) // 2])
    for i in range(s.shape[0]):
        temp = np.hstack((1, s[i, :]))
        for j in range(s.shape[1]):
            temp = np.hstack((temp, s[i, j] * s[i, j:]))
        fx[i, :] = temp
    return fx


@pytest.mark.parametrize("d", [1, 2, 3, 5])
def test_quadratic_regression_vectorized(d):
    s = np.random.RandomState(d).uniform(-3, 3, size=(7, d))
    np.testing.assert_array_equal(QuadraticRegression().r(s), _quadratic_loop(s))


# Kernels without a PyTorch path: RBF and Matern are converted


@pytest.mark.parametrize(
    "kernel, torch_kernel",
    [
        (lambda: RBF(), lambda: TorchRBF()),
        (lambda: Matern(nu=2.5), lambda: TorchMatern(nu=2.5)),
        (lambda: Matern(nu=0.5), lambda: TorchMatern(nu=0.5)),
    ],
)
def test_numpy_kernel_gives_same_fit_as_torch_kernel(kernel, torch_kernel, data_2d):
    x, y = data_2d
    models = []
    for make in (kernel, torch_kernel):
        gp = GaussianProcessRegression(
            kernel=make(),
            hyperparameters=[0.5, 0.5, 1.0],
            optimizer=MinimizeOptimizer(method="L-BFGS-B"),
            bounds=[[0.05, 5], [0.05, 5], [0.1, 10]],
            optimizations_number=2,
            random_state=0,
        )
        gp.fit(x, y)
        models.append(gp)
    np.testing.assert_array_equal(models[0].hyperparameters, models[1].hyperparameters)
    points = x[:5] + 0.1
    for a, b in zip(
        models[0].predict(points, return_std=True),
        models[1].predict(points, return_std=True),
    ):
        np.testing.assert_array_equal(a, b)


def test_numpy_kernel_stays_and_gets_fitted_parameters(data_1d):
    x, y = data_1d
    kernel = RBF()
    gp = GaussianProcessRegression(kernel=kernel, hyperparameters=[1.0, 1.5])
    gp.fit(x, y)
    assert gp.kernel is kernel and type(gp.kernel) is RBF
    np.testing.assert_array_equal(kernel.kernel_parameter, gp.hyperparameters[:-1])


def test_numpy_matern_keeps_nu():
    torch_kernel = GaussianProcessRegression(
        kernel=Matern(kernel_parameter=0.7, nu=0.5), hyperparameters=[1.0, 1.0]
    )._torch_kernel
    assert type(torch_kernel) is TorchMatern
    assert torch_kernel.nu == 0.5 and torch_kernel.kernel_parameter == 0.7


def test_original_kernels_have_no_torch_path():
    for kernel in (RBF(), Matern(nu=2.5)):
        assert not isinstance(kernel, DifferentiableKernel)
        assert not hasattr(kernel, "matrix")


@pytest.mark.parametrize(
    "numpy_kernel, torch_kernel",
    [(RBF(0.7), TorchRBF(0.7)), (Matern(0.7, nu=2.5), TorchMatern(0.7, nu=2.5))],
)
def test_torch_kernels_keep_numpy_method(numpy_kernel, torch_kernel):
    x = np.random.default_rng(0).random((5, 2))
    np.testing.assert_array_equal(
        numpy_kernel.calculate_kernel_matrix(x, x),
        torch_kernel.calculate_kernel_matrix(x, x),
    )
    assert isinstance(torch_kernel, type(numpy_kernel))


class _CustomRBF(RBF):
    """A user subclass of RBF without a PyTorch path."""


def test_subclass_without_torch_path_rejected():
    with pytest.raises(TypeError, match="needs a DifferentiableKernel"):
        GaussianProcessRegression(kernel=_CustomRBF(), hyperparameters=[1.0, 1.0])


def test_predict_and_log_likelihood_do_not_require_grad(data_1d):
    x, y = data_1d
    gp = GaussianProcessRegression(kernel=TorchRBF(), hyperparameters=[1.0, 1.5])
    with torch.enable_grad():
        gp.fit(x, y)
        assert not gp._L.requires_grad
        mean, std = gp.predict(x[:3], return_std=True)
        assert mean.shape == (3, 1) and std.shape == (3, 1)
        val = nll_float(
            torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True),
            TorchRBF(),
            x,
            y,
            False,
            None,
        )
        assert np.isfinite(val)


def test_underdetermined_regression_basis_rejected(data_2d):
    x, y = data_2d
    gp = GaussianProcessRegression(
        kernel=TorchRBF(),
        hyperparameters=[1.0, 1.0, 1.0],
        regression_model=QuadraticRegression(),
    )
    # QuadraticRegression in 2-D has 6 basis functions; 3 points cannot be full column rank.
    with pytest.raises(NotImplementedError, match="linearly independent"):
        gp.fit(x[:3], y[:3])
