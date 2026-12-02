"""Tests for the hyperparameter optimization: exact gradients and the optimizer interface."""

import numpy as np
import pytest
import torch
from gp_helpers import NLL_CONFIGS, REGRESSIONS, nll_points, parse_config

from UQpy.surrogates.gaussian_process import (
    ConstantRegression,
    GaussianProcessRegression,
    NonNegative,
)
from UQpy.utilities.FminCobyla import FminCobyla
from UQpy.utilities.kernels.euclidean_kernels import RBF, Matern
from UQpy.utilities.MinimizeOptimizer import HESSIAN_METHODS, MinimizeOptimizer

nll = GaussianProcessRegression.log_likelihood
nll_and_gradient = GaussianProcessRegression.log_likelihood_and_gradient

# 1-D configs without noise have cond(K) up to 6e11. Finite differences are not accurate there.
WELL_CONDITIONED = [
    c for c in NLL_CONFIGS if not (c.startswith("1d_") and "_noise0" in c)
]


def basis(regression_name, x):
    regression = REGRESSIONS[regression_name]()
    return None if regression is None else regression.r(x)


class RecordingOptimizer(MinimizeOptimizer):
    """MinimizeOptimizer that keeps a record of the calls."""

    def __init__(self, method, **kwargs):
        super().__init__(method=method, **kwargs)
        self.calls = []

    def optimize(self, function, initial_guess, args=(), jac=False, **kwargs):
        self.calls.append({"function": function, "jac": jac, **kwargs})
        return super().optimize(function, initial_guess, args=args, jac=jac, **kwargs)


def count_likelihood_evaluations(monkeypatch):
    """Count the calls of the likelihood core _nll."""
    calls = []
    original = GaussianProcessRegression._nll

    def counting(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(GaussianProcessRegression, "_nll", staticmethod(counting))
    return calls


def gp(optimizer, data, noise=True, **kwargs):
    x, _ = data
    theta = [1.0] * x.shape[1] + [1.0] + ([0.1] if noise else [])
    bounds = (
        [[1e-2, 1e2]] * x.shape[1] + [[1e-2, 1e2]] + ([[1e-6, 1.0]] if noise else [])
    )
    options = {"bounds": bounds, "random_state": 0, **kwargs}
    return GaussianProcessRegression(
        kernel=RBF(), hyperparameters=theta, optimizer=optimizer, noise=noise, **options
    )


# Likelihood and gradient


@pytest.mark.parametrize("config", WELL_CONDITIONED)
def test_likelihood_and_gradient_matches_parts(config, datasets):
    c = parse_config(config)
    x, y = datasets[c["data"]]
    f = basis(c["regression"], x)
    for p in nll_points(x.shape[1], c["noise"]):
        value, gradient = nll_and_gradient(p, RBF(), x, y, c["noise"], f)
        assert value == nll(p, RBF(), x, y, c["noise"], f)
        step = 1e-6
        numeric = np.array(
            [
                (
                    nll(p + step * e, RBF(), x, y, c["noise"], f)
                    - nll(p - step * e, RBF(), x, y, c["noise"], f)
                )
                / (2 * step)
                for e in np.eye(len(p))
            ]
        )
        np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-5)


def test_infinite_likelihood_gradient_is_zero(data_1d):
    x, y = data_1d
    for p in (np.array([3.0, 3.0]), np.array([np.nan, 0.0])):
        value, gradient = nll_and_gradient(p, RBF(), x, y, False, None)
        assert value == np.inf
        np.testing.assert_array_equal(gradient, np.zeros(2))


# Use of the gradient in fit


@pytest.mark.parametrize(
    "method", ["L-BFGS-B", "BFGS", "CG", "TNC", "SLSQP", "trust-constr"]
)
def test_fit_uses_gradient_when_supported(method, data_1d, monkeypatch):
    """The exact gradient is used. It needs fewer likelihood evaluations, or it finds a
    better optimum. TNC stops at its evaluation limit in both cases, but with finite
    differences it stops early at a worse point."""
    x, y = data_1d
    results = []
    for use_gradient in (True, False):
        optimizer = RecordingOptimizer(method)
        if not use_gradient:
            optimizer.supports_jacobian = lambda: False
        calls = count_likelihood_evaluations(monkeypatch)
        model = gp(optimizer, data_1d)
        model.fit(x, y)
        monkeypatch.undo()
        assert optimizer.calls[0]["jac"] is use_gradient
        assert optimizer.calls[0]["function"] is (
            nll_and_gradient if use_gradient else nll
        )
        value = nll(np.log10(model.hyperparameters), RBF(), x, y, True, None)
        results.append((len(calls), value))
    (count_gradient, value_gradient), (count_fd, value_fd) = results
    assert count_gradient < count_fd or value_gradient < value_fd - 1e-6


@pytest.mark.parametrize("method", ["COBYLA", "Nelder-Mead", "Powell"])
def test_fit_without_gradient(method, data_1d):
    x, y = data_1d
    optimizer = RecordingOptimizer(method)
    gp(optimizer, data_1d).fit(x, y)
    assert optimizer.calls[0]["jac"] is False
    assert optimizer.calls[0]["function"] is nll


@pytest.mark.parametrize("method", HESSIAN_METHODS)
def test_hessian_methods_rejected(method, data_1d):
    x, y = data_1d
    optimizer = MinimizeOptimizer(method=method)
    assert not optimizer.supports_jacobian()
    with pytest.raises(ValueError, match="requires a Hessian"):
        gp(optimizer, data_1d).fit(x, y)


@pytest.mark.parametrize(
    "data, noise, kernel",
    [("1d", True, RBF), ("2d", True, RBF), ("2d", False, RBF), ("2d", True, Matern)],
)
def test_gradient_fit_matches_finite_difference_fit(data, noise, kernel, datasets):
    """The optimum with the exact gradient is at least as good as with finite differences."""
    x, y = datasets[data]
    values = []
    for use_gradient in (True, False):
        optimizer = MinimizeOptimizer(method="L-BFGS-B")
        optimizer.supports_jacobian = lambda use=use_gradient: use
        model = gp(optimizer, datasets[data], noise=noise, optimizations_number=3)
        model.kernel = kernel()
        model.fit(x, y)
        values.append(nll(np.log10(model.hyperparameters), kernel(), x, y, noise, None))
    assert values[0] <= values[1] + 1e-6 * abs(values[1])


# Optimizer state


def test_optimizer_bounds_not_changed(data_1d, data_2d):
    x, y = data_1d
    optimizer = MinimizeOptimizer(method="L-BFGS-B", bounds=[[0.1, 5], [0.1, 3]])
    first = GaussianProcessRegression(
        kernel=RBF(), hyperparameters=[1.0, 1.0], optimizer=optimizer
    )
    first.fit(x, y)
    assert optimizer._bounds == [[0.1, 5], [0.1, 3]]
    # A second GP without bounds of its own takes the optimizer's bounds.
    second = GaussianProcessRegression(
        kernel=RBF(), hyperparameters=[1.0, 1.0], optimizer=optimizer
    )
    assert second.bounds == [[0.1, 5], [0.1, 3]]
    second.fit(x, y)
    np.testing.assert_allclose(second.hyperparameters, first.hyperparameters)


def test_constraints_not_carried_over(data_1d):
    x, y = data_1d
    shared = MinimizeOptimizer(method="COBYLA")
    constrained = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[2.852, 2.959],
        regression_model=ConstantRegression(),
        optimizer=shared,
        optimize_constraints=NonNegative(
            constraint_points=np.array([[1.0], [2.0]]), observed_error=0.1
        ),
        bounds=[[0.1, 5], [0.1, 3]],
    )
    constrained.fit(x, y + 1.05)
    after_shared = GaussianProcessRegression(
        kernel=RBF(), hyperparameters=[2.852, 2.959], optimizer=shared
    )
    after_shared.fit(x, y)
    fresh = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[2.852, 2.959],
        optimizer=MinimizeOptimizer(method="COBYLA"),
    )
    fresh.fit(x, y)
    np.testing.assert_array_equal(after_shared.hyperparameters, fresh.hyperparameters)
    assert not shared.constraints


# Constraints and bounds with MinimizeOptimizer


@pytest.mark.parametrize("method", ["COBYLA", "SLSQP", "trust-constr"])
def test_nonnegative_with_minimize_optimizer(method, data_1d):
    x, y = data_1d
    y = y + 1.05
    nonnegative = NonNegative(
        constraint_points=np.array([[1.0], [2.0], [3.0]]), observed_error=0.1
    )
    model = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[2.852, 2.959],
        regression_model=ConstantRegression(),
        optimizer=MinimizeOptimizer(method=method),
        optimize_constraints=nonnegative,
        bounds=[[0.1, 5], [0.1, 3]],
    )
    model.fit(x, y)
    mean, std = model.predict(nonnegative.constraint_points, return_std=True)
    assert (mean - nonnegative.z_value * std >= -1e-3).all()
    error = np.abs(y - model.predict(x))
    assert (error <= nonnegative.observed_error + 1e-3).all()


def test_cobyla_respects_bounds(data_1d):
    x, y = data_1d
    bounds = [[0.5, 0.8], [0.5, 0.8]]
    model = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[0.6, 0.6],
        optimizer=MinimizeOptimizer(method="COBYLA"),
        bounds=bounds,
    )
    model.fit(x, y)
    low, high = np.array(bounds).T
    assert (model.hyperparameters >= low * (1 - 1e-6)).all()
    assert (model.hyperparameters <= high * (1 + 1e-6)).all()


def test_torch_tensor_gradient_dtype(data_1d):
    x, y = data_1d
    _, gradient = nll_and_gradient(np.log10([1.0, 1.5]), RBF(), x, y, False, None)
    assert isinstance(gradient, np.ndarray) and gradient.dtype == np.float64
    assert not isinstance(gradient, torch.Tensor)


def test_fmincobyla_deprecated():
    with pytest.warns(DeprecationWarning, match="FminCobyla is deprecated"):
        optimizer = FminCobyla()
    assert isinstance(optimizer, MinimizeOptimizer)
    assert optimizer.method == "COBYLA"
    assert optimizer.options == {
        "rhobeg": 1.0,
        "tol": 1e-4,
        "maxiter": 1000,
        "catol": 2e-4,
    }


def test_fit_uses_gradient_newton_cg(data_1d):
    x, y = data_1d
    optimizer = RecordingOptimizer("Newton-CG")
    model = gp(optimizer, data_1d)
    model.fit(x, y)
    assert optimizer.calls[0]["jac"] is True
    assert optimizer.calls[0]["function"] is nll_and_gradient
    assert np.isfinite(nll(np.log10(model.hyperparameters), RBF(), x, y, True, None))


def test_general_nu_matern_falls_back_to_finite_differences(data_1d, monkeypatch):
    x, y = data_1d
    optimizer = RecordingOptimizer("L-BFGS-B")
    model = GaussianProcessRegression(
        kernel=Matern(nu=1.0),
        hyperparameters=[1.0, 1.0, 0.1],
        optimizer=optimizer,
        bounds=[[1e-2, 1e2], [1e-2, 1e2], [1e-6, 1.0]],
        noise=True,
        random_state=0,
    )
    warnings_logged = []
    monkeypatch.setattr(
        model.logger,
        "warning",
        lambda msg, *args: warnings_logged.append(msg % args if args else msg),
    )
    model.fit(x, y)
    assert model.jac is False
    assert optimizer.calls[0]["jac"] is False
    assert optimizer.calls[0]["function"] is nll
    assert any("falling back to finite differences" in w for w in warnings_logged)
    assert nll(np.log10(model.hyperparameters), Matern(nu=1.0), x, y, True, None) <= nll(
        np.log10([1.0, 1.0, 0.1]), Matern(nu=1.0), x, y, True, None
    )


def test_extreme_negative_log_theta_gradient_has_no_nan(data_1d):
    x, y = data_1d
    value, gradient = nll_and_gradient(
        np.array([-200.0, 0.0]), RBF(), x, y, False, None
    )
    assert not np.isnan(value)
    assert np.isfinite(gradient).all()


def test_fit_ignores_nan_restart(data_1d):
    x, y = data_1d

    class _NanFirstOptimizer(MinimizeOptimizer):
        def __init__(self):
            super().__init__(method="L-BFGS-B")
            self._calls = 0

        def optimize(self, function, initial_guess, args=(), jac=False, **kwargs):
            self._calls += 1
            result = super().optimize(
                function, initial_guess, args=args, jac=jac, **kwargs
            )
            if self._calls == 1:
                result.fun = np.nan
                result.x = np.full_like(initial_guess, np.nan)
            return result

    model = gp(_NanFirstOptimizer(), data_1d, optimizations_number=2)
    model.fit(x, y)
    assert np.isfinite(model.hyperparameters).all()


def test_minimize_optimizer_no_warning_when_bounds_none(monkeypatch):
    import logging

    warnings_logged = []
    logger = logging.getLogger("UQpy.utilities.MinimizeOptimizer")
    monkeypatch.setattr(
        logger,
        "warning",
        lambda msg, *args: warnings_logged.append(msg % args if args else msg),
    )
    MinimizeOptimizer(method="BFGS")
    assert warnings_logged == []


def test_minimize_optimizer_ignores_unsupported_constraints(data_1d, monkeypatch):
    x, y = data_1d
    nonnegative = NonNegative(constraint_points=np.array([[1.0], [2.0]]))
    optimizer = MinimizeOptimizer(method="L-BFGS-B")
    warnings_logged = []
    monkeypatch.setattr(
        optimizer.logger,
        "warning",
        lambda msg, *args: warnings_logged.append(msg % args if args else msg),
    )
    model = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[1.0, 1.0],
        optimizer=optimizer,
        optimize_constraints=nonnegative,
        bounds=[[0.1, 5], [0.1, 3]],
    )
    model.fit(x, y)
    assert any("does not support constraints" in w for w in warnings_logged)


def test_unconstrained_gp_does_not_inherit_stored_constraints(data_1d):
    x, y = data_1d
    shared = MinimizeOptimizer(method="COBYLA")
    shared.apply_constraints(lambda p: np.array([-1.0]))
    model = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[1.0, 1.0],
        optimizer=shared,
        bounds=[[0.1, 5], [0.1, 3]],
    )
    model.fit(x, y)
    fresh = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[1.0, 1.0],
        optimizer=MinimizeOptimizer(method="COBYLA"),
        bounds=[[0.1, 5], [0.1, 3]],
    )
    fresh.fit(x, y)
    np.testing.assert_allclose(model.hyperparameters, fresh.hyperparameters)
