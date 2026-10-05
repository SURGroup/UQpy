import importlib

import numpy as np
import pytest

from gp_helpers import (
    PREDICT_CONFIGS,
    REGRESSIONS,
    parse_config,
    predict_theta,
    sklearn_model,
)

from UQpy.surrogates.gaussian_process import (
    ConstantRegression,
    GaussianProcessRegression,
    LinearRegression,
)
from UQpy.utilities.kernels.euclidean_kernels import RBF

# The package exports a class with the same name as this module. Thus a plain import
# gives the class, not the module.
gpr_module = importlib.import_module(
    "UQpy.surrogates.gaussian_process.GaussianProcessRegression"
)


def fixed_model(config, datasets):
    """Return a model fitted with the fixed hyperparameters of a config."""
    c = parse_config(config)
    x, y = datasets[c["data"]]
    gp = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=predict_theta(c["data"], c["noise"]),
        regression_model=REGRESSIONS[c["regression"]](),
        noise=c["noise"],
        normalize=c["normalize"],
    )
    gp.fit(x, y)
    return gp, c


@pytest.mark.parametrize(
    "config", [c for c in PREDICT_CONFIGS if "_none_" in c and c.endswith("norm0")]
)
def test_predict_matches_sklearn(config, datasets, prediction_points):
    gp, c = fixed_model(config, datasets)
    x, y = datasets[c["data"]]
    theta = predict_theta(c["data"], c["noise"])
    points = prediction_points[c["data"]]
    mean, std = gp.predict(points, return_std=True)
    sk_mean, sk_std = sklearn_model("rbf", theta, c["noise"], x, y).predict(
        points, return_std=True
    )
    # scikit-learn gives the shape (m,) for one output.
    np.testing.assert_allclose(mean, sk_mean.reshape(mean.shape), rtol=1e-6, atol=1e-8)
    # UQpy gives the std of the latent function. scikit-learn adds the noise variance.
    noise_variance = theta[-1] ** 2 if c["noise"] else 0.0
    np.testing.assert_allclose(
        std**2 + noise_variance,
        sk_std.reshape(std.shape) ** 2,
        rtol=1e-6,
        atol=1e-8,
    )


def test_legacy_predict_values(fitted_rbf):
    """The old test_predict1 expected these values with 3 decimals."""
    points = np.array([[1], [np.pi / 2], [np.pi]])
    mean, std = fitted_rbf.predict(points, return_std=True)
    np.testing.assert_allclose(mean, [[0.54], [0.0], [-1.0]], atol=5e-4)
    np.testing.assert_allclose(std, 0.0, atol=5e-4)


@pytest.mark.parametrize("data", ["1d", "2d"])
def test_interpolates_training_data(data, datasets):
    x, y = datasets[data]
    theta = [1.0] * x.shape[1] + [1.5]
    gp = GaussianProcessRegression(kernel=RBF(), hyperparameters=theta)
    gp.fit(x, y)
    mean, std = gp.predict(x, return_std=True)
    np.testing.assert_allclose(mean, y, rtol=0, atol=1e-6)
    np.testing.assert_allclose(std, 0.0, rtol=0, atol=1e-4)


def test_std_positive_between_training_points(fitted_rbf, data_1d):
    x, _ = data_1d
    midpoints = (x[:-1] + x[1:]) / 2
    _, std = fitted_rbf.predict(midpoints, return_std=True)
    assert (std > 0).all()


@pytest.mark.parametrize("data", ["1d", "2d"])
@pytest.mark.parametrize("noise", [False, True])
def test_normalize_matches_rescaled_hyperparameters(data, noise, datasets):
    """With normalize=True and scaled hyperparameters, the predictions do not change.

    The constant regression term absorbs the shift of the mean. The jitter 1e-10 does
    not scale with sigma. Thus the test uses few training points and a small length
    scale. This keeps K well conditioned and the std large.
    """
    x, y = datasets[data]
    x, y = x[::4], y[::4]
    length = np.full(x.shape[1], 0.6)
    sigma, noise_std = 1.5, 0.05
    sx, sy = np.std(x, 0), np.std(y)
    theta = list(length) + [sigma] + ([noise_std] if noise else [])
    theta_scaled = (
        list(length / sx) + [sigma / sy] + ([noise_std / sy] if noise else [])
    )

    plain = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=theta,
        regression_model=ConstantRegression(),
        noise=noise,
    )
    scaled = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=theta_scaled,
        regression_model=ConstantRegression(),
        noise=noise,
        normalize=True,
    )
    plain.fit(x, y)
    scaled.fit(x, y)
    points = x + 0.3
    for a, b in zip(
        plain.predict(points, return_std=True), scaled.predict(points, return_std=True)
    ):
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)


# Regression test: the output shape depended on the input dimension.
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("normalize", [False, True])
def test_output_shapes(d, p, normalize):
    rng = np.random.RandomState(0)
    x = rng.rand(12, d)
    y = np.column_stack([np.sin(x.sum(1)) + k for k in range(p)])
    gp = GaussianProcessRegression(
        kernel=RBF(), hyperparameters=[1.0] * (d + 1), normalize=normalize
    )
    gp.fit(x, y)
    mean, std = gp.predict(rng.rand(5, d), return_std=True)
    expected = (5, p)
    assert mean.shape == expected
    assert std.shape == expected
    assert gp.predict(rng.rand(5, d)).shape == expected


# Regression test: the outputs were mixed for 1-D inputs, and the std had one column.
@pytest.mark.parametrize("data", ["1d", "2d"])
@pytest.mark.parametrize("normalize", [False, True])
def test_multi_output_columns_match_single_output(data, normalize, datasets):
    x, y = datasets[data]
    y2 = np.hstack([y, 3 * y**2 - 1])
    theta = [1.0] * x.shape[1] + [1.5]
    points = x[::4] + 0.1

    def fit(values):
        gp = GaussianProcessRegression(
            kernel=RBF(),
            hyperparameters=theta,
            regression_model=LinearRegression(),
            normalize=normalize,
        )
        gp.fit(x, values)
        return gp.predict(points, return_std=True)

    mean, std = fit(y2)
    for j in range(2):
        mean_j, std_j = fit(y2[:, j : j + 1])
        np.testing.assert_allclose(mean[:, [j]], mean_j, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(std[:, [j]], std_j, rtol=1e-8, atol=1e-10)


# Regression test: predict factorized K again on each call.
def test_predict_uses_cached_factorization(fitted_rbf, monkeypatch):
    calls = []

    def spy(function):
        def wrapper(*args, **kwargs):
            calls.append(function.__name__)
            return function(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(gpr_module, "cholesky", spy(gpr_module.cholesky))
    monkeypatch.setattr(np.linalg, "cholesky", spy(np.linalg.cholesky))
    fitted_rbf.predict(np.array([[1.0], [2.0]]), return_std=True)
    assert calls == []


# Regression test: the call changed the kernel parameter.
def test_predict_with_explicit_theta_has_no_side_effects(fitted_rbf):
    points = np.array([[0.5], [1.5]])
    parameter_before = np.copy(fitted_rbf.kernel.kernel_parameter)
    before = fitted_rbf.predict(points, return_std=True)
    fitted_rbf.predict(points, return_std=True, hyperparameters=np.array([0.3, 1.0]))
    np.testing.assert_array_equal(fitted_rbf.kernel.kernel_parameter, parameter_before)
    np.testing.assert_array_equal(fitted_rbf.predict(points, return_std=True), before)


# Regression test: predict with explicit hyperparameters used an old beta.
@pytest.mark.parametrize("normalize", [False, True])
def test_predict_explicit_theta_matches_fresh_fit(normalize, data_1d):
    x, y = data_1d
    theta2 = np.array([0.7, 1.3])
    a = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[2.0, 1.0],
        regression_model=LinearRegression(),
        normalize=normalize,
    )
    b = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=list(theta2),
        regression_model=LinearRegression(),
        normalize=normalize,
    )
    a.fit(x, y)
    b.fit(x, y)
    points = np.linspace(0, 5, 7).reshape(-1, 1)
    for value_a, value_b in zip(
        a.predict(points, True, hyperparameters=theta2), b.predict(points, True)
    ):
        np.testing.assert_allclose(value_a, value_b, rtol=1e-10, atol=1e-12)
