import numpy as np


from UQpy.surrogates.gaussian_process import (
    ConstantRegression,
    GaussianProcessRegression,
    NonNegative,
)
from UQpy.utilities.kernels.euclidean_kernels import RBF

# Constraint tolerance of FminCobyla.
CATOL = 2e-4


def test_nonnegative_constraint_satisfied(gpr3, nonnegative, data_1d):
    x, y = data_1d
    mean, std = gpr3.predict(nonnegative.constraint_points, return_std=True)
    assert (mean - nonnegative.z_value * std >= -CATOL).all()
    error = np.abs(y + 1.05 - gpr3.predict(x))
    assert (error <= nonnegative.observed_error + CATOL).all()


def expected_constraints(model, nonnegative, x, y):
    """Compute the NonNegative constraints directly from a model."""
    mean, std = model.predict(nonnegative.constraint_points, return_std=True)
    first = np.ravel(mean) - nonnegative.z_value * np.ravel(std)
    second = nonnegative.observed_error - np.abs(y - model.predict(x)).ravel()
    return np.concatenate([first, second])


# Regression test: predict with explicit hyperparameters used an old beta.
def test_constraint_values_match_fresh_fit(data_1d):
    """During a refit, the constraints use predict with new hyperparameters."""
    x, y = data_1d
    y = y + 1.05
    theta2 = np.array([0.7, 1.3])
    nonnegative = NonNegative(constraint_points=np.array([[1], [2], [3]]))
    fitted = GaussianProcessRegression(
        kernel=RBF(), hyperparameters=[2.0, 1.0], regression_model=ConstantRegression()
    )
    fitted.fit(x, y)
    function = nonnegative.define_arguments(x, fitted.values, fitted.predict)
    fresh = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=list(theta2),
        regression_model=ConstantRegression(),
    )
    fresh.fit(x, y)
    np.testing.assert_allclose(
        function(np.log10(theta2), nonnegative.kwargs),
        expected_constraints(fresh, nonnegative, x, y),
        rtol=1e-10,
        atol=1e-12,
    )


# Regression test: the output shape depended on the input dimension.
def test_nonnegative_constraint_size_2d(data_2d):
    x, y = data_2d
    y = y + 2
    gp = GaussianProcessRegression(kernel=RBF(), hyperparameters=[1.0, 1.0, 1.0])
    gp.fit(x, y)
    constraint_points = np.random.RandomState(0).uniform(-2, 2, size=(3, 2))
    nonnegative = NonNegative(constraint_points=constraint_points)
    function = nonnegative.define_arguments(x, gp.values, gp.predict)
    values = function(np.log10(gp.hyperparameters), nonnegative.kwargs)
    assert values.shape == (len(constraint_points) + len(x),)


def test_nonnegative_single_predict_and_handles_non_pd(data_1d):
    x, y = data_1d
    y = y + 1.05
    gp = GaussianProcessRegression(kernel=RBF(), hyperparameters=[1.0, 1.0])
    gp.fit(x, y)
    calls = []
    original = gp.predict

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    constraint_points = np.array([[1.0], [2.0], [3.0]])
    nonnegative = NonNegative(constraint_points=constraint_points)
    function = nonnegative.define_arguments(x, gp.values, spy)
    values = function(np.log10(gp.hyperparameters), nonnegative.kwargs)
    assert len(calls) == 1
    assert values.shape == (len(constraint_points) + len(x),)

    bad = function(np.array([3.0, 3.0]), nonnegative.kwargs)
    assert bad.shape == values.shape
    assert np.isfinite(bad).all() and (bad < 0).all()
