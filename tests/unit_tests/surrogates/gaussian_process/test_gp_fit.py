import numpy as np
import pytest


from UQpy.surrogates.gaussian_process import GaussianProcessRegression
from UQpy.utilities.FminCobyla import FminCobyla
from UQpy.utilities.kernels.euclidean_kernels import RBF
from UQpy.utilities.MinimizeOptimizer import MinimizeOptimizer

nll = GaussianProcessRegression.log_likelihood


class RecordingOptimizer(MinimizeOptimizer):
    """L-BFGS-B optimizer that keeps a record of the start points."""

    def __init__(self):
        super().__init__(method="L-BFGS-B")
        self.start_points = []

    def optimize(self, function, initial_guess, args=(), jac=False):
        self.start_points.append(np.copy(initial_guess))
        return super().optimize(function, initial_guess, args=args, jac=jac)


def multistart_model(optimizer, random_state=5):
    return GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[1.0, 1.0],
        optimizer=optimizer,
        bounds=[[0.1, 10], [0.1, 10]],
        optimizations_number=4,
        random_state=random_state,
    )


# Regression test: the start points did not use random_state.
def test_start_points_reproducible_with_random_state(data_1d):
    x, y = data_1d
    starts = []
    for _ in range(2):
        np.random.seed(None)
        optimizer = RecordingOptimizer()
        multistart_model(optimizer).fit(x, y)
        starts.append(np.array(optimizer.start_points))
    np.testing.assert_array_equal(starts[0], starts[1])


# Regression test: the start points did not use random_state.
def test_fit_does_not_use_global_random_state(data_1d):
    x, y = data_1d
    np.random.seed(0)
    before = np.random.get_state()[1].copy(), np.random.get_state()[2]
    multistart_model(RecordingOptimizer()).fit(x, y)
    after = np.random.get_state()
    np.testing.assert_array_equal(after[1], before[0])
    assert after[2] == before[1]


def test_first_start_point_is_initial_hyperparameters(data_1d):
    x, y = data_1d
    optimizer = RecordingOptimizer()
    multistart_model(optimizer).fit(x, y)
    np.testing.assert_allclose(optimizer.start_points[0], np.log10([1.0, 1.0]))


def test_refit_updates_state(data_1d):
    """AdaptiveKriging calls fit again on the same object, with more samples."""
    x, y = data_1d
    gp = GaussianProcessRegression(kernel=RBF(), hyperparameters=[1.0, 1.5])
    gp.fit(x[::2], y[::2])
    first = gp.predict(x[1::2])
    gp.fit(x, y)
    assert gp.samples.shape == x.shape
    assert gp.cc.shape == (len(x), len(x))
    second = gp.predict(x[1::2])
    assert not np.allclose(first, second)
    np.testing.assert_allclose(second, y[1::2], rtol=0, atol=1e-6)


def test_refit_with_optimizer(data_1d):
    x, y = data_1d
    gp = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[1.0, 1.0],
        optimizer=MinimizeOptimizer(method="L-BFGS-B"),
        bounds=[[0.1, 10], [0.1, 10]],
        random_state=0,
    )
    gp.fit(x[::2], y[::2])
    gp.fit(x, y, optimizations_number=1)
    # The optimum has a large length scale. Thus K is badly conditioned.
    mean = gp.predict(x)
    np.testing.assert_allclose(mean, y, rtol=0, atol=1e-5)


@pytest.mark.parametrize("noise", [False, True])
def test_default_bounds(noise):
    theta = [1.0, 1.0, 0.1] if noise else [1.0, 1.0]
    gp = GaussianProcessRegression(kernel=RBF(), hyperparameters=theta, noise=noise)
    expected = [[1e-3, 1e3]] * len(theta)
    if noise:
        expected[-1] = [1e-10, 1e-1]
    assert gp.bounds == expected
    assert gp.bounds[0] is not gp.bounds[1]


@pytest.mark.parametrize(
    "theta, noise", [([2.852, 2.959], True), ([2.852, 2.959, 0.1, 0.1], False)]
)
def test_hyperparameters_length(theta, noise, data_1d):
    x, y = data_1d
    gp = GaussianProcessRegression(kernel=RBF(), hyperparameters=theta, noise=noise)
    with pytest.raises(RuntimeError):
        gp.fit(x, y)


# Regression test: FminCobyla failed without constraints or bounds.
def test_cobyla_without_constraints(data_1d):
    x, y = data_1d
    start = [2.852, 2.959, 0.001]
    with pytest.warns(DeprecationWarning, match="FminCobyla is deprecated"):
        optimizer = FminCobyla()
    gp = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=start,
        optimizer=optimizer,
        noise=True,
        random_state=1,
    )
    gp.fit(x, y)
    value = nll(np.log10(gp.hyperparameters), RBF(), x, y, True, None)
    assert value <= nll(np.log10(start), RBF(), x, y, True, None)


# Regression test: a Cholesky error stopped the optimization.
# The finite difference gradient of SciPy computes inf - inf at the first start point.
@pytest.mark.filterwarnings("ignore:invalid value encountered in subtract")
def test_fit_continues_after_not_positive_definite_start(data_1d):
    """The first start point makes K not positive definite. The other start points
    are good. The fit must use the best good result."""
    x, y = data_1d
    gp = GaussianProcessRegression(
        kernel=RBF(),
        hyperparameters=[1e3, 1e3],
        optimizer=MinimizeOptimizer(method="L-BFGS-B"),
        bounds=[[1e-1, 1e3], [1e-1, 1e3]],
        optimizations_number=4,
        random_state=0,
    )
    gp.fit(x, y)
    assert np.isfinite(nll(np.log10(gp.hyperparameters), RBF(), x, y, False, None))
