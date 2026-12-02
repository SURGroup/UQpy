import numpy as np
import pytest

from gp_helpers import basis_inputs

from UQpy.surrogates.gaussian_process import (
    ConstantRegression,
    LinearRegression,
    QuadraticRegression,
)

BASIS_INPUTS = basis_inputs()


def test_constant_regression():
    np.testing.assert_array_equal(
        ConstantRegression().r(np.array([[1, 0, -10]])), [[1.0]]
    )
    np.testing.assert_array_equal(
        ConstantRegression().r(np.array([[1], [0], [-10]])), [[1.0], [1.0], [1.0]]
    )


def test_linear_regression():
    np.testing.assert_array_equal(
        LinearRegression().r(np.array([[1, 0, -10]])), [[1.0, 1.0, 0.0, -10.0]]
    )
    np.testing.assert_array_equal(
        LinearRegression().r(np.array([[1], [0], [-10]])),
        [[1.0, 1.0], [1.0, 0.0], [1.0, -10.0]],
    )


def test_quadratic_regression():
    np.testing.assert_array_equal(
        QuadraticRegression().r(np.array([[1, 2, 3]])),
        [[1.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0, 6.0, 9.0]],
    )
    np.testing.assert_array_equal(
        QuadraticRegression().r(np.array([[1], [0], [-10]])),
        [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, -10.0, 100.0]],
    )


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_quadratic_matches_vectorized_formula(d):
    """Compare with a vectorized version. Phase 2 uses this version."""
    s = np.random.RandomState(d).uniform(-2, 2, size=(6, d))
    rows, cols = np.triu_indices(d)
    expected = np.hstack([np.ones((6, 1)), s, s[:, rows] * s[:, cols]])
    np.testing.assert_allclose(QuadraticRegression().r(s), expected, rtol=1e-14)
