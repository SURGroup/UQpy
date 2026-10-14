"""Tests for the PyTorch path of the TorchRBF and TorchMatern kernels."""

import importlib
import math

import numpy as np
import pytest
import torch
from gp_helpers import NU_VALUES, kernel_cases, make_torch_kernel
from sklearn.gaussian_process import kernels as sk_kernels
from torch.func import grad, jacrev, vmap

from UQpy.utilities.kernels import GaussianKernel
from UQpy.utilities.kernels.baseclass import (
    DifferentiableKernel,
    EuclideanKernel,
    Kernel,
)
from UQpy.utilities.kernels.euclidean_kernels import TorchRBF, TorchMatern

mp = pytest.importorskip("mpmath")
mp.mp.dps = 50

KERNEL_CASES = kernel_cases()
ALL_KERNELS = list(NU_VALUES)
GENERAL_NU = ["matern_1", "matern_2", "matern_3.7"]
AUTOGRAD_KERNELS = [k for k in ALL_KERNELS if k not in GENERAL_NU]
SMOOTH_KERNELS = ["rbf", "matern_1.5", "matern_2.5", "matern_inf"]

# d2k / dx_a dx'_a at x = x' is C / l_a**2.
MIXED_HESSIAN_CONSTANT = {
    "rbf": 1.0,
    "matern_inf": 1.0,
    "matern_2.5": 5.0 / 3.0,
    "matern_1.5": 3.0,
}
# d4k / dx_a^2 dx'_a^2 at x = x' is C / l_a**4. d4k / dx_a^2 dx'_b^2 (a != b) is C' / (l_a l_b)**2.
FOURTH_DERIVATIVE_CONSTANTS = {
    "rbf": (3.0, 1.0),
    "matern_inf": (3.0, 1.0),
    "matern_2.5": (25.0, 25.0 / 3.0),
}
# Thresholds of the series branch, read from the module so the test follows the code.
_matern_module = importlib.import_module(
    "UQpy.utilities.kernels.euclidean_kernels.TorchMatern"
)
SERIES_EPS = {
    "matern_1.5": _matern_module._EPS_MATERN_32,
    "matern_2.5": _matern_module._EPS_MATERN_52,
}


def tensor(a):
    return torch.as_tensor(np.asarray(a, dtype=float), dtype=torch.float64)


def mp_profile(name):
    """Return the closed form of k as a function of the scaled distance t > 0, in mpmath."""
    if name in ("rbf", "matern_inf"):
        return lambda t: mp.exp(-(t**2) / 2)
    if name == "matern_0.5":
        return lambda t: mp.exp(-t)
    if name == "matern_1.5":
        a = mp.sqrt(3)
        return lambda t: (1 + a * t) * mp.exp(-a * t)
    if name == "matern_2.5":
        a = mp.sqrt(5)
        return lambda t: (1 + a * t + a**2 * t**2 / 3) * mp.exp(-a * t)
    raise ValueError(name)


def exact_derivative(name, delta, length, order):
    """d^order k / dx^order for 1-D inputs at x - x' = delta > 0, with 50 digits."""
    f = mp_profile(name)
    return float(mp.diff(lambda d: f(d / length), mp.mpf(delta), order))


def torch_derivative(kernel, delta, length, order):
    """d^order k / dx^order for 1-D inputs at x - x' = delta, with autograd."""
    x_prime = tensor([0.3])
    length = tensor([length])

    def k(x):
        return kernel(x.reshape(1), x_prime, length)

    g = k
    for _ in range(order):
        g = grad(g)
    return g(tensor(0.3 + delta)).item()


def sklearn_matrix(name, x, s, length):
    nu = NU_VALUES[name]
    if nu is None:
        kernel = sk_kernels.RBF(length_scale=length)
    else:
        kernel = sk_kernels.Matern(length_scale=length, nu=nu)
    return kernel(np.asarray(x, dtype=float), np.asarray(s, dtype=float))


CASES = dict(KERNEL_CASES)
_rng = np.random.RandomState(11)
CASES["random"] = (
    _rng.uniform(-2, 2, (7, 3)),
    _rng.uniform(-2, 2, (5, 3)),
    np.array([0.7, 1.3, 2.0]),
)


# Values


@pytest.mark.parametrize("name", ALL_KERNELS)
@pytest.mark.parametrize("case", list(CASES))
def test_torch_matches_numpy_path(name, case):
    x, s, length = CASES[case]
    kernel = make_torch_kernel(name)
    kernel.kernel_parameter = length
    expected = kernel.calculate_kernel_matrix(
        np.asarray(x, float), np.asarray(s, float)
    )
    np.testing.assert_allclose(
        kernel.matrix(tensor(x), tensor(s), tensor(length)).numpy(),
        expected,
        rtol=1e-14,
        atol=1e-15,
    )


@pytest.mark.parametrize("name", ALL_KERNELS)
@pytest.mark.parametrize("case", list(CASES))
def test_torch_matches_sklearn(name, case):
    x, s, length = CASES[case]
    kernel = make_torch_kernel(name)
    np.testing.assert_allclose(
        kernel.matrix(tensor(x), tensor(s), tensor(length)).numpy(),
        sklearn_matrix(name, x, s, length),
        rtol=1e-10,
        atol=1e-14,
    )


@pytest.mark.parametrize("name", ALL_KERNELS)
def test_symmetric_unit_diagonal_psd(name):
    x, _, length = CASES["sym"]
    k = make_torch_kernel(name).matrix(tensor(x), tensor(x), tensor(length))
    assert torch.isfinite(k).all()
    torch.testing.assert_close(k, k.T, rtol=0, atol=1e-14)
    torch.testing.assert_close(
        torch.diagonal(k), torch.ones(len(x), dtype=torch.float64), rtol=0, atol=0
    )
    assert torch.linalg.eigvalsh(k).min() > -1e-10


@pytest.mark.parametrize("name", AUTOGRAD_KERNELS)
def test_equal_length_scales_give_isotropic_kernel(name):
    x, s, _ = CASES["random"]
    kernel = make_torch_kernel(name)
    anisotropic = kernel.matrix(tensor(x), tensor(s), tensor([0.9, 0.9, 0.9]))
    isotropic = kernel.matrix(tensor(x), tensor(s), tensor([0.9]))
    torch.testing.assert_close(anisotropic, isotropic, rtol=1e-15, atol=0)


# Stored and explicit hyperparameters


@pytest.mark.parametrize("name", AUTOGRAD_KERNELS)
def test_default_uses_kernel_parameter(name):
    x, s, length = CASES["random"]
    kernel = make_torch_kernel(name)
    kernel.kernel_parameter = length
    torch.testing.assert_close(
        kernel.matrix(tensor(x), tensor(s)),
        kernel.matrix(tensor(x), tensor(s), tensor(length)),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("name", AUTOGRAD_KERNELS)
def test_explicit_hyperparameters_leave_state(name):
    x, s, _ = CASES["random"]
    kernel = make_torch_kernel(name)
    stored = np.array([0.5, 0.6, 0.7])
    kernel.kernel_parameter = stored
    length = tensor([1.1, 1.2, 1.3]).requires_grad_(True)
    kernel.matrix(tensor(x), tensor(s), length).sum().backward()
    kernel.matrix(tensor(x), tensor(s)).sum()
    assert kernel.kernel_parameter is stored
    np.testing.assert_array_equal(kernel.kernel_parameter, [0.5, 0.6, 0.7])


# Interface


def test_class_hierarchy():
    for kernel in (
        TorchRBF(),
        TorchMatern(nu=0.5),
        TorchMatern(nu=2.5),
        TorchMatern(nu=2.0),
    ):
        assert isinstance(kernel, DifferentiableKernel)
        assert isinstance(kernel, EuclideanKernel)
        assert isinstance(kernel, Kernel)
    assert not isinstance(GaussianKernel(), DifferentiableKernel)


@pytest.mark.parametrize("name", ALL_KERNELS)
@pytest.mark.parametrize("d", [1, 3])
def test_hyperparameter_count(name, d):
    assert make_torch_kernel(name).hyperparameter_count(d) == d


@pytest.mark.parametrize(
    "name, order",
    [
        ("rbf", math.inf),
        ("matern_inf", math.inf),
        ("matern_2.5", 4),
        ("matern_1.5", 2),
        ("matern_0.5", 0),
        ("matern_1", None),
        ("matern_3.7", None),
    ],
)
def test_differentiable_order(name, order):
    assert make_torch_kernel(name).differentiable_order == order


class _Polynomial(DifferentiableKernel):
    """Non-stationary test kernel k = (x . x' + c)**2. It checks that the interface does not
    assume stationarity."""

    differentiable_order = math.inf

    def __init__(self, kernel_parameter=1.0):
        super().__init__(kernel_parameter)

    def calculate_kernel_matrix(self, x, s):
        raise NotImplementedError

    def hyperparameter_count(self, dimension):
        return 1

    def _evaluate(self, x, x_prime, hyperparameters):
        return ((x * x_prime).sum(-1) + hyperparameters[0]) ** 2


def test_nonstationary_kernel_contract():
    x, s, _ = CASES["random"]
    kernel = _Polynomial()
    c = tensor([0.5])
    k = kernel.matrix(tensor(x), tensor(s), c)
    # The matrix product sums in a different order than the kernel.
    expected = (tensor(x) @ tensor(s).T + 0.5) ** 2
    torch.testing.assert_close(k, expected, rtol=1e-14, atol=0)
    # Pointwise call, vmap and jacrev work on the same definition.
    nested = vmap(vmap(kernel, in_dims=(None, 0, None)), in_dims=(0, None, None))
    torch.testing.assert_close(nested(tensor(x), tensor(s), c), k, rtol=1e-15, atol=0)
    jacobian = jacrev(kernel, argnums=0)(tensor(x)[0], tensor(s)[0], c)
    expected_jacobian = 2 * (tensor(x)[0] @ tensor(s)[0] + 0.5) * tensor(s)[0]
    torch.testing.assert_close(jacobian, expected_jacobian, rtol=1e-14, atol=0)


# Shapes


@pytest.mark.parametrize("name", ALL_KERNELS)
def test_pointwise_matches_matrix(name):
    x, s, length = CASES["random"]
    kernel = make_torch_kernel(name)
    k = kernel.matrix(tensor(x), tensor(s), tensor(length))
    for i in range(len(x)):
        for j in range(len(s)):
            value = kernel(tensor(x[i]), tensor(s[j]), tensor(length))
            assert value.shape == ()
            torch.testing.assert_close(value, k[i, j], rtol=1e-15, atol=0)


@pytest.mark.parametrize("name", ALL_KERNELS)
def test_batched_leading_dimensions(name):
    rng = np.random.RandomState(5)
    x, s, length = rng.rand(4, 6, 2), rng.rand(4, 3, 2), tensor([0.6, 1.4])
    kernel = make_torch_kernel(name)
    batched = kernel(tensor(x)[:, :, None, :], tensor(s)[:, None, :, :], length)
    assert batched.shape == (4, 6, 3)
    for b in range(4):
        torch.testing.assert_close(
            batched[b],
            kernel.matrix(tensor(x[b]), tensor(s[b]), length),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("name", AUTOGRAD_KERNELS)
def test_torch_func_compatible(name):
    x, s, length = CASES["random"]
    kernel = make_torch_kernel(name)
    nested = vmap(vmap(kernel, in_dims=(None, 0, None)), in_dims=(0, None, None))
    torch.testing.assert_close(
        nested(tensor(x), tensor(s), tensor(length)),
        kernel.matrix(tensor(x), tensor(s), tensor(length)),
        rtol=1e-15,
        atol=0,
    )
    jacobian = jacrev(kernel, argnums=0)(tensor(x[0]), tensor(s[0]), tensor(length))
    assert jacobian.shape == (3,) and torch.isfinite(jacobian).all()


# Input derivatives


@pytest.mark.parametrize("name", list(MIXED_HESSIAN_CONSTANT))
@pytest.mark.parametrize("d", [1, 2, 3])
def test_mixed_hessian_at_zero(name, d):
    kernel = make_torch_kernel(name)
    length = tensor([0.5, 1.2, 2.0][:d])
    x = tensor([0.3, -0.4, 1.1][:d])
    hessian = jacrev(jacrev(kernel, argnums=0), argnums=1)(x, x, length)
    expected = torch.diag(MIXED_HESSIAN_CONSTANT[name] / length**2)
    torch.testing.assert_close(hessian, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("name", list(FOURTH_DERIVATIVE_CONSTANTS))
def test_fourth_derivative_at_zero(name):
    kernel = make_torch_kernel(name)
    length = tensor([0.5, 1.2])
    x = tensor([0.3, -0.4])
    fourth = jacrev(
        jacrev(jacrev(jacrev(kernel, argnums=1), argnums=1), argnums=0), argnums=0
    )(x, x, length)
    same, cross = FOURTH_DERIVATIVE_CONSTANTS[name]
    # fourth[b, b, a, a] = d4k / dx'_b dx'_b dx_a dx_a
    for a in range(2):
        np.testing.assert_allclose(
            fourth[a, a, a, a].item(), same / length[a].item() ** 4, rtol=1e-12
        )
    np.testing.assert_allclose(
        fourth[1, 1, 0, 0].item(),
        cross / (length[0] * length[1]).item() ** 2,
        rtol=1e-12,
    )


@pytest.mark.parametrize("name", AUTOGRAD_KERNELS)
@pytest.mark.parametrize("r", [1e-3, 0.1, 1.0, 3.0])
def test_derivatives_away_from_zero(name, r):
    kernel = make_torch_kernel(name)
    length = 0.7
    max_order = min(kernel.differentiable_order, 4)
    if name == "matern_0.5":
        max_order = 2  # Smooth away from zero.
    for order in range(max_order + 1):
        expected = exact_derivative(name, r * length, length, order)
        actual = torch_derivative(kernel, r * length, length, order)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", SMOOTH_KERNELS)
def test_no_nan_with_create_graph(name):
    kernel = make_torch_kernel(name)
    x = tensor([[0.0, 0.0], [0.5, 1.0], [0.0, 0.0], [1.5, -0.5]])
    x_a = x.clone().requires_grad_(True)
    x_b = x.clone().requires_grad_(True)
    length = tensor([0.8, 1.3])
    value = kernel.matrix(x_a, x_b, length).sum()
    for i in range(min(kernel.differentiable_order, 4)):
        (g,) = torch.autograd.grad(value, x_a if i % 2 == 0 else x_b, create_graph=True)
        assert torch.isfinite(g).all()
        value = g.sum()


# Series branch near zero distance


@pytest.mark.parametrize("name", list(SERIES_EPS))
def test_branch_agreement_near_eps(name):
    kernel = make_torch_kernel(name)
    length = 0.5
    eps = SERIES_EPS[name]
    # Compare each point with the exact value at the same point. Below eps: series branch.
    # Above eps: closed form. The tolerances are the measured worst errors, with a margin.
    tolerances = {
        "matern_1.5": {0: 1e-15, 2: 1e-14},
        "matern_2.5": {0: 1e-15, 2: 1e-13, 4: 5e-5},
    }[name]
    for fraction in [0.2, 0.6, 0.99]:
        for scale in (fraction, 1 / fraction):
            delta = math.sqrt(eps * scale) * length
            for order, tolerance in tolerances.items():
                np.testing.assert_allclose(
                    torch_derivative(kernel, delta, length, order),
                    exact_derivative(name, delta, length, order),
                    rtol=tolerance,
                )


# Length-scale gradients


@pytest.mark.parametrize("name", AUTOGRAD_KERNELS)
def test_length_scale_gradient_finite(name):
    kernel = make_torch_kernel(name)
    x = tensor([[0.0, 0.0], [0.5, 1.0], [0.0, 0.0], [1.5, -0.5]])
    jacobian = torch.autograd.functional.jacobian(
        lambda length: kernel.matrix(x, x, length), tensor([0.8, 1.3])
    )
    assert torch.isfinite(jacobian).all()
    # Coincident points: k = 1 for all length scales.
    for i, j in [(0, 0), (1, 1), (0, 2), (2, 0)]:
        torch.testing.assert_close(
            jacobian[i, j], torch.zeros(2, dtype=torch.float64), rtol=0, atol=0
        )


@pytest.mark.parametrize("name", AUTOGRAD_KERNELS)
def test_length_scale_gradient_matches_finite_difference(name):
    kernel = make_torch_kernel(name)
    x, s, _ = CASES["random"]
    length = tensor([0.7, 1.3, 2.0])

    def f(l):
        return kernel.matrix(tensor(x), tensor(s), l).sum()

    analytic = torch.autograd.functional.jacobian(f, length)
    step = 1e-6
    numeric = torch.zeros(3, dtype=torch.float64)
    for i in range(3):
        e = torch.zeros(3, dtype=torch.float64)
        e[i] = step
        numeric[i] = (f(length + e) - f(length - e)) / (2 * step)
    torch.testing.assert_close(analytic, numeric, rtol=1e-6, atol=1e-9)


# General nu


@pytest.mark.parametrize("name", GENERAL_NU)
def test_general_nu_rejects_grad(name):
    x, s, length = CASES["random"]
    kernel = make_torch_kernel(name)
    with pytest.raises(NotImplementedError, match="does not support derivatives"):
        kernel.matrix(tensor(x).requires_grad_(True), tensor(s), tensor(length))
    with pytest.raises(NotImplementedError, match="does not support derivatives"):
        kernel.matrix(tensor(x), tensor(s), tensor(length).requires_grad_(True))


# Input checks


def test_rejects_float32_and_numpy():
    x = torch.rand(4, 2)
    with pytest.raises(TypeError, match="float64"):
        TorchRBF().matrix(x, x, torch.ones(2))
    with pytest.raises(TypeError, match="torch.Tensor"):
        TorchRBF().matrix(np.ones((4, 2)), np.ones((4, 2)), tensor([1.0, 1.0]))


def test_rejects_wrong_hyperparameter_count():
    x = tensor(np.ones((4, 3)))
    with pytest.raises(ValueError, match="needs 3 hyperparameters"):
        TorchRBF().matrix(x, x, tensor([1.0, 2.0]))


def test_rejects_multidimensional_hyperparameters():
    x = tensor(np.ones((4, 4)))
    with pytest.raises(ValueError, match="0-D or 1-D"):
        TorchRBF().matrix(x, x, torch.ones((2, 2), dtype=torch.float64))
