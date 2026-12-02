import math
from typing import Optional, Union

import numpy as np
import torch
from scipy.special import gamma, kv

from UQpy.utilities.kernels.baseclass.DifferentiableKernel import DifferentiableKernel
from UQpy.utilities.kernels.euclidean_kernels.Matern import Matern

# Thresholds for the Taylor series near zero distance, in u = r**2 (scaled squared distance).
# The closed forms contain sqrt(u). At u = 0 its derivative is infinite, and autograd gives
# 0 * inf = NaN. Below the threshold, a series in u (no square root) replaces the closed form.
# Below the threshold, the series error in the derivatives increases with r. Above it, the closed
# form loses accuracy in high derivatives when r is small. Each threshold balances the two errors
# (measured against 50-digit values):
# - Matern 3/2: the closed form stays accurate down to r = 1e-16. Worst 2nd-derivative error 3e-16.
# - Matern 5/2: worst 4th-derivative error about 1.2e-5 on both sides; 2nd derivatives about 1e-15.
_EPS_MATERN_32 = 1e-32
_EPS_MATERN_52 = 3e-12


def _split_branches(u: torch.Tensor, eps: float):
    """
    Return the mask for the series branch and the safe arguments of the two branches.

    The "double where": each branch gets an argument that is finite in its own formula. A plain torch.where
    sends gradients through both branches, and 0 * NaN = NaN.
    """
    small = u < eps
    u_closed = torch.where(small, torch.ones_like(u), u)
    u_series = torch.where(small, u, torch.zeros_like(u))
    return small, u_closed, u_series


def _matern_12(u: torch.Tensor) -> torch.Tensor:
    # Not differentiable in the inputs at u = 0. Use the value 1 at u = 0 exactly. This also gives
    # the correct limit 0 for the length-scale gradient at coincident points.
    zero = u == 0
    r = torch.sqrt(torch.where(zero, torch.ones_like(u), u))
    return torch.where(zero, torch.ones_like(u), torch.exp(-r))


def _matern_32(u: torch.Tensor) -> torch.Tensor:
    small, u_closed, u_series = _split_branches(u, _EPS_MATERN_32)
    r = torch.sqrt(3.0 * u_closed)
    closed = (1.0 + r) * torch.exp(-r)
    # k = 1 - (3/2) u + sqrt(3) u^(3/2) - ... The u^(3/2) term has zero derivatives up to
    # 2nd order at u = 0 and can not be differentiated there by autograd. Thus it is not used.
    series = 1.0 - 1.5 * u_series
    return torch.where(small, series, closed)


def _matern_52(u: torch.Tensor) -> torch.Tensor:
    small, u_closed, u_series = _split_branches(u, _EPS_MATERN_52)
    r = torch.sqrt(5.0 * u_closed)
    closed = (1.0 + r + r * r / 3.0) * torch.exp(-r)
    # k = 1 - (5/6) u + (25/24) u^2 - (5 sqrt(5) / 9) u^(5/2) + ... The u^(5/2) term has zero
    # derivatives up to 4th order at u = 0. Thus it is not used.
    series = 1.0 - (5.0 / 6.0) * u_series + (25.0 / 24.0) * u_series**2
    return torch.where(small, series, closed)


class TorchMatern(DifferentiableKernel, Matern):
    def __init__(self, kernel_parameter: Union[int, float] = 1, nu=1.5):
        """
        Matern kernel with a PyTorch path that supports autograd.

        The NumPy method :meth:`calculate_kernel_matrix` is the one of :class:`.Matern`. The PyTorch path
        (:meth:`__call__`, :meth:`matrix`) supports autograd for nu=0.5, 1.5, 2.5 and infinity.
        For other values of nu, it computes values with SciPy and does not support derivatives.
        :class:`.GaussianProcessRegression` uses this class; it converts a :class:`.Matern` to it.

        :params nu: Shape parameter. For nu=0.5, 1.5, 2.5 and infinity, matern coincides with the exponential,
         matern-3/2, matern-5/2 and RBF covariance function, respectively.
        """
        super().__init__(kernel_parameter, nu)

    @property
    def differentiable_order(self) -> Optional[float]:
        """Highest total order of exact input derivatives. :any:`None` for a general nu (no autograd)."""
        if np.isclose(self.nu, 0.5):
            return 0
        if np.isclose(self.nu, 1.5):
            return 2
        if np.isclose(self.nu, 2.5):
            return 4
        if self.nu == np.inf:
            return math.inf
        return None

    def hyperparameter_count(self, dimension: int) -> int:
        """The hyperparameters are the length scales, one for each input dimension."""
        return dimension

    def _evaluate(
        self, x: torch.Tensor, x_prime: torch.Tensor, hyperparameters: torch.Tensor
    ) -> torch.Tensor:
        u = (((x - x_prime) / hyperparameters) ** 2).sum(-1)
        if np.isclose(self.nu, 0.5):
            return _matern_12(u)
        if np.isclose(self.nu, 1.5):
            return _matern_32(u)
        if np.isclose(self.nu, 2.5):
            return _matern_52(u)
        if self.nu == np.inf:
            return torch.exp(-0.5 * u)
        return self._general_nu(x, x_prime, hyperparameters, u)

    def _general_nu(self, x, x_prime, hyperparameters, u):
        if any(t.requires_grad for t in (x, x_prime, hyperparameters)):
            raise NotImplementedError(
                f"UQpy: Matern with nu={self.nu} does not support derivatives. "
                "Use nu=0.5, 1.5, 2.5 or infinity for derivatives."
            )
        stack = np.sqrt(2 * self.nu) * np.sqrt(u.detach().cpu().numpy())
        tmp = 1 / (gamma(self.nu) * (2 ** (self.nu - 1)))
        # At zero distance, the formula gives 0 * inf. The correct value is 1.
        with np.errstate(invalid="ignore"):
            values = tmp * stack**self.nu * kv(self.nu, stack)
        values = np.where(stack == 0, 1.0, values)
        return torch.as_tensor(values, dtype=torch.float64, device=u.device)
