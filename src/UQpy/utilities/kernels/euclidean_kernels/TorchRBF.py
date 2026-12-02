import math
from typing import Union

import torch

from UQpy.utilities.kernels.baseclass.DifferentiableKernel import DifferentiableKernel
from UQpy.utilities.kernels.euclidean_kernels.RBF import RBF


class TorchRBF(DifferentiableKernel, RBF):
    """
    RBF kernel with a PyTorch path that supports autograd.

    The NumPy method :meth:`calculate_kernel_matrix` is the one of :class:`.RBF`. The PyTorch path is
    :meth:`__call__` and :meth:`matrix`. :class:`.GaussianProcessRegression` uses this class;
    it converts an :class:`.RBF` to it.
    """

    differentiable_order = math.inf

    def __init__(self, kernel_parameter: Union[int, float] = 1.0):
        super().__init__(kernel_parameter)

    def hyperparameter_count(self, dimension: int) -> int:
        """The hyperparameters are the length scales, one for each input dimension."""
        return dimension

    def _evaluate(
        self, x: torch.Tensor, x_prime: torch.Tensor, hyperparameters: torch.Tensor
    ) -> torch.Tensor:
        # u is a polynomial in the inputs. exp(-u / 2) has no square root, thus all
        # derivatives are exact, also at zero distance.
        u = (((x - x_prime) / hyperparameters) ** 2).sum(-1)
        return torch.exp(-0.5 * u)
