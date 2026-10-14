from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np
import torch

from UQpy.utilities.kernels.baseclass.EuclideanKernel import EuclideanKernel


class DifferentiableKernel(EuclideanKernel, ABC):
    """
    Blueprint for Euclidean kernels with a PyTorch path that supports autograd.

    The kernel keeps its hyperparameters in :py:attr:`kernel_parameter`. The PyTorch path is :meth:`__call__` and
    :meth:`matrix`. If :code:`hyperparameters` is :any:`None`, they use :py:attr:`kernel_parameter`. Otherwise they use
    the given values. They never change :py:attr:`kernel_parameter`.

    All tensors must be :code:`torch.float64`. The kernel makes no assumption about stationarity.
    """

    differentiable_order: Optional[float] = None
    """Highest total order of input derivatives that is exact at all points, coincident points included. The order
    counts the derivatives with respect to :code:`x` and :code:`x_prime` together. :any:`None` means that the kernel
    does not support autograd."""

    @abstractmethod
    def hyperparameter_count(self, dimension: int) -> int:
        """
        Return the number of kernel hyperparameters for inputs of this dimension.

        :param dimension: Input dimension :math:`d`.
        """
        pass

    def __call__(
        self,
        x: torch.Tensor,
        x_prime: torch.Tensor,
        hyperparameters: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Evaluate the kernel for pairs of points. The leading dimensions broadcast. The last dimension is the input
        dimension :math:`d`.

        :param x: Tensor of shape :code:`(..., d)`.
        :param x_prime: Tensor of shape :code:`(..., d)`.
        :param hyperparameters: Tensor of shape :code:`(hyperparameter_count(d),)`. If :any:`None`, the method uses
         :py:attr:`kernel_parameter`.
        :return: Tensor of the broadcast leading shape.
        """
        hyperparameters = self._resolve_hyperparameters(hyperparameters, x)
        self._check_inputs(x, x_prime, hyperparameters)
        return self._evaluate(x, x_prime, hyperparameters)

    def matrix(
        self,
        x: torch.Tensor,
        x_prime: torch.Tensor,
        hyperparameters: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Return the kernel matrix.

        :param x: Tensor of shape :code:`(n, d)`.
        :param x_prime: Tensor of shape :code:`(m, d)`.
        :param hyperparameters: Tensor of shape :code:`(hyperparameter_count(d),)`. If :any:`None`, the method uses
         :py:attr:`kernel_parameter`.
        :return: Tensor of shape :code:`(n, m)`.
        """
        return self(x[:, None, :], x_prime[None, :, :], hyperparameters)

    @abstractmethod
    def _evaluate(
        self, x: torch.Tensor, x_prime: torch.Tensor, hyperparameters: torch.Tensor
    ) -> torch.Tensor:
        """Kernel-specific computation. It must be a pure function of its arguments."""
        pass

    def _resolve_hyperparameters(
        self, hyperparameters: Optional[torch.Tensor], x: torch.Tensor
    ) -> torch.Tensor:
        if hyperparameters is not None:
            return hyperparameters
        # Make a new tensor. The stored kernel_parameter does not change.
        stored = np.asarray(self.kernel_parameter, dtype=float)
        device = x.device if isinstance(x, torch.Tensor) else None
        return torch.tensor(stored, dtype=torch.float64, device=device)

    def _check_inputs(
        self,
        x: Union[torch.Tensor, object],
        x_prime: Union[torch.Tensor, object],
        hyperparameters: Union[torch.Tensor, object],
    ):
        for name, value in (
            ("x", x),
            ("x_prime", x_prime),
            ("hyperparameters", hyperparameters),
        ):
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"UQpy: '{name}' must be a torch.Tensor, not {type(value).__name__}."
                )
            if value.dtype != torch.float64:
                raise TypeError(
                    f"UQpy: '{name}' must have dtype torch.float64, not {value.dtype}."
                )
        dimension = x.shape[-1]
        if x_prime.shape[-1] != dimension:
            raise ValueError(
                "UQpy: 'x' and 'x_prime' must have the same last dimension."
            )
        if hyperparameters.ndim > 1:
            raise ValueError(
                f"UQpy: 'hyperparameters' must be 0-D or 1-D, not {hyperparameters.ndim}-D."
            )
        count = self.hyperparameter_count(dimension)
        if hyperparameters.numel() not in (1, count):
            raise ValueError(
                f"UQpy: The kernel needs {count} hyperparameters for inputs of dimension {dimension}, "
                f"not {hyperparameters.numel()}."
            )
