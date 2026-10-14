import inspect
import logging
import math

import numpy as np
import torch
from beartype import beartype

from UQpy.utilities.Utilities import process_random_state
from UQpy.surrogates.baseclass.Surrogate import Surrogate
from UQpy.utilities.ValidationTypes import RandomStateType
from UQpy.utilities.kernels.baseclass.DifferentiableKernel import DifferentiableKernel
from UQpy.utilities.kernels.baseclass.Kernel import Kernel
from UQpy.utilities.kernels.euclidean_kernels import Matern, RBF, TorchMatern, TorchRBF
from UQpy.utilities.MinimizeOptimizer import HESSIAN_METHODS
from UQpy.surrogates.gaussian_process.constraints.baseclass.Constraints import (
    ConstraintsGPR,
)

# Value added to the diagonal of K before the Cholesky factorization.
_JITTER = 1e-10


def _accepts_call_options(optimizer):
    """True if optimizer.optimize accepts bounds and constraints for one call."""
    try:
        parameters = inspect.signature(optimizer.optimize).parameters
    except (TypeError, ValueError):
        return False
    return all(
        name in parameters for name in ("bounds", "constraints", "constraint_arguments")
    )


def _differentiable(kernel) -> DifferentiableKernel:
    """
    Return the kernel with a PyTorch path. An :class:`.RBF` or :class:`.Matern` becomes a :class:`.TorchRBF` or
    :class:`.TorchMatern` with the same parameters. The given kernel does not change.
    """
    if isinstance(kernel, DifferentiableKernel):
        return kernel
    if type(kernel) is RBF:
        return TorchRBF(kernel.kernel_parameter)
    if type(kernel) is Matern:
        return TorchMatern(kernel.kernel_parameter, nu=kernel.nu)
    raise TypeError(
        f"UQpy: GaussianProcessRegression needs a DifferentiableKernel, for example TorchRBF or TorchMatern, "
        f"not {type(kernel).__name__}."
    )


def _tensor(array):
    """Return a float64 CPU tensor. NumPy float64 arrays share their memory."""
    if isinstance(array, torch.Tensor):
        return array
    return torch.as_tensor(np.asarray(array, dtype=float), dtype=torch.float64)


class GaussianProcessRegression(Surrogate):
    @beartype
    def __init__(
        self,
        kernel: Kernel,
        hyperparameters: list,
        regression_model=None,
        optimizer=None,
        bounds=None,
        optimize_constraints: ConstraintsGPR = None,
        optimizations_number: int = 1,
        normalize: bool = False,
        noise: bool = False,
        random_state: RandomStateType = None,
    ):
        """
        GaussianProcessRegressor an Gaussian process regression-based surrogate model to predict the model output at
        new sample points.

        :param kernel: `kernel` specifies and evaluates the kernel. The GP needs a kernel with a PyTorch path, that is
         a :class:`.DifferentiableKernel`, for example :class:`.TorchRBF` or :class:`.TorchMatern`. An :class:`.RBF`
         or :class:`.Matern` is also accepted: the GP then uses a :class:`.TorchRBF` or :class:`.TorchMatern` with the
         same parameters. Other kernels raise a :class:`TypeError`. After :meth:`fit`, the kernel's
         `kernel_parameter` holds the fitted kernel hyperparameters.
        :param hyperparameters: List or array of initial values for the kernel hyperparameters/scale parameters. This
         input attribute defines the dimension of input training point, thus its length/shape should be equal to the
         input dimension plus one (d+1), this list/array includes 'd' length scale and process standard deviation. In
         case of noisy observations/output, its length/shape should be equal to the input dimension plus two (d+2), this
         list/array includes 'd' lengthscales, process standard deviation and noise variance.
        :param regression_model: A class object, which computes the basis function at a sample point. If
         regression_model is None, this class will train GP with regression.
         Default: None
        :param bounds: This input attribute defines the bounds of the loguniform distributions, which randomly generates
         new starting point for optimization problem to estimate maximum likelihood estimator. This should be a closed
         bound.
         Default: [10**-3, 10**3] for each hyperparameter and [10**-10, 10**-1] for variance in noise (if applicable).
        :param optimizations_number: Number of times MLE optimization problem is to be solved with a random starting
         point. Default: 1.
        :param normalize: Boolean flag used in case data normalization is required.
        :param optimizer: A class object of 'MinimizeOptimizer' or 'FminCobyla' from UQpy.utilities module. If optimizer
         is not defined, this class will not solve MLE problem and predictions will be based on hyperparameters provided
         as input.
         Default: None.
        :param noise: Boolean flag used in case of noisy training data.
         Default: False
        :param random_state: Random seed used to initialize the pseudo-random number generator. If an integer is
         provided, this sets the seed for an object of :class:`numpy.random.RandomState`. Otherwise, the
         object itself can be passed directly.
        """
        self.regression_model = regression_model
        # Raise now if the kernel has no PyTorch path and is not an RBF or Matern.
        _differentiable(kernel)
        self.kernel = kernel
        self.hyperparameters = np.array(hyperparameters)
        self.bounds = bounds
        self.optimizer = optimizer
        self.optimizations_number = optimizations_number
        self.optimize_constraints = optimize_constraints
        self.normalize = normalize
        self.noise = noise
        self.logger = logging.getLogger(__name__)

        # Variables are used outside the __init__
        self.samples = None
        self.values = None
        self.sample_mean, self.sample_std = None, None
        self.value_mean, self.value_std = None, None
        self.K = None
        self.mu = 0
        # PyTorch core: the regression basis and the factorization from fit.
        self._F = None
        self._L, self._alpha, self._beta = None, None, None
        self.random_state = process_random_state(random_state)

        if bounds is None:
            optimizer_bounds = getattr(self.optimizer, "_bounds", None)
            if optimizer_bounds is None:
                self._define_bounds()
            else:
                self.bounds = optimizer_bounds

        self.jac = False

    @property
    def beta(self):
        """Regression coefficients."""
        return None if self._beta is None else self._beta.numpy()

    @property
    def F(self):
        """Regression basis at the training points."""
        return None if self._F is None else self._F.numpy()

    @property
    def cc(self):
        """Lower Cholesky factor of the covariance matrix of the training points."""
        return None if self._L is None else self._L.numpy()

    @property
    def alpha_(self):
        """The solution of :code:`K alpha = y - mu`."""
        return None if self._alpha is None else self._alpha.numpy()

    def _training_data(self):
        """
        The training data as the kernel sees it, normalized with the statistics from :meth:`fit` if :code:`normalize`
        is set. Tensors of shape :code:`(n, d)` and :code:`(n, p)`. They are not stored: :code:`samples`,
        :code:`values` and the statistics hold the same information.
        """
        s, y = self.samples, self.values
        if self.normalize:
            s = (s - self.sample_mean) / self.sample_std
            y = (y - self.value_mean) / self.value_std
        return _tensor(s), _tensor(y)

    @property
    def _torch_kernel(self) -> DifferentiableKernel:
        """The kernel with a PyTorch path, used for all computations. :py:attr:`kernel` stays as given."""
        return _differentiable(self.kernel)

    def _define_bounds(self):
        bounds_ = [[10**-3, 10**3] for _ in range(self.hyperparameters.shape[0])]
        if self.noise:
            bounds_[-1] = [10**-10, 10**-1]
        self.bounds = bounds_

    def fit(
        self,
        samples,
        values,
        optimizations_number=None,
        hyperparameters=None,
    ):
        """
        Fit the surrogate model using the training samples and the corresponding model values.

        The user can run this method multiple time after initiating the :class:`.GaussianProcessRegressor` class object.

        This method updates the samples and parameters of the :class:`.GaussianProcessRegressor` object. This method
        uses `hyperparameters` from previous run as the starting point for MLE problem unless user provides a new
        starting point.

        :param samples: `ndarray` containing the training points.
        :param values: `ndarray` containing the model evaluations at the training points.
        :param optimizations_number: number of optimization iterations
        :param hyperparameters: List or array of initial values for the kernel hyperparameters/scale parameters.

        The :meth:`fit` method has no returns, although it creates the `beta`, `cc` and `alpha_` attributes of the
        :class:`.GaussianProcessRegression` class.
        """
        self.logger.info("UQpy: Running gpr.fit")

        if optimizations_number is not None:
            self.optimizations_number = optimizations_number
        if hyperparameters is not None:
            self.hyperparameters = np.array(hyperparameters)
        self.samples = np.array(samples)

        # Number of samples and dimensions of samples and values
        nsamples, input_dim = self.samples.shape
        output_dim = int(np.size(values) / nsamples)

        # Verify the length of hyperparameters: kernel hyperparameters, sigma, and the noise
        # standard deviation if noise is True.
        kernel = self._torch_kernel
        expected = kernel.hyperparameter_count(input_dim) + 1 + int(self.noise)
        if self.hyperparameters.shape[0] != expected:
            raise RuntimeError(
                "UQpy: The length/shape of attribute 'hyperparameter' and input dimension are not "
                "consistent."
            )

        self.values = np.array(values).reshape(nsamples, output_dim)

        # Normalizing the data
        if self.normalize:
            self.sample_mean, self.sample_std = (
                np.mean(self.samples, 0),
                np.std(self.samples, 0),
            )
            self.value_mean, self.value_std = (
                np.mean(self.values, 0),
                np.std(self.values, 0),
            )
        s_, y_ = self._training_data()
        self._F = (
            None
            if self.regression_model is None
            else _tensor(self.regression_model.r(s_.numpy()))
        )
        if self._F is not None:
            self._check_regression_basis(self._F)

        # Maximum Likelihood Estimation : Solving optimization problem to calculate hyperparameters
        if self.optimizer is not None:
            lb = [np.log10(xy[0]) for xy in self.bounds]
            ub = [np.log10(xy[1]) for xy in self.bounds]

            starting_point = self.random_state.uniform(
                low=lb, high=ub, size=(self.optimizations_number, len(self.bounds))
            )
            starting_point[0, :] = np.log10(self.hyperparameters)

            method = str(getattr(self.optimizer, "method", "")).lower()
            if method in HESSIAN_METHODS:
                raise ValueError(
                    f"UQpy: The optimizer method '{method}' requires a Hessian, which "
                    "GaussianProcessRegression does not provide. Use L-BFGS-B, or "
                    "trust-constr for constraints."
                )
            # Exact gradients (autograd) for methods and kernels that support them.
            supports_jacobian = getattr(self.optimizer, "supports_jacobian", None)
            optimizer_wants_jac = (
                bool(supports_jacobian()) if supports_jacobian else False
            )
            kernel_supports_grad = kernel.differentiable_order is not None
            self.jac = optimizer_wants_jac and kernel_supports_grad
            if optimizer_wants_jac and not kernel_supports_grad:
                self.logger.warning(
                    "UQpy: Kernel %s does not support exact gradients; falling back to finite differences.",
                    type(self.kernel).__name__,
                )
            function = (
                GaussianProcessRegression.log_likelihood_and_gradient
                if self.jac
                else GaussianProcessRegression.log_likelihood
            )

            log_bounds = [[np.log10(xy[0]), np.log10(xy[1])] for xy in self.bounds]
            constraints, constraint_arguments = None, None
            if self.optimize_constraints is not None:
                constraints = self.optimize_constraints.define_arguments(
                    self.samples, self.values, self.predict
                )
                constraint_arguments = self.optimize_constraints.constraint_args

            if _accepts_call_options(self.optimizer):
                # Bounds and constraints for these calls only. The optimizer does not change.
                call_options = {
                    "bounds": log_bounds,
                    "constraints": () if constraints is None else constraints,
                    "constraint_arguments": constraint_arguments,
                }
            else:
                # Other optimizers: the earlier interface, which stores the settings.
                call_options = {}
                if constraints is not None:
                    self.optimizer.apply_constraints(constraints=constraints)
                    self.optimizer.apply_constraints_argument(constraint_arguments)
                else:
                    self.optimizer.update_bounds(bounds=log_bounds)

            minimizer = np.zeros([self.optimizations_number, len(self.bounds)])
            fun_value = np.zeros([self.optimizations_number, 1])

            for i__ in range(self.optimizations_number):
                p_ = self.optimizer.optimize(
                    function=function,
                    initial_guess=starting_point[i__, :],
                    args=(kernel, s_, y_, self.noise, self._F),
                    jac=self.jac,
                    **call_options,
                )

                if isinstance(p_, np.ndarray):
                    minimizer[i__, :] = p_
                    fun_value[i__, 0] = GaussianProcessRegression.log_likelihood(
                        p_, kernel, s_, y_, self.noise, self._F
                    )
                else:
                    minimizer[i__, :] = p_.x
                    fun_value[i__, 0] = p_.fun

            finite = np.isfinite(fun_value[:, 0])
            if not finite.any():
                raise NotImplementedError(
                    "Maximum likelihood estimator failed: Choose different starting point or "
                    "increase nopt"
                )
            t = int(np.argmin(np.where(finite, fun_value[:, 0], np.inf)))
            self.hyperparameters = 10 ** minimizer[t, :]

        # Keep the factorization for the MLE hyperparameters. predict uses it.
        with torch.no_grad():
            k, self._L, self._beta, mu, self._alpha = self._solve(
                kernel, _tensor(self.hyperparameters), self.noise, s_, y_, self._F
            )
        self.K = k.numpy()
        self.mu = mu if isinstance(mu, int) else mu.numpy()
        # The only write to the kernel: the fitted kernel hyperparameters.
        kernel_parameters, _, _ = self._split(self.hyperparameters, self.noise)
        self.kernel.kernel_parameter = kernel_parameters

        self.logger.info("UQpy: gpr fit complete.")

    def predict(self, points, return_std: bool = False, hyperparameters: list = None):
        """
        Predict the model response at new points.

        This method evaluates the regression and correlation model at new sample points. Then, it predicts the function
        value and standard deviation.

        The prediction and the standard deviation have the shape :code:`(m, p)`, with :math:`m` the number of points and
        :math:`p` the output dimension, that is the number of columns in the training values. The input dimension has
        no effect on the shape.

        :param points: Points at which to predict the model response.
        :param return_std: Indicator to estimate standard deviation.
        :param hyperparameters: Hyperparameters for correlation model. If :any:`None`, the method uses the
         hyperparameters from :meth:`fit` and the stored factorization. The constraints of the MLE problem use other
         hyperparameters.
        :return: Predicted values at the new points, Standard deviation of predicted values at the new points
        """
        with torch.no_grad():
            x_ = np.atleast_2d(points)
            if self.normalize:
                x_ = (x_ - self.sample_mean) / self.sample_std
            x_t = _tensor(x_)

            s, values = self._training_data()
            kernel = self._torch_kernel
            if hyperparameters is None:
                theta = _tensor(self.hyperparameters)
                L, beta, alpha = self._L, self._beta, self._alpha
            else:
                # Other hyperparameters, for example from the MLE constraints: new factorization.
                theta = _tensor(hyperparameters)
                _, L, beta, _, alpha = self._solve(
                    kernel, theta, self.noise, s, values, self._F
                )

            kernel_parameters, sigma, _ = self._split(theta, self.noise)
            k = sigma**2 * kernel.matrix(x_t, s, kernel_parameters)
            y = k @ alpha
            if self.regression_model is not None:
                y = y + _tensor(self.regression_model.r(x_)) @ beta
            y = y.numpy()
            if self.normalize:
                y = self.value_mean + y * self.value_std
            output_dim = y.shape[1]

            if return_std:
                # var = sigma^2 k(x*, x*) - |L^-1 k(X, x*)|^2. The pointwise kernel call gives
                # only the diagonal k(x*, x*), shape (m,), without the m x m matrix.
                v = torch.linalg.solve_triangular(L, k.T, upper=False)
                prior = sigma**2 * kernel(x_t, x_t, kernel_parameters)
                # Rounding can make the variance slightly negative near the training points.
                var = (prior - (v * v).sum(0)).clamp_min(0.0)
                # All outputs have the same variance before normalization.
                mse = np.repeat(torch.sqrt(var).numpy()[:, None], output_dim, axis=1)
                if self.normalize:
                    mse = self.value_std * mse
                return y, mse
            return y

    @staticmethod
    def log_likelihood(p0, k_, s, y, ind_noise, fx_):
        """
        Compute the negative log-likelihood. Each column of :code:`y` is an independent output. All outputs use the
        same hyperparameters, thus the result is the sum over the outputs.

        This is a NumPy wrapper of :meth:`_nll`, which computes the value as a differentiable tensor: the arguments are
        converted to tensors and the result to a float, as SciPy optimizers need.

        :param p0: An 1-D numpy array of hyperparameters, that are identified through MLE. The last two elements are
                   process variance and data noise, rest of the elements are length scale along each input dimension.
        :param k_: Kernel
        :param s: Input training data
        :param y: Output training data
        :param ind_noise: Boolean flag to indicate the noisy output
        :param fx_: Basis function evaluated at training points
        :return: Negative log-likelihood. The value is :code:`numpy.inf` if the covariance matrix is not positive
         definite.
        """
        with torch.no_grad():
            f = None if fx_ is None else _tensor(fx_)
            value = GaussianProcessRegression._nll(
                _tensor(p0), k_, _tensor(s), _tensor(y), ind_noise, f
            )
            return float(value)

    @staticmethod
    def log_likelihood_and_gradient(p0, k_, s, y, ind_noise, fx_):
        """
        Compute the negative log-likelihood and its gradient with respect to :code:`p0` (autograd).

        The arguments are the same as for :meth:`log_likelihood`.

        :return: The negative log-likelihood (float) and its gradient (NumPy array). If the value is
         :code:`numpy.inf`, the gradient is zero.
        """
        f = None if fx_ is None else _tensor(fx_)
        log_theta = (
            torch.as_tensor(np.asarray(p0, dtype=float), dtype=torch.float64)
            .clone()
            .requires_grad_(True)
        )
        value = GaussianProcessRegression._nll(
            log_theta, k_, _tensor(s), _tensor(y), ind_noise, f
        )
        if not bool(torch.isfinite(value)):
            return math.inf, np.zeros(log_theta.shape[0])
        (gradient,) = torch.autograd.grad(value, log_theta)
        if not bool(torch.isfinite(gradient).all()):
            return math.inf, np.zeros(log_theta.shape[0])
        return float(value.detach()), gradient.numpy()

    @staticmethod
    def _nll(log_theta, kernel, s, y, noise, f):
        """
        Negative log-likelihood as a tensor. It is differentiable with respect to :code:`log_theta`.

        :param log_theta: log10 of the hyperparameters.
        :return: 0-d tensor. The value is inf if the hyperparameters are not finite or K is not positive definite.
        """
        m = s.shape[0]
        y = y.reshape(m, -1)
        output_dim = y.shape[1]
        # The optimizer must go away from hyperparameters that give inf.
        # A finite difference gradient near an inf value can give NaN hyperparameters.
        if not bool(torch.isfinite(log_theta).all()):
            return torch.tensor(math.inf, dtype=torch.float64)
        try:
            _, L = GaussianProcessRegression._cholesky(
                kernel, 10**log_theta, noise, s
            )
        except np.linalg.LinAlgError:
            return torch.tensor(math.inf, dtype=torch.float64)

        # (y - mu)^T K^-1 (y - mu) = ||L^-1 (y - mu)||^2. With a regression basis,
        # L^-1 (y - F beta) = (I - Q Q^T) L^-1 y, avoiding beta, mu and a second triangular solve.
        z = torch.linalg.solve_triangular(L, y, upper=False)
        if f is not None:
            if f.shape[0] < f.shape[1]:
                raise NotImplementedError(
                    "Chosen regression functions are not sufficiently linearly independent"
                )
            f_dash = torch.linalg.solve_triangular(L, f, upper=False)
            q_, _ = torch.linalg.qr(f_dash)
            z = z - q_ @ (q_.T @ z)
        term1 = (z * z).sum()
        term2 = 2 * output_dim * torch.log(torch.diagonal(L)).sum()
        return 0.5 * (term1 + term2 + output_dim * m * math.log(2 * math.pi))

    @staticmethod
    def _split(hyperparameters, noise):
        """Return the kernel hyperparameters, the process standard deviation and the noise standard deviation."""
        if noise:
            return hyperparameters[:-2], hyperparameters[-2], hyperparameters[-1]
        return hyperparameters[:-1], hyperparameters[-1], 0.0

    @staticmethod
    def _check_regression_basis(f):
        """Raise if the regression basis matrix does not have full column rank."""
        if f.shape[0] < f.shape[1] or int(torch.linalg.matrix_rank(f)) != f.shape[1]:
            raise NotImplementedError(
                "Chosen regression functions are not sufficiently linearly independent"
            )

    @staticmethod
    def _cholesky(kernel, hyperparameters, noise, s):
        """
        Assemble the covariance matrix K and its lower Cholesky factor L.

        :raises numpy.linalg.LinAlgError: If K is not positive definite or not finite.
        """
        kernel = _differentiable(kernel)
        kernel_parameters, sigma, noise_std = GaussianProcessRegression._split(
            hyperparameters, noise
        )
        n = s.shape[0]
        eye = torch.eye(n, dtype=torch.float64)
        base = sigma**2 * kernel.matrix(s, s, kernel_parameters)
        k = base + eye * noise_std**2
        if not bool(torch.isfinite(k).all()):
            raise np.linalg.LinAlgError("UQpy: The covariance matrix is not finite.")
        L, info = torch.linalg.cholesky_ex(base + eye * (noise_std**2 + _JITTER))
        if int(info) != 0:
            raise np.linalg.LinAlgError(
                "UQpy: The covariance matrix is not positive definite."
            )
        return k, L

    @staticmethod
    def _regression_coefficients(L, f, y):
        """
        Return the regression coefficients beta (Eq. 3.8 and 3.11, DACE).

        The coefficients are the generalized least squares fit of Lophaven, Nielsen and Søndergaard, *DACE: A Matlab
        Kriging Toolbox* (2002), computed from a QR factorization of the whitened regression matrix.
        """
        if f.shape[0] < f.shape[1]:
            raise NotImplementedError(
                "Chosen regression functions are not sufficiently linearly independent"
            )
        f_dash = torch.linalg.solve_triangular(L, f, upper=False)
        y_dash = torch.linalg.solve_triangular(L, y, upper=False)
        q_, g_ = torch.linalg.qr(f_dash)
        # Check if F is a full rank matrix
        if int(torch.linalg.matrix_rank(g_)) != f.shape[1]:
            raise NotImplementedError(
                "Chosen regression functions are not sufficiently linearly independent"
            )
        return torch.linalg.solve_triangular(g_, q_.T @ y_dash, upper=True)

    @staticmethod
    def _solve(kernel, hyperparameters, noise, s, y, f):
        """
        Factorize the covariance matrix of the training points for one set of hyperparameters.

        All arguments except kernel and noise are float64 tensors. The kernel hyperparameters are passed to the kernel
        explicitly. The kernel does not change.

        :return: Covariance matrix K, its lower Cholesky factor, regression coefficients beta (or :any:`None`),
         regression mean, and :code:`alpha = K^-1 (y - mean)`.
        :raises numpy.linalg.LinAlgError: If K is not positive definite or not finite.
        """
        k, L = GaussianProcessRegression._cholesky(kernel, hyperparameters, noise, s)
        beta, mu = None, 0
        if f is not None:
            beta = GaussianProcessRegression._regression_coefficients(L, f, y)
            mu = f @ beta
        alpha = torch.cholesky_solve(y - mu, L, upper=False)
        return k, L, beta, mu, alpha
