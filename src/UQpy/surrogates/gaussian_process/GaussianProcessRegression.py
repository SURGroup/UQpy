import logging
import numpy as np
from scipy.linalg import cholesky, cho_solve

from beartype import beartype

from UQpy.utilities.Utilities import process_random_state
from UQpy.surrogates.baseclass.Surrogate import Surrogate
from UQpy.utilities.ValidationTypes import RandomStateType
from UQpy.utilities.kernels.baseclass.Kernel import Kernel
from UQpy.surrogates.gaussian_process.constraints.baseclass.Constraints import (
    ConstraintsGPR,
)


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

        :param kernel: `kernel` specifies and evaluates the kernel.
         Built-in options: RBF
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
        self.kernel = kernel
        self.hyperparameters = np.array(hyperparameters)
        self.bounds = bounds
        self.optimizer = optimizer
        self.optimizations_number = optimizations_number
        self.optimize_constraints = optimize_constraints
        self.normalize = normalize
        self.noise = noise
        self.logger = logging.getLogger(__name__)
        self.random_state = random_state

        # Variables are used outside the __init__
        self.samples = None
        self.values = None
        self.sample_mean, self.sample_std = None, None
        self.value_mean, self.value_std = None, None
        self.rmodel, self.cmodel = None, None
        self.beta = None
        """Regression coefficients."""
        self.gamma = None
        self.err_var = None
        """Variance of the Gaussian random process."""
        self.F_dash = None
        self.C_inv = None
        """Inverse Cholesky decomposition of the correlation matrix."""
        self.G = None
        self.F, self.K = None, None
        self.cc, self.alpha_ = None, None
        self.mu = 0
        self.random_state = process_random_state(random_state)

        if bounds is None:
            # FminCobyla has no bounds attribute.
            optimizer_bounds = getattr(self.optimizer, "_bounds", None)
            if optimizer_bounds is None:
                self._define_bounds()
            else:
                self.bounds = optimizer_bounds

        self.jac = False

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

        The :meth:`fit` method has no returns, although it creates the `beta`, `err_var` and `C_inv` attributes of the
        :class:`.GaussianProcessRegressor` class.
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

        # Verify the length of hyperparameters and input dimension
        if self.noise:
            if self.hyperparameters.shape[0] != input_dim + 2:
                raise RuntimeError(
                    "UQpy: The length/shape of attribute 'hyperparameter' and input dimension are not "
                    "consistent."
                )
        elif self.hyperparameters.shape[0] != input_dim + 1:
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
            s_ = (self.samples - self.sample_mean) / self.sample_std
            y_ = (self.values - self.value_mean) / self.value_std
        else:
            s_ = self.samples
            y_ = self.values

        if self.regression_model is not None:
            self.F = self.regression_model.r(s_)

        # Maximum Likelihood Estimation : Solving optimization problem to calculate hyperparameters
        if self.optimizer is not None:
            lb = [np.log10(xy[0]) for xy in self.bounds]
            ub = [np.log10(xy[1]) for xy in self.bounds]

            starting_point = self.random_state.uniform(
                low=lb, high=ub, size=(self.optimizations_number, len(self.bounds))
            )
            starting_point[0, :] = np.log10(self.hyperparameters)

            if self.optimize_constraints is not None:
                cons = self.optimize_constraints.define_arguments(
                    self.samples, self.values, self.predict
                )
                self.optimizer.apply_constraints(constraints=cons)
                self.optimizer.apply_constraints_argument(
                    self.optimize_constraints.constraint_args
                )
            else:
                log_bounds = [[np.log10(xy[0]), np.log10(xy[1])] for xy in self.bounds]
                self.optimizer.update_bounds(bounds=log_bounds)

            minimizer = np.zeros([self.optimizations_number, len(self.bounds)])
            fun_value = np.zeros([self.optimizations_number, 1])

            for i__ in range(self.optimizations_number):
                p_ = self.optimizer.optimize(
                    function=GaussianProcessRegression.log_likelihood,
                    initial_guess=starting_point[i__, :],
                    args=(self.kernel, s_, y_, self.noise, self.F),
                    jac=self.jac,
                )

                if isinstance(p_, np.ndarray):
                    minimizer[i__, :] = p_
                    fun_value[i__, 0] = GaussianProcessRegression.log_likelihood(
                        p_, self.kernel, s_, y_, self.noise, self.F
                    )
                else:
                    minimizer[i__, :] = p_.x
                    fun_value[i__, 0] = p_.fun

            if min(fun_value) == np.inf:
                raise NotImplementedError(
                    "Maximum likelihood estimator failed: Choose different starting point or "
                    "increase nopt"
                )
            t = np.argmin(fun_value)
            self.hyperparameters = 10 ** minimizer[t, :]

        # Keep the factorization for the MLE hyperparameters. predict uses it.
        self.K, self.cc, self.beta, self.mu, self.alpha_ = self._solve(
            self.kernel, self.hyperparameters, self.noise, s_, y_, self.F
        )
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
        x_ = np.atleast_2d(points)
        if self.normalize:
            x_ = (x_ - self.sample_mean) / self.sample_std
            s_ = (self.samples - self.sample_mean) / self.sample_std
            y_ = (self.values - self.value_mean) / self.value_std
        else:
            s_ = self.samples
            y_ = self.values

        if hyperparameters is None:
            hyperparameters = self.hyperparameters
            cc, beta, alpha_ = self.cc, self.beta, self.alpha_
        else:
            hyperparameters = np.asarray(hyperparameters, dtype=float)
            _, cc, beta, _, alpha_ = self._solve(
                self.kernel, hyperparameters, self.noise, s_, y_, self.F
            )

        kernel_parameters, sigma, _ = self._split(hyperparameters, self.noise)
        k = self._scaled_kernel_matrix(self.kernel, kernel_parameters, sigma, x_, s_)
        y = k @ alpha_
        if self.regression_model is not None:
            y = y + np.einsum("ij,jk->ik", self.regression_model.r(x_), beta)
        if self.normalize:
            y = self.value_mean + y * self.value_std
        output_dim = y.shape[1]

        if return_std:
            k1 = self._scaled_kernel_matrix(
                self.kernel, kernel_parameters, sigma, x_, x_
            )
            var = (k1 - k @ cho_solve((cc, True), k.T)).diagonal()
            # All outputs have the same variance before normalization.
            mse = np.repeat(np.sqrt(var)[:, None], output_dim, axis=1)
            if self.normalize:
                mse = self.value_std * mse
            return y, mse
        return y

    @staticmethod
    def log_likelihood(p0, k_, s, y, ind_noise, fx_):
        """
        Compute the negative log-likelihood. Each column of :code:`y` is an independent output. All outputs use the
        same hyperparameters, thus the result is the sum over the outputs.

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
        m = s.shape[0]
        y = np.reshape(y, (m, -1))
        output_dim = y.shape[1]
        # The optimizer must go away from hyperparameters that give inf.
        # A finite difference gradient near an inf value can give NaN hyperparameters.
        p0 = np.asarray(p0, dtype=float)
        if not np.all(np.isfinite(p0)):
            return np.inf
        try:
            _, cc, _, mu, alpha_ = GaussianProcessRegression._solve(
                k_, 10**p0, ind_noise, s, y, fx_
            )
        except np.linalg.LinAlgError:
            return np.inf

        term1 = np.sum((y - mu) * alpha_)
        term2 = 2 * output_dim * np.sum(np.log(np.abs(np.diag(cc))))

        return 0.5 * (term1 + term2 + output_dim * m * np.log(2 * np.pi))

    @staticmethod
    def _split(hyperparameters, noise):
        """Return the kernel parameters, the process standard deviation and the noise standard deviation."""
        if noise:
            return hyperparameters[:-2], hyperparameters[-2], hyperparameters[-1]
        return hyperparameters[:-1], hyperparameters[-1], 0.0

    @staticmethod
    def _scaled_kernel_matrix(kernel, kernel_parameters, sigma, x, s):
        """Return :code:`sigma**2 * k(x, s)`. The kernel parameter of the kernel does not change."""
        previous = kernel.kernel_parameter
        kernel.kernel_parameter = kernel_parameters
        try:
            return sigma**2 * kernel.calculate_kernel_matrix(x=x, s=s)
        finally:
            kernel.kernel_parameter = previous

    @staticmethod
    def _regression_coefficients(cc, f, y):
        """
        Return the regression coefficients beta (Eq. 3.8 and 3.11, DACE).

        The coefficients are the generalized least squares fit of Lophaven, Nielsen and Søndergaard, *DACE: A Matlab
        Kriging Toolbox* (2002), computed from a QR factorization of the whitened regression matrix.
        """
        f_dash = np.linalg.solve(cc, f)
        y_dash = np.linalg.solve(cc, y)
        q_, g_ = np.linalg.qr(f_dash)
        # Check if F is a full rank matrix
        if np.linalg.matrix_rank(g_) != min(np.size(f, 0), np.size(f, 1)):
            raise NotImplementedError(
                "Chosen regression functions are not sufficiently linearly independent"
            )
        return np.linalg.solve(g_, np.matmul(np.transpose(q_), y_dash))

    @staticmethod
    def _solve(kernel, hyperparameters, noise, s, y, f):
        """
        Factorize the covariance matrix of the training points for one set of hyperparameters.

        :return: Covariance matrix K, its lower Cholesky factor, regression coefficients beta (or :any:`None`),
         regression mean, and :code:`alpha = K^-1 (y - mean)`.
        :raises numpy.linalg.LinAlgError: If K is not positive definite.
        """
        kernel_parameters, sigma, noise_std = GaussianProcessRegression._split(
            hyperparameters, noise
        )
        n = s.shape[0]
        k = GaussianProcessRegression._scaled_kernel_matrix(
            kernel, kernel_parameters, sigma, s, s
        ) + np.eye(n) * (noise_std**2)
        cc = cholesky(k + 1e-10 * np.eye(n), lower=True)

        beta, mu = None, 0
        if f is not None:
            beta = GaussianProcessRegression._regression_coefficients(cc, f, y)
            mu = np.einsum("ij,jk->ik", f, beta)
        alpha_ = cho_solve((cc, True), y - mu)
        return k, cc, beta, mu, alpha_
