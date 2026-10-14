from scipy.optimize import minimize
import logging

# Methods of scipy.optimize.minimize, grouped by what they accept.
BOUNDS_METHODS = [
    "nelder-mead",
    "l-bfgs-b",
    "tnc",
    "slsqp",
    "powell",
    "trust-constr",
    "cobyla",
    "cobyqa",
]
CONSTRAINT_METHODS = ["cobyla", "cobyqa", "slsqp", "trust-constr"]
GRADIENT_METHODS = [
    "cg",
    "bfgs",
    "newton-cg",
    "l-bfgs-b",
    "tnc",
    "slsqp",
    "trust-constr",
]
# These methods also need a Hessian. The Gaussian process does not provide one.
HESSIAN_METHODS = ["dogleg", "trust-ncg", "trust-krylov", "trust-exact"]


class MinimizeOptimizer:
    def __init__(self, method: str = "l-bfgs-b", bounds=None, options=None):
        """
        Optimizer based on :func:`scipy.optimize.minimize`.

        :param method: Name of the :func:`scipy.optimize.minimize` method.
        :param bounds: Bounds of the variables. Only for the methods that accept bounds.
        :param options: Options for :func:`scipy.optimize.minimize`. Default: :code:`{"maxiter": 10000}`.
        """
        # super().__init__(bounds)
        self._bounds = None
        self.logger = logging.getLogger(__name__)
        self.optimization = minimize
        self.method = method
        self.options = {"maxiter": 10000} if options is None else dict(options)
        self.save_bounds(bounds)
        self.constraints = {}
        self.constraint_arguments = None

    def save_bounds(self, bounds):
        if self.method.lower() in BOUNDS_METHODS:
            self._bounds = bounds
        elif bounds is not None:
            self.logger.warning(
                "The selected optimizer method does not support bounds and thus will be ignored."
            )

    def optimize(
        self,
        function,
        initial_guess,
        args=(),
        jac=False,
        bounds=None,
        constraints=None,
        constraint_arguments=None,
    ):
        """
        Minimize the function.

        The arguments :code:`bounds`, :code:`constraints` and :code:`constraint_arguments` apply to this call only.
        If they are :any:`None`, the stored values are used. The method does not change the optimizer.

        :param function: Function to minimize. If :code:`jac` is :any:`True`, it returns the value and the gradient.
        :param initial_guess: Start point.
        :param args: Additional arguments of the function.
        :param jac: :any:`True` if the function also returns the gradient.
        :param bounds: Bounds of the variables for this call.
        :param constraints: Constraints for this call: a function :code:`c(x, *constraint_arguments) >= 0`, or
         constraints in the format of :func:`scipy.optimize.minimize`.
        :param constraint_arguments: Additional arguments of a constraint function.
        """
        method = self.method.lower()
        if bounds is None:
            bounds = self._bounds
        elif method not in BOUNDS_METHODS:
            bounds = None
        if constraints is None:
            constraints = self.constraints
            if constraint_arguments is None:
                constraint_arguments = self.constraint_arguments
        if constraints and method not in CONSTRAINT_METHODS:
            self.logger.warning(
                "The selected optimizer method does not support constraints and thus will be ignored."
            )
            constraints = ()
        else:
            constraints = self._to_minimize_format(constraints, constraint_arguments)

        options = dict(self.options)
        if constraints and method == "cobyla":
            options.setdefault("catol", 0.002)
        return minimize(
            function,
            initial_guess,
            args=args,
            method=self.method,
            bounds=bounds,
            constraints=constraints if constraints else (),
            jac=jac,
            options=options,
        )

    @staticmethod
    def _to_minimize_format(constraints, constraint_arguments):
        """Convert a constraint function to the dictionary format of scipy.optimize.minimize."""
        if callable(constraints):
            arguments = (
                () if constraint_arguments is None else tuple(constraint_arguments)
            )
            return {"type": "ineq", "fun": constraints, "args": arguments}
        return constraints

    def apply_constraints(self, constraints):
        if self.method.lower() in CONSTRAINT_METHODS:
            self.constraints = constraints
        else:
            self.logger.warning(
                "The selected optimizer method does not support constraints and thus will be ignored."
            )

    def apply_constraints_argument(self, arguments):
        self.constraint_arguments = arguments

    def update_bounds(self, bounds):
        self.save_bounds(bounds)

    def supports_jacobian(self):
        return self.method.lower() in GRADIENT_METHODS
