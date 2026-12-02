import warnings

from UQpy.utilities.MinimizeOptimizer import MinimizeOptimizer


class FminCobyla(MinimizeOptimizer):
    def __init__(self):
        """
        COBYLA optimizer. Deprecated: use :code:`MinimizeOptimizer(method="COBYLA")`.

        This class is :class:`.MinimizeOptimizer` with method COBYLA and the settings of the earlier
        :func:`scipy.optimize.fmin_cobyla` version: :code:`rhobeg=1.0`, :code:`tol=1e-4`, :code:`maxiter=1000`,
        :code:`catol=2e-4`. The bounds now apply; the earlier version ignored them.
        """
        warnings.warn(
            "UQpy: FminCobyla is deprecated. Use MinimizeOptimizer(method='COBYLA') instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            method="COBYLA",
            options={"rhobeg": 1.0, "tol": 1e-4, "maxiter": 1000, "catol": 2e-4},
        )
