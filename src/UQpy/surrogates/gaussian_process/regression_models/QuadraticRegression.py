import numpy as np
from UQpy.surrogates.gaussian_process.regression_models.baseclass.Regression import (
    Regression,
)


class QuadraticRegression(Regression):
    def r(self, s):
        s = np.atleast_2d(s)
        # Columns: 1, s_i, then s_i * s_j for i <= j in row order.
        rows, cols = np.triu_indices(np.size(s, 1))
        return np.hstack([np.ones((np.size(s, 0), 1)), s, s[:, rows] * s[:, cols]])
