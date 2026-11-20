import numpy as np
from sklearn.gaussian_process.kernels import Kernel


class FractionalGNKernel(Kernel):
    """
    Stationary kernel based on the autocovariance of fractional Gaussian noise.
    Parameter H (Hurst) controls memory: H > 0.5 implies long-range dependence.
    """

    def __init__(self, H=0.7, variance=1.0, H_bounds=(0.01, 0.99)):
        self.H = H
        self.variance = variance
        self.H_bounds = H_bounds

    def __call__(self, X, Y=None, eval_gradient=False):
        if Y is None:
            Y = X
        X = np.asarray(X).ravel()
        Y = np.asarray(Y).ravel()

        lag = np.abs(X[:, None] - Y[None, :])
        lag_safe = np.where(lag == 0, 1e-12, lag)

        def rho_at(h):
            return 0.5 * (
                np.abs(lag_safe + 1) ** (2 * h)
                - 2 * np.abs(lag_safe) ** (2 * h)
                + np.abs(lag_safe - 1) ** (2 * h)
            )

        rho = rho_at(self.H)
        rho = np.where(lag == 0, 1.0, rho)
        K = self.variance * rho

        if eval_gradient:
            eps = 1e-5
            H1 = min(self.H + eps, 0.99)
            H0 = max(self.H - eps, 0.01)
            dK_dH = self.variance * (rho_at(H1) - rho_at(H0)) / (2 * eps)
            dK_dH = np.where(lag == 0, 0.0, dK_dH)
            return K, dK_dH[:, :, None]

        return K

    def diag(self, X):
        return np.full(X.shape[0], self.variance)

    def is_stationary(self):
        return True

    @property
    def theta(self):
        return np.log([self.H, self.variance])

    @theta.setter
    def theta(self, theta):
        self.H = np.clip(np.exp(theta[0]), 0.01, 0.99)
        self.variance = np.exp(theta[1])

    @property
    def bounds(self):
        return np.log([self.H_bounds, (1e-3, 1e3)])