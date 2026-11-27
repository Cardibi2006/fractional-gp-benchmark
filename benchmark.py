from residual_diagnostics
import (estimate_hurst_dfa)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from fractional_kernel import FractionalGNKernel

np.random.seed(42)
n = 200
t = np.linspace(0, 10, n)

H_true = 0.75
increments = np.random.randn(n)
weights = np.array([(k + 1) ** (H_true - 0.5) for k in range(50)])
weights /= weights.sum()
series = np.convolve(increments, weights, mode="same")
series = np.cumsum(series)
y = series + 0.1 * np.random.randn(n)

train_idx = np.arange(120)
test_idx = np.arange(120, n)
X_train, y_train = t[train_idx, None], y[train_idx]
X_test, y_test = t[test_idx, None], y[test_idx]

kernel_frac = FractionalGNKernel(H=0.7, variance=1.0)
gp_frac = GaussianProcessRegressor(
    kernel=kernel_frac + WhiteKernel(noise_level=0.1),
    n_restarts_optimizer=3,
    random_state=42,
    normalize_y=True,
)
gp_frac.fit(X_train, y_train)
y_pred_frac, y_std_frac = gp_frac.predict(X_test, return_std=True)
mse_frac = np.mean((y_test - y_pred_frac) ** 2)
lml_frac = gp_frac.log_marginal_likelihood_value_

kernel_matern = Matern(length_scale=1.0, nu=1.5)
gp_matern = GaussianProcessRegressor(
    kernel=kernel_matern + WhiteKernel(noise_level=0.1),
    n_restarts_optimizer=3,
    random_state=42,
    normalize_y=True,
)
gp_matern.fit(X_train, y_train)
y_pred_matern, y_std_matern = gp_matern.predict(X_test, return_std=True)
mse_matern = np.mean((y_test - y_pred_matern) ** 2)
lml_matern = gp_matern.log_marginal_likelihood_value_

print(f"Fractional GP: MSE={mse_frac:.4f}, LML={lml_frac:.2f}")
print(f"Matern GP:     MSE={mse_matern:.4f}, LML={lml_matern:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

ax = axes[0]
ax.plot(t[:120], y_train, "k.", label="Train", alpha=0.5)
ax.plot(t[120:], y_test, "k-", label="True (test)", alpha=0.7)
ax.plot(t[120:], y_pred_frac, "b-", label=f"Fractional (MSE={mse_frac:.3f})")
ax.fill_between(
    t[120:], y_pred_frac - 2 * y_std_frac, y_pred_frac + 2 * y_std_frac,
    alpha=0.2, color="b",
)
ax.legend()
ax.set_title("Fractional GP")

ax = axes[1]
ax.plot(t[:120], y_train, "k.", label="Train", alpha=0.5)
ax.plot(t[120:], y_test, "k-", label="True (test)", alpha=0.7)
ax.plot(t[120:], y_pred_matern, "r-", label=f"Matern (MSE={mse_matern:.3f})")
ax.fill_between(
    t[120:], y_pred_matern - 2 * y_std_matern, y_pred_matern + 2 * y_std_matern,
    alpha=0.2, color="r",
)
ax.legend()
ax.set_title("Matern GP")

plt.tight_layout()
plt.savefig("figures/comparison.png", dpi=150)
print("Figure saved to figures/comparison.png")
#  Residual diagnostics
residuals_frac = y_test - y_pred_frac
residuals_matern = y_test - y_pred_matern

H_frac = estimate_hurst_dfa(residuals_frac)
H_matern = estimate_hurst_dfa(residuals_matern)

print(f"Hurst of residuals (Fractional): {H_frac:.3f}")
print(f"Hurst of residuals (Matern):     {H_matern:.3f}")