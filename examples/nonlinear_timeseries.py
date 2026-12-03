"""Forecast a regime-switching AR(1) process from its own lags.

Compares component-wise boosting with P-splines and with stumps against a linear AR(1)
benchmark. Run with: python examples/nonlinear_timeseries.py  (needs scikit-learn)
"""
import numpy as np
from sklearn.linear_model import LinearRegression

from cwgboost import CWGBoost

N_LAGS = 10


def regime_switching_ar1(n, burn_in=1000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.5, n + burn_in)
    u = rng.normal(0, 1, n + burn_in)
    y = np.zeros(n + burn_in)
    for i in range(1, n + burn_in):
        phi = -0.5 if x[i] + y[i - 1] > 0 else 0.9
        y[i] = phi * y[i - 1] + u[i]
    return y[-n:]


def lagged_design(y, n_lags=N_LAGS):
    """Regress y_t on its first n_lags lags; column i holds lag i + 1."""
    X = np.column_stack([y[n_lags - i - 1 : -(i + 1)] for i in range(n_lags)])
    return X, y[n_lags:]


def relative_mse(pred, y):
    return np.mean((pred - y) ** 2) / np.var(y)


if __name__ == "__main__":
    y = regime_switching_ar1(6000)
    x_train, y_train = lagged_design(y[:4000])
    x_valid, y_valid = lagged_design(y[4000:5000])
    x_test, y_test = lagged_design(y[5000:])

    for base_learner, kwargs in [("pspline", {"degree": 1}), ("stump", {})]:
        model = CWGBoost(n_estimators=1000, base_learner=base_learner, early_stopping_rounds=20, **kwargs)
        model.fit(x_train, y_train, eval_set=(x_valid, y_valid))
        print(f"{base_learner:8s} relative test MSE {relative_mse(model.predict(x_test), y_test):.4f}")
        print("         importance by lag:", np.round(model.feature_importance(x_test, y_test), 3))

    ar1 = LinearRegression().fit(x_train[:, [0]], y_train)
    print(f"AR(1)    relative test MSE {relative_mse(ar1.predict(x_test[:, [0]]), y_test):.4f}")
