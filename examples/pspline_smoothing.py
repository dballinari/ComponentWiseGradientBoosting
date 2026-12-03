"""Smooth a noisy curve with a single P-spline.

Run with: python examples/pspline_smoothing.py  (needs matplotlib)
"""
import matplotlib.pyplot as plt
import numpy as np

from cwgboost import PSpline
from cwgboost.basis import create_b_spline_basis

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    x = np.linspace(0, 10, 100)
    y = np.sin(x) + rng.normal(0, 0.2, len(x))

    # Cubic B-spline basis on 15 equally spaced knots (boundary knots repeated).
    degree, n_knots = 3, 15
    inner = np.linspace(x.min(), x.max(), n_knots)
    knots = np.concatenate((np.full(degree, x.min()), inner, np.full(degree, x.max())))
    B = create_b_spline_basis(x[:, None], knots[:, None], degree)[:, :, 0]

    for df in (4, 8):
        model = PSpline(penalty_order=2, df=df).fit(B, y)
        plt.plot(x, model.predict(B), label=f"P-spline, df={df}")
    plt.scatter(x, y, color="gray", alpha=0.6, label="data")
    plt.legend()
    plt.show()
