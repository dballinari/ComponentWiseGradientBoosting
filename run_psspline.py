import matplotlib.pyplot as plt
import numpy as np

from cwgboost.basis import create_b_spline_basis
from cwgboost.psplines import PSpline


if __name__ == "__main__":
    # Generate synthetic data
    np.random.seed(42)
    x = np.linspace(0, 10, 100)
    y = np.sin(x) + np.random.normal(0, 0.2, len(x))

    # Cubic B-spline basis with 15 equally spaced knots (boundary knots repeated)
    degree, n_knots = 3, 15
    inner = np.linspace(x.min(), x.max(), n_knots)
    knots = np.concatenate((np.full(degree, x.min()), inner, np.full(degree, x.max())))
    B = create_b_spline_basis(x[:, None], knots[:, None], degree)[:, :, 0]

    # Fit P-spline
    model = PSpline(penalty_order=2, lambda_penalty=10)
    model.fit(B, y)
    result = model.predict(B)

    plt.scatter(x, y, color="gray", label="Data", alpha=0.6)
    plt.plot(x, result, color="red", label="P-spline fit")
    plt.legend()
    plt.show()
