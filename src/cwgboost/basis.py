from scipy.interpolate import BSpline
import numpy as np


def create_b_spline_basis(x, knots, degree):
    """Creates a B-spline basis array of shape (n_obs, n_bases, n_features).

    ``knots`` has shape (n_knots_total, n_features), one knot vector per feature. Values of
    ``x`` must lie within the boundary knots of their feature.
    """
    n_obs, n_features = x.shape
    n_bases = len(knots) - (degree + 1)
    basis = np.empty((n_obs, n_bases, n_features))
    for feature in range(n_features):
        basis[:, :, feature] = BSpline.design_matrix(x[:, feature], knots[:, feature], degree).toarray()
    return basis
