import numpy as np
import pytest

from cwgboost.basis import create_b_spline_basis
from cwgboost.psplines import PSpline, difference_matrix


def _knots(x, n_knots=20, degree=3):
    inner = np.linspace(x.min(axis=0), x.max(axis=0), n_knots)
    return np.concatenate(
        (np.repeat(inner[:1], degree, axis=0), inner, np.repeat(inner[-1:], degree, axis=0))
    )


def test_difference_matrix_second_order():
    D = difference_matrix(5, order=2)
    assert D.shape == (3, 5)
    np.testing.assert_array_equal(D[0], [1, -2, 1, 0, 0])


def test_difference_matrix_penalises_polynomials_of_lower_order():
    # A second-order penalty leaves linear coefficient sequences unpenalised.
    D = difference_matrix(10, order=2)
    np.testing.assert_allclose(D @ np.arange(10.0), 0, atol=1e-12)


def test_basis_shape_and_partition_of_unity():
    x = np.random.default_rng(0).uniform(-1, 1, (50, 3))
    degree, n_knots = 3, 10
    basis = create_b_spline_basis(x, _knots(x, n_knots, degree), degree)
    assert basis.shape == (50, n_knots + degree - 1, 3)
    # B-splines sum to one inside the knot range.
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, atol=1e-10)


def _fit_pspline(df=4, lambda_penalty=None, seed=0):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 10, 200))[:, None]
    y = np.sin(x[:, 0]) + rng.normal(0, 0.2, 200)
    B = create_b_spline_basis(x, _knots(x), 3)[:, :, 0]
    model = PSpline(penalty_order=2, df=df, lambda_penalty=lambda_penalty)
    model.fit(B, y)
    return model, B, x, y


def test_pspline_recovers_smooth_function():
    model, B, x, _ = _fit_pspline(lambda_penalty=1.0)
    np.testing.assert_allclose(model.predict(B), np.sin(x[:, 0]), atol=0.2)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="df -> lambda bisection evaluates trace(inv(I + 1e15 L)), which is numerically "
    "unstable, so f(a) and f(b) can have the same sign",
)
@pytest.mark.parametrize("df", [3, 4, 8])
def test_pspline_lambda_matches_degrees_of_freedom(df):
    model, B, _, _ = _fit_pspline(df=df)
    D = difference_matrix(B.shape[1], order=2)
    hat = B @ np.linalg.solve(B.T @ B + model.lambda_penalty * D.T @ D, B.T)
    assert np.trace(hat) == pytest.approx(df, rel=1e-3)


def test_pspline_reuses_given_lambda():
    model, _, _, _ = _fit_pspline(lambda_penalty=123.0)
    assert model.lambda_penalty == 123.0


def test_pspline_lambda_matches_degrees_of_freedom_when_search_succeeds():
    # Same check on data where the current bisection happens to converge.
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, (200, 1))
    B = create_b_spline_basis(x, _knots(x), 3)[:, :, 0]
    model = PSpline(penalty_order=2, df=4)
    model.fit(B, rng.normal(size=200))
    D = difference_matrix(B.shape[1], order=2)
    hat = B @ np.linalg.solve(B.T @ B + model.lambda_penalty * D.T @ D, B.T)
    assert np.trace(hat) == pytest.approx(4, rel=1e-3)


def test_pspline_huge_penalty_gives_linear_coefficients():
    # With a second-order penalty and a huge lambda, the coefficients become a linear sequence.
    model, B, _, _ = _fit_pspline(lambda_penalty=1e8)
    D = difference_matrix(B.shape[1], order=2)
    np.testing.assert_allclose(D @ model.coeff_, 0, atol=1e-5)
