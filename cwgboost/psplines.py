import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import brentq


def difference_matrix(n_bases, order=2):
    """Creates a difference penalty matrix of a given order."""
    D = np.eye(n_bases)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D


def lambda_for_df(BtB, DtD, df, penalty_order):
    """Finds the penalty lambda such that the P-spline smoother has `df` degrees of freedom.

    The degrees of freedom are the trace of the hat matrix,
    ``trace((BtB + lambda * DtD)^-1 BtB) = sum_i 1 / (1 + lambda * e_i)``, where ``e_i`` are
    the generalised eigenvalues of ``(DtD, BtB)``. The trace decreases monotonically from the
    number of basis functions (lambda = 0) to ``penalty_order`` (lambda -> inf), so ``df`` must
    lie strictly between the two.
    """
    n_bases = BtB.shape[0]
    if not penalty_order < df <= n_bases:
        raise ValueError(
            f"df must satisfy penalty_order < df <= number of basis functions "
            f"({penalty_order} < df <= {n_bases}), got df={df}."
        )
    # Small ridge keeps BtB positive definite when some basis functions have no data.
    ridge = 1e-10 * np.trace(BtB) / n_bases
    eigvals = eigh(DtD, BtB + ridge * np.eye(n_bases), eigvals_only=True)
    eigvals = np.clip(eigvals, 0, None)

    def df_gap(log_lambda):
        return np.sum(1.0 / (1.0 + np.exp(log_lambda) * eigvals)) - df

    if df_gap(-30.0) <= 0:
        return 0.0
    # Search over log(lambda): df(lambda) is smooth and well behaved on this scale.
    return float(np.exp(brentq(df_gap, -30.0, 60.0, xtol=1e-10)))


def penalised_inverse(BtB, penalty_order=2, df=4, lambda_penalty=None):
    """Returns ``(A_inv, lambda)`` where ``A_inv = (BtB + lambda DtD)^-1``.

    The P-spline coefficients for a response ``y`` are ``A_inv @ (B.T @ y)``. ``A_inv``
    depends only on the basis, so it can be computed once and reused for every boosting
    iteration.
    """
    n_bases = BtB.shape[0]
    D = difference_matrix(n_bases, order=penalty_order)
    DtD = D.T @ D
    if lambda_penalty is None:
        lambda_penalty = lambda_for_df(BtB, DtD, df, penalty_order)
    A_inv = solve(BtB + lambda_penalty * DtD, np.eye(n_bases), assume_a="sym")
    return A_inv, lambda_penalty


class PSpline:
    def __init__(self, penalty_order=2, df=4, lambda_penalty=None):
        self.df = df
        self.penalty_order = penalty_order
        self.lambda_penalty = lambda_penalty

    def fit(self, B, y):
        A_inv, self.lambda_penalty = penalised_inverse(B.T @ B, self.penalty_order, self.df, self.lambda_penalty)
        self.coeff_ = A_inv @ (B.T @ y)
        return self

    @classmethod
    def from_coefficients(cls, coeff, penalty_order, df, lambda_penalty):
        model = cls(penalty_order=penalty_order, df=df, lambda_penalty=lambda_penalty)
        model.coeff_ = coeff
        return model

    def predict(self, B):
        return B @ self.coeff_
