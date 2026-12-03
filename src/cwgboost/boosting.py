"""Component-wise gradient boosting with P-spline and tree-stump base learners."""

import numbers

import numpy as np

from .basis import create_b_spline_basis
from .psplines import PSpline, penalised_inverse
from .stumps import StumpFitter

PSPLINE = "pspline"
STUMP = "stump"
_BASE_LEARNERS = {PSPLINE: (PSPLINE,), STUMP: (STUMP,), "both": (PSPLINE, STUMP)}


class NotFittedError(ValueError, AttributeError):
    """Raised when a model is used before it has been fitted."""


class CWGBoost:
    """Component-wise gradient boosting for additive regression models.

    In every boosting step one base learner is fitted to the current residuals on each
    feature separately, and only the single best one is added to the ensemble. The result is
    an additive model ``f(x) = intercept + sum_j f_j(x_j)`` with built-in feature selection:
    features that never improve the fit are never used.

    Only the squared-error loss is implemented.

    Parameters
    ----------
    n_estimators : int, default=100
        Maximum number of boosting steps.
    learning_rate : float, default=0.1
        Shrinkage applied to each base learner.
    base_learner : {"pspline", "stump", "both"}, default="pspline"
        Base learners to choose from: penalised B-splines (smooth effects), regression
        stumps (step functions), or both competing in every step.
    df : float, default=4
        Degrees of freedom of each P-spline base learner. The smoothing penalty of each
        feature is chosen so that its smoother has exactly ``df`` degrees of freedom, which
        makes features comparable during selection. Must satisfy
        ``penalty_order < df <= n_knots + degree - 1``.
    n_knots : int, default=20
        Number of equally spaced knots of the B-spline basis (including the boundaries).
    degree : int, default=3
        Degree of the B-spline basis (3 = cubic).
    penalty_order : int, default=2
        Order of the difference penalty on adjacent spline coefficients.
    early_stopping_rounds : int or None, default=None
        If set, stop when the loss on ``eval_set`` has not improved for this many steps and
        keep the ensemble with the lowest validation loss. Requires ``eval_set`` in ``fit``.
    verbose : int, default=0
        Print progress every ``verbose`` steps (0 = silent).

    Attributes
    ----------
    intercept_ : float
        Mean of the training target, the starting point of boosting.
    estimators_ : list of dict
        Selected base learners in order, each ``{"feature": int, "type": str, "model": ...}``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    lambda_penalties_ : dict
        Smoothing penalty of each feature's P-spline, keyed by feature index.
    validation_loss_ : list of float
        Mean squared error on ``eval_set`` after each step (empty without ``eval_set``).
    """

    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        base_learner="pspline",
        df=4,
        n_knots=20,
        degree=3,
        penalty_order=2,
        early_stopping_rounds=None,
        verbose=0,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.base_learner = base_learner
        self.df = df
        self.n_knots = n_knots
        self.degree = degree
        self.penalty_order = penalty_order
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose = verbose

    # ------------------------------------------------------------------ scikit-learn API

    _PARAM_NAMES = (
        "n_estimators",
        "learning_rate",
        "base_learner",
        "df",
        "n_knots",
        "degree",
        "penalty_order",
        "early_stopping_rounds",
        "verbose",
    )

    def get_params(self, deep=True):
        """Get the parameters of this estimator (scikit-learn compatible)."""
        return {name: getattr(self, name) for name in self._PARAM_NAMES}

    def set_params(self, **params):
        """Set the parameters of this estimator (scikit-learn compatible)."""
        for name, value in params.items():
            if name not in self._PARAM_NAMES:
                raise ValueError(f"Invalid parameter {name!r} for {type(self).__name__}.")
            setattr(self, name, value)
        return self

    def __repr__(self):
        defaults = type(self)().get_params()
        changed = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items() if v != defaults[k])
        return f"{type(self).__name__}({changed})"

    def __sklearn_tags__(self):
        from sklearn.utils import Tags, RegressorTags, TargetTags

        return Tags(
            estimator_type="regressor",
            target_tags=TargetTags(required=True),
            regressor_tags=RegressorTags(),
        )

    _estimator_type = "regressor"

    # ------------------------------------------------------------------ fitting

    def fit(self, X, y, eval_set=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        eval_set : tuple (X_val, y_val), optional
            Validation data; its loss is recorded in ``validation_loss_`` and used for
            early stopping.

        Returns
        -------
        self
        """
        self._validate_params()
        X, y = self._check_X_y(X, y)
        self.n_features_in_ = X.shape[1]
        has_val = eval_set is not None
        if self.early_stopping_rounds is not None and not has_val:
            raise ValueError("early_stopping_rounds requires eval_set in fit().")
        if has_val:
            if len(eval_set) != 2:
                raise ValueError("eval_set must be a tuple (X_val, y_val).")
            X_val, y_val = self._check_X_y(*eval_set)
            self._check_n_features(X_val)

        self.feature_min_, self.feature_max_ = X.min(axis=0), X.max(axis=0)
        # Constant features carry no information and would make the spline basis degenerate.
        self.active_features_ = np.flatnonzero(self.feature_max_ > self.feature_min_)
        self._fit_knots()
        learner_types = _BASE_LEARNERS[self.base_learner]
        bases = self._bases(X)
        if has_val:
            bases_val = self._bases(X_val)

        self.intercept_ = float(np.mean(y))
        f = np.full(len(y), self.intercept_)
        self.estimators_ = []
        self.validation_loss_ = []
        self.lambda_penalties_ = {}
        if has_val:
            f_val = np.full(len(y_val), self.intercept_)
            best_val_loss, best_n_estimators = np.mean((y_val - f_val) ** 2), 0

        active = self.active_features_
        lr = self.learning_rate
        if PSPLINE in learner_types and len(active):
            # Each feature's penalised inverse (BtB + lambda DtD)^-1 depends only on its basis,
            # so it is computed once. B_active: (n_active, n_samples, n_bases).
            B_active = np.ascontiguousarray(bases.pop(PSPLINE)[:, :, active].transpose(2, 0, 1))
            BtB = np.matmul(B_active.transpose(0, 2, 1), B_active)
            A_invs = []
            for j, feature in enumerate(active):
                A_inv, lam = penalised_inverse(BtB[j], self.penalty_order, self.df)
                A_invs.append(A_inv)
                self.lambda_penalties_[int(feature)] = lam
            A_invs = np.stack(A_invs)
        if STUMP in learner_types and len(active):
            stump_fitter = StumpFitter(X)

        for step in range(self.n_estimators):
            # The negative gradient of the squared loss is the residual.
            residuals = y - f
            sse_now = residuals @ residuals
            # Sum of squared residuals after the update; it must improve on the current one.
            best, best_sse = None, sse_now

            if PSPLINE in learner_types and len(active):
                Btr = np.matmul(residuals, B_active)  # (n_active, n_bases)
                coeffs = np.matmul(A_invs, Btr[:, :, None])[:, :, 0]
                preds = np.matmul(B_active, coeffs[:, :, None])[:, :, 0]  # (n_active, n_samples)
                sse = sse_now - 2 * lr * (preds @ residuals) + lr**2 * np.einsum("ij,ij->i", preds, preds)
                j = int(np.argmin(sse))
                if sse[j] < best_sse:
                    feature = int(active[j])
                    best_sse = sse[j]
                    model = PSpline.from_coefficients(
                        coeffs[j], self.penalty_order, self.df, self.lambda_penalties_[feature]
                    )
                    best = (PSPLINE, feature, model, preds[j])

            if STUMP in learner_types and len(active):
                gains, make_stump = stump_fitter.fit(residuals, active)
                # For a least-squares fit, residuals @ pred == pred @ pred == gain.
                sse = sse_now - (2 * lr - lr**2) * gains
                j = int(np.argmin(sse))
                if sse[j] < best_sse:
                    feature = int(active[j])
                    best_sse = sse[j]
                    model = make_stump(j)
                    best = (STUMP, feature, model, model.predict(X[:, feature]))

            if best is None:
                break
            learner_type, feature, model, pred = best
            self.estimators_.append({"feature": feature, "type": learner_type, "model": model})
            f += lr * pred

            if self.verbose and (step + 1) % int(self.verbose) == 0:
                msg = f"step {step + 1}/{self.n_estimators}  train mse {best_sse / len(y):.6f}"
            else:
                msg = None

            if has_val:
                f_val += lr * model.predict(bases_val[learner_type][:, :, feature])
                val_loss = float(np.mean((y_val - f_val) ** 2))
                self.validation_loss_.append(val_loss)
                if msg:
                    msg += f"  val mse {val_loss:.6f}"
                if val_loss < best_val_loss:
                    best_val_loss, best_n_estimators = val_loss, len(self.estimators_)
                elif (
                    self.early_stopping_rounds is not None
                    and len(self.estimators_) - best_n_estimators >= self.early_stopping_rounds
                ):
                    # Stop after early_stopping_rounds steps without improvement and drop them.
                    del self.estimators_[best_n_estimators:]
                    if self.verbose:
                        print(f"early stopping at step {step + 1}; keeping {best_n_estimators} learners")
                    break
            if msg:
                print(msg)
        return self

    # ------------------------------------------------------------------ prediction

    def predict(self, X):
        """Predict the target for ``X``.

        P-spline effects are held constant outside the range of the training data (they are
        evaluated at the nearest boundary), so predictions never extrapolate polynomials.
        """
        self._check_fitted()
        X = self._check_X(X)
        self._check_n_features(X)
        return self._predict_from_bases(self._bases(X))

    def score(self, X, y):
        """Coefficient of determination R^2 of the prediction."""
        X, y = self._check_X_y(X, y)
        residual = np.sum((y - self.predict(X)) ** 2)
        total = np.sum((y - y.mean()) ** 2)
        return 1.0 - residual / total if total > 0 else 0.0

    def predict_components(self, X):
        """Contribution of each feature to the prediction.

        Returns an array of shape (n_samples, n_features) whose rows sum to
        ``predict(X) - intercept_``.
        """
        self._check_fitted()
        X = self._check_X(X)
        self._check_n_features(X)
        bases = self._bases(X)
        components = np.zeros(X.shape)
        for feature, contribution in self._feature_contributions(bases).items():
            components[:, feature] = contribution
        return components

    def feature_importance(self, X, y):
        """Relative increase in mean squared error when each feature's effect is removed.

        Returns an array of shape (n_features,). Features that were never selected have
        importance 0.
        """
        X, y = self._check_X_y(X, y)
        components = self.predict_components(X)
        prediction = self.intercept_ + components.sum(axis=1)
        baseline_mse = np.mean((y - prediction) ** 2)
        importance = np.zeros(X.shape[1])
        for feature in np.flatnonzero(np.any(components != 0, axis=0)):
            mse = np.mean((y - (prediction - components[:, feature])) ** 2)
            importance[feature] = (mse - baseline_mse) / baseline_mse
        return importance

    # ------------------------------------------------------------------ internals

    def _validate_params(self):
        def check_int(name, minimum):
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")

        check_int("n_estimators", 1)
        check_int("n_knots", 2)
        check_int("degree", 1)
        check_int("penalty_order", 1)
        if not isinstance(self.verbose, bool):
            check_int("verbose", 0)
        if self.early_stopping_rounds is not None:
            check_int("early_stopping_rounds", 1)
        if not isinstance(self.learning_rate, numbers.Real) or not self.learning_rate > 0:
            raise ValueError(f"learning_rate must be a positive number, got {self.learning_rate!r}.")
        if self.base_learner not in _BASE_LEARNERS:
            raise ValueError(f"base_learner must be one of {sorted(_BASE_LEARNERS)}, got {self.base_learner!r}.")
        n_bases = self.n_knots + self.degree - 1
        if PSPLINE in _BASE_LEARNERS[self.base_learner] and not self.penalty_order < self.df <= n_bases:
            raise ValueError(
                f"df must satisfy penalty_order < df <= n_knots + degree - 1 "
                f"({self.penalty_order} < df <= {n_bases}), got df={self.df!r}."
            )

    @staticmethod
    def _check_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"Expected a 2D array of shape (n_samples, n_features), got shape {X.shape}.")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError(f"Found array with shape {X.shape}; at least one sample and one feature are required.")
        if not np.all(np.isfinite(X)):
            raise ValueError("Input X contains NaN or infinity.")
        return X

    def _check_X_y(self, X, y):
        X = self._check_X(X)
        y = np.asarray(y, dtype=float)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim != 1:
            raise ValueError(f"Expected a 1D target, got shape {y.shape}.")
        if len(y) != len(X):
            raise ValueError(f"X has {len(X)} samples but y has {len(y)}.")
        if not np.all(np.isfinite(y)):
            raise ValueError("Input y contains NaN or infinity.")
        return X, y

    def _check_n_features(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, but {type(self).__name__} was fitted with {self.n_features_in_}.")

    def _check_fitted(self):
        if not hasattr(self, "estimators_"):
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet; call fit() first.")

    def _fit_knots(self):
        # Constant features get a dummy range; they are never used as base learners.
        constant = self.feature_max_ <= self.feature_min_
        x_min = np.where(constant, self.feature_min_ - 0.5, self.feature_min_)
        x_max = np.where(constant, self.feature_max_ + 0.5, self.feature_max_)
        n_features = len(x_min)
        inner = np.linspace(x_min, x_max, self.n_knots)
        self.knots_ = np.concatenate(
            (np.full((self.degree, n_features), x_min), inner, np.full((self.degree, n_features), x_max))
        )

    def _bases(self, X):
        """Design arrays per base-learner type, each of shape (n_samples, n_columns, n_features)."""
        learner_types = _BASE_LEARNERS[self.base_learner]
        bases = {}
        if PSPLINE in learner_types:
            # Splines are only defined on the training range; outside it they are held constant.
            X_clipped = np.clip(X, self.feature_min_, self.feature_max_)
            bases[PSPLINE] = create_b_spline_basis(X_clipped, self.knots_, self.degree)
        if STUMP in learner_types:
            bases[STUMP] = X.reshape(-1, 1, X.shape[1])
        return bases

    def _feature_contributions(self, bases):
        """Summed contribution of each selected feature, keyed by feature index."""
        contributions = {}
        # P-spline learners are linear in their coefficients, so all learners on the same
        # feature are summed into one coefficient vector before predicting.
        spline_coeffs = {}
        for est in self.estimators_:
            feature = est["feature"]
            if est["type"] == PSPLINE:
                spline_coeffs[feature] = spline_coeffs.get(feature, 0) + est["model"].coeff_
            else:
                pred = est["model"].predict(bases[STUMP][:, :, feature])
                contributions[feature] = contributions.get(feature, 0) + self.learning_rate * pred
        for feature, coeff in spline_coeffs.items():
            pred = bases[PSPLINE][:, :, feature] @ coeff
            contributions[feature] = contributions.get(feature, 0) + self.learning_rate * pred
        return contributions

    def _predict_from_bases(self, bases):
        n_samples = next(iter(bases.values())).shape[0]
        f = np.full(n_samples, self.intercept_)
        for contribution in self._feature_contributions(bases).values():
            f += contribution
        return f
