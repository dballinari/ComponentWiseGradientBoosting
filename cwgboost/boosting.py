import warnings
from enum import Enum

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from .basis import create_b_spline_basis
from .psplines import PSpline


class BaseLearner(Enum):
    PSPLINE = 1
    TREESTUMP = 2
    ALL = 3


class CWGBoost:
    def __init__(self, learning_rate: float=0.1, num_steps: int=100, base_learner: BaseLearner=BaseLearner.PSPLINE, degree: int=3, n_knots: int=20, penalty_order: int=2, df: int=4):
        self.learning_rate = learning_rate
        self.num_steps = num_steps
        self.degree = degree
        self.n_knots = n_knots
        self.penalty_order = penalty_order
        self.df = df
        self.base_learner = base_learner

    @property
    def _learner_types(self):
        if self.base_learner == BaseLearner.ALL:
            return [BaseLearner.PSPLINE, BaseLearner.TREESTUMP]
        if self.base_learner in (BaseLearner.PSPLINE, BaseLearner.TREESTUMP):
            return [self.base_learner]
        raise ValueError(f"Invalid base learner: {self.base_learner!r}")

    def _bases(self, x, warn_outside_range=True):
        """Design arrays per base-learner type, each of shape (n_obs, n_columns, n_features)."""
        bases = {}
        if BaseLearner.PSPLINE in self._learner_types:
            bases[BaseLearner.PSPLINE] = create_b_spline_basis(self._clip_to_training_range(x, warn_outside_range), self.knots, self.degree)
        if BaseLearner.TREESTUMP in self._learner_types:
            bases[BaseLearner.TREESTUMP] = x.reshape(-1, 1, x.shape[1])
        return bases

    def fit(self, x, y, x_val=None, y_val=None, early_stopping_rounds=None, verbose=False):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        has_val = x_val is not None and y_val is not None
        if early_stopping_rounds is not None and not has_val:
            raise ValueError("early_stopping_rounds requires x_val and y_val.")

        self.x_min_, self.x_max_ = np.min(x, axis=0), np.max(x, axis=0)
        # Constant features carry no information and would make the spline basis degenerate.
        self.active_features_ = np.flatnonzero(self.x_max_ > self.x_min_)
        self._fit_knots(x)
        bases = self._bases(x)
        if has_val:
            x_val = np.asarray(x_val, dtype=float)
            y_val = np.asarray(y_val, dtype=float)
            bases_val = self._bases(x_val, warn_outside_range=False)

        # The lambda penalty of each feature's P-spline is determined once from the degrees of
        # freedom and then reused in every iteration.
        lambda_penalties = {}

        self.mean_ = np.mean(y)
        f = np.full(len(y), self.mean_)
        self.models = []
        self.validation_loss_ = []
        if has_val:
            f_val = np.full(len(y_val), self.mean_)
            best_val_loss, best_n_models = np.mean((y_val - f_val) ** 2), 0

        for step_i in range(self.num_steps):
            # Only the squared loss is implemented, whose negative gradient is the residual.
            residuals = y - f

            best = None
            best_loss = np.mean(residuals ** 2)

            if verbose and (step_i + 1) % 10 == 0:
                print(f"Step {step_i + 1}/{self.num_steps}")

            for learner_type in self._learner_types:
                basis = bases[learner_type]
                for i in self.active_features_:
                    if learner_type == BaseLearner.TREESTUMP:
                        base_learner = DecisionTreeRegressor(max_depth=1).fit(basis[:, :, i], residuals)
                    else:
                        base_learner = PSpline(penalty_order=self.penalty_order, df=self.df, lambda_penalty=lambda_penalties.get(i))
                        base_learner.fit(basis[:, :, i], residuals)
                        lambda_penalties[i] = base_learner.lambda_penalty
                    pred_base_learner = base_learner.predict(basis[:, :, i])
                    loss_base_learner = np.mean((residuals - self.learning_rate * pred_base_learner) ** 2)
                    if loss_base_learner < best_loss:
                        best_loss = loss_base_learner
                        best = (learner_type, i, base_learner, pred_base_learner)

            if best is None:
                break
            learner_type, feature, base_learner, pred = best
            self.models.append({'feature': feature, 'model': base_learner, 'type': learner_type})
            f += self.learning_rate * pred

            if has_val:
                f_val += self.learning_rate * base_learner.predict(bases_val[learner_type][:, :, feature])
                val_loss = np.mean((y_val - f_val) ** 2)
                self.validation_loss_.append(val_loss)
                if val_loss < best_val_loss:
                    best_val_loss, best_n_models = val_loss, len(self.models)
                elif early_stopping_rounds is not None and len(self.models) - best_n_models >= early_stopping_rounds:
                    # Stop after early_stopping_rounds steps without improvement and drop them.
                    self.models = self.models[:best_n_models]
                    break
        return self

    def _fit_knots(self, x):
        # Constant features get a dummy range; they are never used as base learners.
        constant = self.x_max_ <= self.x_min_
        x_min = np.where(constant, self.x_min_ - 0.5, self.x_min_)
        x_max = np.where(constant, self.x_max_ + 0.5, self.x_max_)
        knots = np.linspace(x_min, x_max, self.n_knots)
        self.knots = np.concatenate((np.full((self.degree, x.shape[1]), x_min), knots, np.full((self.degree, x.shape[1]), x_max)))

    def _clip_to_training_range(self, x, warn=True):
        """Splines are only defined on the training range; outside it they are held constant."""
        clipped = np.clip(x, self.x_min_, self.x_max_)
        if warn and np.any(clipped != x):
            warnings.warn(
                "Some feature values lie outside the training range; P-spline predictions are "
                "held constant at the boundary for those values.",
                stacklevel=4,
            )
        return clipped

    def predict(self, x):
        return self._predict_from_bases(self._bases(np.asarray(x, dtype=float)))

    def _predict_from_bases(self, bases, exclude_feature=None):
        n_obs = next(iter(bases.values())).shape[0]
        f = np.full(n_obs, self.mean_)
        for model in self.models:
            if model['feature'] != exclude_feature:
                f += self.learning_rate * model['model'].predict(bases[model['type']][:, :, model['feature']])
        return f

    def feature_importance(self, x, y):
        """Relative increase in MSE when the contribution of each feature is removed."""
        bases = self._bases(np.asarray(x, dtype=float))
        baseline_mse = np.mean((y - self._predict_from_bases(bases)) ** 2)
        return {
            feature: (np.mean((y - self._predict_from_bases(bases, exclude_feature=feature)) ** 2) - baseline_mse) / baseline_mse
            for feature in range(x.shape[1])
        }
