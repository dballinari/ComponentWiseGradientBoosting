import warnings
from enum import Enum

import numpy as np

from .basis import create_b_spline_basis
from .psplines import PSpline, penalised_inverse
from .stumps import StumpFitter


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

        self.mean_ = np.mean(y)
        f = np.full(len(y), self.mean_)
        self.models = []
        self.validation_loss_ = []
        if has_val:
            f_val = np.full(len(y_val), self.mean_)
            best_val_loss, best_n_models = np.mean((y_val - f_val) ** 2), 0

        active = self.active_features_
        lr = self.learning_rate
        if BaseLearner.PSPLINE in self._learner_types:
            # Each feature's penalised inverse (BtB + lambda DtD)^-1 depends only on its basis, so
            # it is computed once. B_active: (n_active, n_obs, n_bases).
            B_active = np.ascontiguousarray(bases.pop(BaseLearner.PSPLINE)[:, :, active].transpose(2, 0, 1))
            BtB = np.matmul(B_active.transpose(0, 2, 1), B_active)
            A_invs, self.lambda_penalties_ = [], {}
            for j, feature in enumerate(active):
                A_inv, lam = penalised_inverse(BtB[j], self.penalty_order, self.df)
                A_invs.append(A_inv)
                self.lambda_penalties_[int(feature)] = lam
            A_invs = np.stack(A_invs) if A_invs else np.empty((0, 0, 0))
        if BaseLearner.TREESTUMP in self._learner_types:
            stump_fitter = StumpFitter(x)

        for step_i in range(self.num_steps):
            # Only the squared loss is implemented, whose negative gradient is the residual.
            residuals = y - f
            sq_res = residuals @ residuals

            best = None
            # Sum of squared residuals after the update; it must improve on the current one.
            best_sse = sq_res

            if verbose and (step_i + 1) % 10 == 0:
                print(f"Step {step_i + 1}/{self.num_steps}")

            if len(active) and BaseLearner.PSPLINE in self._learner_types:
                Btr = np.matmul(residuals, B_active)  # (n_active, n_bases)
                coeffs = np.matmul(A_invs, Btr[:, :, None])[:, :, 0]
                preds = np.matmul(B_active, coeffs[:, :, None])[:, :, 0]  # (n_active, n_obs)
                sse = sq_res - 2 * lr * (preds @ residuals) + lr ** 2 * np.einsum("ij,ij->i", preds, preds)
                j = int(np.argmin(sse))
                if sse[j] < best_sse:
                    best_sse = sse[j]
                    model = PSpline.from_coefficients(coeffs[j], self.penalty_order, self.df, self.lambda_penalties_[int(active[j])])
                    best = (BaseLearner.PSPLINE, int(active[j]), model, preds[j])

            if len(active) and BaseLearner.TREESTUMP in self._learner_types:
                gains, make_stump = stump_fitter.fit(residuals, active)
                # For a least-squares fit, residuals @ pred == pred @ pred == gain.
                sse = sq_res - (2 * lr - lr ** 2) * gains
                j = int(np.argmin(sse))
                if sse[j] < best_sse:
                    best_sse = sse[j]
                    model = make_stump(j)
                    feature = int(active[j])
                    best = (BaseLearner.TREESTUMP, feature, model, model.predict(x[:, feature]))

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
        # P-spline base learners are linear in their coefficients, so all learners on the same
        # feature can be summed into a single coefficient vector before predicting.
        spline_coeffs = {}
        for model in self.models:
            feature = model['feature']
            if feature == exclude_feature:
                continue
            if model['type'] == BaseLearner.PSPLINE:
                spline_coeffs[feature] = spline_coeffs.get(feature, 0) + model['model'].coeff_
            else:
                f += self.learning_rate * model['model'].predict(bases[model['type']][:, :, feature])
        for feature, coeff in spline_coeffs.items():
            f += self.learning_rate * (bases[BaseLearner.PSPLINE][:, :, feature] @ coeff)
        return f

    def feature_importance(self, x, y):
        """Relative increase in MSE when the contribution of each feature is removed."""
        bases = self._bases(np.asarray(x, dtype=float))
        baseline_mse = np.mean((y - self._predict_from_bases(bases)) ** 2)
        return {
            feature: (np.mean((y - self._predict_from_bases(bases, exclude_feature=feature)) ** 2) - baseline_mse) / baseline_mse
            for feature in range(x.shape[1])
        }
