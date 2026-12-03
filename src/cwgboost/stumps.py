import numpy as np


class Stump:
    """A regression stump on a single feature: ``left_value`` if x <= threshold else ``right_value``."""

    def __init__(self, threshold, left_value, right_value):
        self.threshold = threshold
        self.left_value = left_value
        self.right_value = right_value

    def predict(self, X):
        x = np.asarray(X).reshape(len(X), -1)[:, 0]
        return np.where(x <= self.threshold, self.left_value, self.right_value)


class StumpFitter:
    """Fits least-squares stumps on every feature at once.

    The features are sorted once; each fit then needs only cumulative sums of the
    residuals, which is O(n_obs * n_features) instead of one tree fit per feature.
    """

    def __init__(self, x):
        n_obs = x.shape[0]
        self.order = np.argsort(x, axis=0, kind="stable").T  # (n_features, n_obs)
        x_sorted = np.take_along_axis(x.T, self.order, axis=1)
        # A split after position m (1 <= m < n_obs) is valid only between distinct values.
        self.valid = x_sorted[:, 1:] > x_sorted[:, :-1]
        self.thresholds = (x_sorted[:, 1:] + x_sorted[:, :-1]) / 2
        self.n_left = np.arange(1, n_obs, dtype=float)
        self.n_right = n_obs - self.n_left

    def fit(self, residuals, features):
        """Finds the best stump on each feature in ``features``.

        Returns ``(gains, make_stump)``. ``gains[j]`` is the sum of squared fitted values of
        the best stump on ``features[j]`` (-inf if the feature cannot be split); for a
        least-squares fit this also equals its inner product with the residuals.
        ``make_stump(j)`` builds that stump.
        """
        r_sorted = residuals[self.order[features]]
        total = r_sorted.sum(axis=1, keepdims=True)
        s_left = np.cumsum(r_sorted, axis=1)[:, :-1]
        s_right = total - s_left
        gain = s_left ** 2 / self.n_left + s_right ** 2 / self.n_right
        gain = np.where(self.valid[features], gain, -np.inf)
        best = np.argmax(gain, axis=1)
        gains = gain[np.arange(len(features)), best]

        def make_stump(j):
            m = best[j]
            return Stump(
                self.thresholds[features[j], m],
                s_left[j, m] / self.n_left[m],
                s_right[j, m] / self.n_right[m],
            )

        return gains, make_stump
