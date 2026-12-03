"""Fit an additive model on synthetic data and plot the estimated feature effects.

Run with: python examples/additive_regression.py  (needs matplotlib)
"""
import matplotlib.pyplot as plt
import numpy as np

from cwgboost import CWGBoost


def make_data(n, rng):
    x = rng.uniform(-3, 3, (n, 6))
    # Only the first three features matter; the rest are noise.
    y = np.sin(x[:, 0]) + x[:, 1] ** 2 / 4 + np.where(x[:, 2] > 1, 1.0, 0.0) + rng.normal(0, 0.3, n)
    return x, y


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    rng = np.random.default_rng(42)
    x_train, y_train = make_data(1000, rng)
    x_val, y_val = make_data(300, rng)
    x_test, y_test = make_data(300, rng)

    model = CWGBoost(n_estimators=2000, learning_rate=0.1, base_learner="both", early_stopping_rounds=50)
    model.fit(x_train, y_train, eval_set=(x_val, y_val))

    print(f"selected {len(model.estimators_)} base learners")
    print("test R^2:", round(model.score(x_test, y_test), 3))
    print("feature importance:", np.round(model.feature_importance(x_test, y_test), 3))

    grid = np.linspace(-3, 3, 200)
    effects = model.predict_components(np.column_stack([grid] * x_train.shape[1]))
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
    for j, ax in enumerate(axes.ravel()):
        ax.plot(grid, effects[:, j])
        ax.set_title(f"feature {j}")
    fig.suptitle("Estimated feature effects")
    fig.tight_layout()
    plt.show()
