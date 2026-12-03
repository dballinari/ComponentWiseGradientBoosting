"""Times CWGBoost.fit and predict on synthetic additive data.

Usage: python benchmarks/benchmark.py
"""
import time

import numpy as np

from cwgboost.boosting import BaseLearner, CWGBoost


def make_data(n, p, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, (n, p))
    y = np.sin(x[:, 0]) + x[:, 1] ** 2 / 6 + 0.5 * x[:, 2] + rng.normal(0, 0.3, n)
    return x, y


def bench(n, p, steps, base_learner):
    x, y = make_data(n, p)
    model = CWGBoost(num_steps=steps, base_learner=base_learner)
    t0 = time.perf_counter()
    model.fit(x, y)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = model.predict(x)
    t_pred = time.perf_counter() - t0
    mse = np.mean((pred - y) ** 2)
    print(f"{base_learner.name:9s} n={n:6d} p={p:3d} steps={steps:4d}  fit {t_fit:7.2f}s  predict {t_pred:6.3f}s  train MSE {mse:.5f}")


if __name__ == "__main__":
    for base_learner in (BaseLearner.PSPLINE, BaseLearner.TREESTUMP):
        bench(1000, 10, 200, base_learner)
        bench(5000, 20, 200, base_learner)
