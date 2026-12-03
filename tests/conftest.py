import numpy as np
import pytest


def _additive_data(n, seed, n_features=5, noise=0.1):
    """Additive signal in features 0 and 1; the remaining features are pure noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, (n, n_features))
    y = np.sin(x[:, 0]) + x[:, 1] ** 2 / 6 + rng.normal(0, noise, n)
    return x, y


@pytest.fixture
def additive_data():
    return _additive_data(200, seed=0)


@pytest.fixture
def additive_val_data():
    return _additive_data(100, seed=1)
