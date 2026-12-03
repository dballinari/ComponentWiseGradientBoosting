import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from cwgboost.stumps import StumpFitter


@pytest.mark.parametrize("seed", range(5))
def test_stumps_match_sklearn(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, (300, 4))
    x[:, 3] = np.round(x[:, 3])  # feature with many ties
    r = np.sin(x[:, 0]) + 0.3 * x[:, 3] + rng.normal(0, 0.3, 300)
    features = np.arange(4)
    gains, make_stump = StumpFitter(x).fit(r, features)
    for j in features:
        tree = DecisionTreeRegressor(max_depth=1).fit(x[:, [j]], r)
        expected = tree.predict(x[:, [j]])
        np.testing.assert_allclose(make_stump(j).predict(x[:, j]), expected, atol=1e-12)
        assert gains[j] == pytest.approx(expected @ expected)
        assert gains[j] == pytest.approx(expected @ r)


def test_unsplittable_feature_has_no_gain():
    x = np.column_stack([np.ones(20), np.arange(20.0)])
    gains, _ = StumpFitter(x).fit(np.arange(20.0), np.array([0, 1]))
    assert gains[0] == -np.inf
    assert np.isfinite(gains[1])
