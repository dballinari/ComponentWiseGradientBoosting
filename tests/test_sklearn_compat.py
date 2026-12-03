import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn.base import clone, is_regressor  # noqa: E402
from sklearn.model_selection import GridSearchCV, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from cwgboost import CWGBoost  # noqa: E402


def test_clone_and_is_regressor():
    model = CWGBoost(n_estimators=7, base_learner="both")
    copy = clone(model)
    assert copy.get_params() == model.get_params()
    assert is_regressor(model)


def test_works_in_pipeline_and_cross_validation(additive_data):
    x, y = additive_data
    pipe = make_pipeline(StandardScaler(), CWGBoost(n_estimators=50))
    scores = cross_val_score(pipe, x, y, cv=3)
    assert np.all(scores > 0.5)


def test_grid_search(additive_data):
    x, y = additive_data
    search = GridSearchCV(CWGBoost(), {"n_estimators": [5, 50]}, cv=3).fit(x, y)
    assert search.best_params_ == {"n_estimators": 50}
