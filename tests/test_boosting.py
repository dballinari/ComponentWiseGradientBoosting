import numpy as np
import pytest

from cwgboost.boosting import BaseLearner, CWGBoost

LEARNERS = [BaseLearner.PSPLINE, BaseLearner.TREESTUMP]


def _mse(a, b):
    return float(np.mean((a - b) ** 2))


@pytest.mark.parametrize("base_learner", LEARNERS)
def test_fit_beats_mean_prediction(base_learner, additive_data, additive_val_data):
    x, y = additive_data
    x_val, y_val = additive_val_data
    model = CWGBoost(num_steps=100, base_learner=base_learner)
    model.fit(x, y, x_val=x_val, y_val=y_val)
    assert _mse(model.predict(x_val), y_val) < 0.5 * np.var(y_val)


@pytest.mark.parametrize("base_learner", LEARNERS)
def test_only_informative_features_are_selected(base_learner, additive_data):
    x, y = additive_data
    model = CWGBoost(num_steps=50, base_learner=base_learner)
    model.fit(x, y, x_val=x, y_val=y)
    assert {m["feature"] for m in model.models} == {0, 1}


@pytest.mark.parametrize("base_learner", LEARNERS)
def test_feature_importance(base_learner, additive_data):
    x, y = additive_data
    model = CWGBoost(num_steps=50, base_learner=base_learner)
    model.fit(x, y, x_val=x, y_val=y)
    imp = model.feature_importance(x, y)
    assert set(imp) == set(range(x.shape[1]))
    assert imp[0] > imp[1] > 0
    assert all(imp[j] == 0 for j in (2, 3, 4))


def test_training_loss_decreases_with_more_steps(additive_data):
    x, y = additive_data
    losses = []
    for steps in (10, 50, 200):
        model = CWGBoost(num_steps=steps)
        model.fit(x, y, x_val=x, y_val=y)
        losses.append(_mse(model.predict(x), y))
    assert losses[0] > losses[1] > losses[2]


def test_intercept_only_when_target_is_constant():
    x = np.random.default_rng(0).uniform(size=(50, 3))
    y = np.full(50, 2.5)
    model = CWGBoost(num_steps=10)
    model.fit(x, y, x_val=x, y_val=y)
    assert model.models == []
    np.testing.assert_allclose(model.predict(x), 2.5)


def test_pspline_reference_predictions(additive_data):
    """Pins current numerical output so refactoring cannot silently change results."""
    x, y = additive_data
    model = CWGBoost(learning_rate=0.1, num_steps=30, n_knots=20, df=4)
    model.fit(x, y, x_val=x, y_val=y)
    grid = np.linspace(-2.5, 2.5, 5)
    x_new = np.column_stack([grid] * x.shape[1])
    expected = np.load(_reference_path())
    np.testing.assert_allclose(model.predict(x_new), expected, rtol=1e-8, atol=1e-10)


def _reference_path():
    from pathlib import Path

    return Path(__file__).parent / "data" / "pspline_reference_predictions.npy"


def test_early_stopping_stops_before_num_steps():
    rng = np.random.default_rng(3)
    x = rng.uniform(-3, 3, (60, 5))
    y = np.sin(x[:, 0]) + rng.normal(0, 0.5, 60)
    x_val = rng.uniform(-3, 3, (60, 5))
    y_val = np.sin(x_val[:, 0]) + rng.normal(0, 0.5, 60)
    model = CWGBoost(learning_rate=0.5, num_steps=500, df=8)
    model.fit(x, y, x_val=x_val, y_val=y_val, early_stopping_rounds=5)
    assert 0 < len(model.models) < 500


# --- Known bugs, to be fixed in step 2. strict=True makes these fail once fixed. ---


@pytest.mark.xfail(strict=True, raises=TypeError, reason="fit() calls len(y_val) when y_val is None")
def test_fit_without_validation_data(additive_data):
    x, y = additive_data
    CWGBoost(num_steps=5).fit(x, y)


@pytest.mark.xfail(strict=True, raises=ValueError, reason="BaseLearner.ALL is declared but not implemented")
def test_base_learner_all(additive_data):
    x, y = additive_data
    CWGBoost(num_steps=5, base_learner=BaseLearner.ALL).fit(x, y, x_val=x, y_val=y)
