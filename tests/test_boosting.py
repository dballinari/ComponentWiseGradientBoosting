import numpy as np
import pytest

from cwgboost.boosting import BaseLearner, CWGBoost

LEARNERS = [BaseLearner.PSPLINE, BaseLearner.TREESTUMP]


def _mse(a, b):
    return float(np.mean((a - b) ** 2))


@pytest.mark.filterwarnings("ignore:Some feature values lie outside")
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


def test_fit_without_validation_data(additive_data):
    x, y = additive_data
    model = CWGBoost(num_steps=20).fit(x, y)
    assert len(model.models) == 20
    assert model.validation_loss_ == []


def test_early_stopping_requires_validation_data(additive_data):
    x, y = additive_data
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        CWGBoost(num_steps=5).fit(x, y, early_stopping_rounds=3)


@pytest.mark.filterwarnings("ignore:Some feature values lie outside")
def test_early_stopping_keeps_models_up_to_best_validation_loss():
    rng = np.random.default_rng(3)
    x = rng.uniform(-3, 3, (60, 5))
    y = np.sin(x[:, 0]) + rng.normal(0, 0.5, 60)
    x_val = rng.uniform(-3, 3, (60, 5))
    y_val = np.sin(x_val[:, 0]) + rng.normal(0, 0.5, 60)
    rounds = 5
    model = CWGBoost(learning_rate=0.5, num_steps=500, df=8)
    model.fit(x, y, x_val=x_val, y_val=y_val, early_stopping_rounds=rounds)
    losses = np.array(model.validation_loss_)
    n_best = len(model.models)
    # The kept ensemble is the one with the lowest validation loss ...
    assert losses[n_best - 1] == losses.min()
    # ... and training stopped exactly `rounds` steps after it.
    assert len(losses) == n_best + rounds
    np.testing.assert_allclose(np.mean((model.predict(x_val) - y_val) ** 2), losses.min())


def test_base_learner_all_uses_both_learner_types(additive_data):
    x, y = additive_data
    model = CWGBoost(num_steps=100, base_learner=BaseLearner.ALL).fit(x, y)
    assert {m["type"] for m in model.models} == {BaseLearner.PSPLINE, BaseLearner.TREESTUMP}
    assert np.mean((model.predict(x) - y) ** 2) < 0.1 * np.var(y)


@pytest.mark.parametrize("base_learner", [BaseLearner.PSPLINE, BaseLearner.TREESTUMP, BaseLearner.ALL])
def test_constant_feature_is_ignored(base_learner, additive_data):
    x, y = additive_data
    x = x.copy()
    x[:, 0] = 1.0
    model = CWGBoost(num_steps=20, base_learner=base_learner).fit(x, y)
    assert 0 not in {m["feature"] for m in model.models}
    assert np.isfinite(model.predict(x)).all()


def test_small_n_knots_does_not_crash(additive_data):
    # Used to crash in the df -> lambda search.
    x, y = additive_data
    CWGBoost(num_steps=10, n_knots=10).fit(x, y)


def test_prediction_outside_training_range_is_constant_and_warns(additive_data):
    x, y = additive_data
    model = CWGBoost(num_steps=50).fit(x, y)
    edge = np.full((1, x.shape[1]), x.max())
    beyond = edge + 10
    with pytest.warns(UserWarning, match="outside the training range"):
        pred_beyond = model.predict(beyond)
    np.testing.assert_allclose(pred_beyond, model.predict(np.minimum(edge, x.max(axis=0))))
