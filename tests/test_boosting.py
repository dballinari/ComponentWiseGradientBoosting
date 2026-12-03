from pathlib import Path

import numpy as np
import pytest

from cwgboost import CWGBoost, NotFittedError

LEARNERS = ["pspline", "stump"]


def _mse(a, b):
    return float(np.mean((a - b) ** 2))


@pytest.mark.parametrize("base_learner", LEARNERS + ["both"])
def test_fit_beats_mean_prediction(base_learner, additive_data, additive_val_data):
    x, y = additive_data
    x_val, y_val = additive_val_data
    model = CWGBoost(n_estimators=100, base_learner=base_learner).fit(x, y)
    assert _mse(model.predict(x_val), y_val) < 0.5 * np.var(y_val)
    assert model.score(x_val, y_val) > 0.5


@pytest.mark.parametrize("base_learner", LEARNERS)
def test_only_informative_features_are_selected(base_learner, additive_data):
    x, y = additive_data
    model = CWGBoost(n_estimators=50, base_learner=base_learner).fit(x, y)
    assert {m["feature"] for m in model.estimators_} == {0, 1}


@pytest.mark.parametrize("base_learner", LEARNERS)
def test_feature_importance(base_learner, additive_data):
    x, y = additive_data
    model = CWGBoost(n_estimators=50, base_learner=base_learner).fit(x, y)
    imp = model.feature_importance(x, y)
    assert imp.shape == (x.shape[1],)
    assert imp[0] > imp[1] > 0
    assert np.all(imp[2:] == 0)


@pytest.mark.parametrize("base_learner", LEARNERS + ["both"])
def test_components_sum_to_prediction(base_learner, additive_data):
    x, y = additive_data
    model = CWGBoost(n_estimators=50, base_learner=base_learner).fit(x, y)
    components = model.predict_components(x)
    assert components.shape == x.shape
    np.testing.assert_allclose(model.intercept_ + components.sum(axis=1), model.predict(x))
    assert np.all(components[:, 2:] == 0)


def test_training_loss_decreases_with_more_steps(additive_data):
    x, y = additive_data
    losses = [_mse(CWGBoost(n_estimators=n).fit(x, y).predict(x), y) for n in (10, 50, 200)]
    assert losses[0] > losses[1] > losses[2]


def test_intercept_only_when_target_is_constant():
    x = np.random.default_rng(0).uniform(size=(50, 3))
    y = np.full(50, 2.5)
    model = CWGBoost(n_estimators=10).fit(x, y)
    assert model.estimators_ == []
    np.testing.assert_allclose(model.predict(x), 2.5)


def test_pspline_reference_predictions(additive_data):
    """Pins numerical output so refactoring cannot silently change results."""
    x, y = additive_data
    model = CWGBoost(learning_rate=0.1, n_estimators=30, n_knots=20, df=4).fit(x, y)
    grid = np.linspace(-2.5, 2.5, 5)
    x_new = np.column_stack([grid] * x.shape[1])
    expected = np.load(Path(__file__).parent / "data" / "pspline_reference_predictions.npy")
    np.testing.assert_allclose(model.predict(x_new), expected, rtol=1e-8, atol=1e-10)


def test_fit_without_eval_set_records_no_validation_loss(additive_data):
    x, y = additive_data
    model = CWGBoost(n_estimators=20).fit(x, y)
    assert len(model.estimators_) == 20
    assert model.validation_loss_ == []


def test_eval_set_records_validation_loss(additive_data, additive_val_data):
    x, y = additive_data
    model = CWGBoost(n_estimators=20).fit(x, y, eval_set=additive_val_data)
    assert len(model.validation_loss_) == 20


def test_early_stopping_requires_eval_set(additive_data):
    x, y = additive_data
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        CWGBoost(n_estimators=5, early_stopping_rounds=3).fit(x, y)


def test_early_stopping_keeps_models_up_to_best_validation_loss():
    rng = np.random.default_rng(3)
    x = rng.uniform(-3, 3, (60, 5))
    y = np.sin(x[:, 0]) + rng.normal(0, 0.5, 60)
    x_val = rng.uniform(-3, 3, (60, 5))
    y_val = np.sin(x_val[:, 0]) + rng.normal(0, 0.5, 60)
    rounds = 5
    model = CWGBoost(learning_rate=0.5, n_estimators=500, df=8, early_stopping_rounds=rounds)
    model.fit(x, y, eval_set=(x_val, y_val))
    losses = np.array(model.validation_loss_)
    n_best = len(model.estimators_)
    assert 0 < n_best < 500
    # The kept ensemble is the one with the lowest validation loss ...
    assert losses[n_best - 1] == losses.min()
    # ... and training stopped exactly `rounds` steps after it.
    assert len(losses) == n_best + rounds
    np.testing.assert_allclose(_mse(model.predict(x_val), y_val), losses.min())


def test_both_uses_both_learner_types(additive_data):
    x, y = additive_data
    model = CWGBoost(n_estimators=100, base_learner="both").fit(x, y)
    assert {m["type"] for m in model.estimators_} == {"pspline", "stump"}


@pytest.mark.parametrize("base_learner", LEARNERS + ["both"])
def test_constant_feature_is_ignored(base_learner, additive_data):
    x, y = additive_data
    x = x.copy()
    x[:, 0] = 1.0
    model = CWGBoost(n_estimators=20, base_learner=base_learner).fit(x, y)
    assert 0 not in {m["feature"] for m in model.estimators_}
    assert np.isfinite(model.predict(x)).all()


def test_small_n_knots(additive_data):
    x, y = additive_data
    CWGBoost(n_estimators=10, n_knots=10).fit(x, y)


@pytest.mark.filterwarnings("error")
def test_prediction_outside_training_range_is_constant(additive_data):
    x, y = additive_data
    model = CWGBoost(n_estimators=50).fit(x, y)
    pred_beyond = model.predict(x.max(axis=0, keepdims=True) + 10)
    np.testing.assert_allclose(pred_beyond, model.predict(x.max(axis=0, keepdims=True)))


def test_verbose_prints_progress(additive_data, additive_val_data, capsys):
    x, y = additive_data
    CWGBoost(n_estimators=20, verbose=10).fit(x, y, eval_set=additive_val_data)
    out = capsys.readouterr().out
    assert "step 10/20" in out and "step 20/20" in out and "val mse" in out


# --- input and parameter validation ---------------------------------------------------


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        CWGBoost().predict(np.zeros((2, 2)))


@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 0},
        {"n_estimators": 2.5},
        {"learning_rate": 0},
        {"base_learner": "tree"},
        {"df": 2},
        {"df": 100},
        {"n_knots": 1},
        {"early_stopping_rounds": 0},
    ],
)
def test_invalid_params_raise(params, additive_data):
    x, y = additive_data
    with pytest.raises(ValueError):
        CWGBoost(**params).fit(x, y)


def test_invalid_inputs_raise(additive_data):
    x, y = additive_data
    model = CWGBoost(n_estimators=5)
    with pytest.raises(ValueError, match="2D"):
        model.fit(x[:, 0], y)
    with pytest.raises(ValueError, match="samples"):
        model.fit(x, y[:-1])
    x_nan = x.copy()
    x_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        model.fit(x_nan, y)
    model.fit(x, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(x[:, :3])


def test_accepts_lists_and_column_vector_target(additive_data):
    x, y = additive_data
    model = CWGBoost(n_estimators=5).fit(x.tolist(), y[:, None])
    assert model.predict(x.tolist()).shape == (len(x),)


def test_get_set_params_and_repr():
    model = CWGBoost(n_estimators=7)
    assert model.get_params()["n_estimators"] == 7
    assert model.set_params(learning_rate=0.3) is model
    assert model.learning_rate == 0.3
    assert repr(model) == "CWGBoost(n_estimators=7, learning_rate=0.3)"
    with pytest.raises(ValueError):
        model.set_params(foo=1)
