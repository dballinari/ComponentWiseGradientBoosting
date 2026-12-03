# Changelog

## 0.1.0 (unreleased)

First release on PyPI.

- `CWGBoost` estimator with a scikit-learn compatible interface (`fit`, `predict`, `score`,
  `get_params`, `set_params`); works with `clone`, pipelines, `cross_val_score` and
  `GridSearchCV`.
- Base learners: P-splines with a fixed degrees-of-freedom budget per feature, regression
  stumps, or both competing in every step (`base_learner="pspline" | "stump" | "both"`).
- Early stopping on a validation set (`early_stopping_rounds`, `fit(..., eval_set=...)`).
- `predict_components` for the estimated effect of each feature and `feature_importance`.
- Fast fitting: penalised smoothers are computed once per feature and all features are
  fitted together in each step; stumps use a vectorised cumulative-sum split search.
