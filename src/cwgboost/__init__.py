"""Component-wise gradient boosting for additive models with P-spline base learners."""

from .boosting import CWGBoost, NotFittedError
from .psplines import PSpline

__version__ = "0.1.0"

__all__ = ["CWGBoost", "NotFittedError", "PSpline", "__version__"]
