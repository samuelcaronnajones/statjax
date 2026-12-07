"""Tests for causal estimators, focusing on edge cases and error handling."""

import pytest
import jax.numpy as jnp
import pandas as pd
import numpy as np
from econml.dr import DRLearner
from econml.metalearners import TLearner
from scipy.special import expit
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from statjax.causal import DREstimator, ExperimentalEstimator, PropensityScoreEstimator, RegressionEstimator
from statjax import OLS
from statjax.glm import BernoulliGLM


class MockPropensityModel:
    """Mock propensity model that returns fixed propensities."""

    def __init__(self, propensities):
        self.propensities = propensities
        self.X_shape = None

    def fit(self, X, D):
        self.X_shape = X.shape
        return self

    def predict(self, X):
        return jnp.asarray(self.propensities)


class TestPropensityScoreEstimatorEdgeCases:
    """Test PropensityScoreEstimator error handling for extreme propensities."""

    def test_extreme_propensity_zero_raises(self):
        """Should raise ValueError when propensity model outputs 0."""
        np.random.seed(42)
        n = 50
        X = pd.DataFrame(np.random.randn(n, 3), columns=['x1', 'x2', 'x3'])
        D = pd.DataFrame(np.random.binomial(1, 0.5, n), columns=['d'])
        y = pd.DataFrame(np.random.randn(n), columns=['y'])

        estimator = PropensityScoreEstimator(delta=0.1)
        # Replace propensity model with mock that outputs 0
        propensities = jnp.asarray([0.0] + [0.5] * (n - 1))
        estimator.propensity_model = MockPropensityModel(propensities)

        with pytest.raises(ValueError, match="Propensity scores contain 0 or 1"):
            estimator.fit(D, X, y)

    def test_extreme_propensity_one_raises(self):
        """Should raise ValueError when propensity model outputs 1."""
        np.random.seed(42)
        n = 50
        X = pd.DataFrame(np.random.randn(n, 3), columns=['x1', 'x2', 'x3'])
        D = pd.DataFrame(np.random.binomial(1, 0.5, n), columns=['d'])
        y = pd.DataFrame(np.random.randn(n), columns=['y'])

        estimator = PropensityScoreEstimator(delta=0.1)
        # Replace propensity model with mock that outputs 1
        propensities = jnp.asarray([1.0] + [0.5] * (n - 1))
        estimator.propensity_model = MockPropensityModel(propensities)

        with pytest.raises(ValueError, match="Propensity scores contain 0 or 1"):
            estimator.fit(D, X, y)

    def test_error_message_suggests_solutions(self):
        """Error message should suggest increasing delta or changing model."""
        np.random.seed(42)
        n = 50
        X = pd.DataFrame(np.random.randn(n, 3), columns=['x1', 'x2', 'x3'])
        D = pd.DataFrame(np.random.binomial(1, 0.5, n), columns=['d'])
        y = pd.DataFrame(np.random.randn(n), columns=['y'])

        estimator = PropensityScoreEstimator(delta=0.05)
        propensities = jnp.asarray([0.0] + [0.5] * (n - 1))
        estimator.propensity_model = MockPropensityModel(propensities)

        with pytest.raises(ValueError) as exc_info:
            estimator.fit(D, X, y)

        error_msg = str(exc_info.value)
        assert "delta" in error_msg.lower()
        assert "0.05" in error_msg  # should mention current delta
        assert "propensity model" in error_msg.lower()

    def test_valid_propensities_work(self):
        """Should succeed with valid propensities in (0, 1)."""
        np.random.seed(42)
        n = 50
        X = pd.DataFrame(np.random.randn(n, 3), columns=['x1', 'x2', 'x3'])
        D = pd.DataFrame(np.random.binomial(1, 0.5, n), columns=['d'])
        y = pd.DataFrame(np.random.randn(n), columns=['y'])

        estimator = PropensityScoreEstimator(delta=0.1)
        # All propensities in (0, 1)
        propensities = jnp.asarray(np.linspace(0.2, 0.8, n))
        estimator.propensity_model = MockPropensityModel(propensities)

        result = estimator.fit(D, X, y)
        assert jnp.isfinite(result.ate)
        assert result.expectation[0] is not None
        assert result.expectation[1] is not None


class TestDREstimatorEdgeCases:
    """Test DREstimator error handling for extreme propensities."""

    def test_extreme_propensity_zero_raises(self):
        """Should raise ValueError when propensity model outputs 0."""
        np.random.seed(42)
        n = 50
        X = pd.DataFrame(np.random.randn(n, 3), columns=['x1', 'x2', 'x3'])
        D = pd.DataFrame(np.random.binomial(1, 0.5, n), columns=['d'])
        Y = pd.DataFrame(np.random.randn(n), columns=['y'])

        estimator = DREstimator(delta=0.1)
        propensities = jnp.asarray([0.0] + [0.5] * (n - 1))
        estimator.propensity_model = MockPropensityModel(propensities)

        with pytest.raises(ValueError, match="Propensity scores contain 0 or 1"):
            estimator.fit(D, X, Y)

    def test_extreme_propensity_one_raises(self):
        """Should raise ValueError when propensity model outputs 1."""
        np.random.seed(42)
        n = 50
        X = pd.DataFrame(np.random.randn(n, 3), columns=['x1', 'x2', 'x3'])
        D = pd.DataFrame(np.random.binomial(1, 0.5, n), columns=['d'])
        Y = pd.DataFrame(np.random.randn(n), columns=['y'])

        estimator = DREstimator(delta=0.1)
        propensities = jnp.asarray([1.0] + [0.5] * (n - 1))
        estimator.propensity_model = MockPropensityModel(propensities)

        with pytest.raises(ValueError, match="Propensity scores contain 0 or 1"):
            estimator.fit(D, X, Y)

    def test_valid_propensities_work(self):
        """Should succeed with valid propensities in (0, 1)."""
        np.random.seed(42)
        n = 50
        X = pd.DataFrame(np.random.randn(n, 3), columns=['x1', 'x2', 'x3'])
        D = pd.DataFrame(np.random.binomial(1, 0.5, n), columns=['d'])
        Y = pd.DataFrame(np.random.randn(n), columns=['y'])

        estimator = DREstimator(delta=0.1)
        propensities = jnp.asarray(np.linspace(0.2, 0.8, n))
        estimator.propensity_model = MockPropensityModel(propensities)

        result = estimator.fit(D, X, Y)
        assert jnp.isfinite(result.ate)
        assert result.propensities is not None


@pytest.fixture(scope="module")
def causal_reference_data():
    rng = np.random.default_rng(815)
    X = rng.uniform(-2, 2, size=(240, 1))
    treatment = rng.binomial(1, expit(-0.15 + 1.2 * X.ravel()))
    outcome = (
        1 + 0.7 * X.ravel() + (1.4 + 0.25 * X.ravel()) * treatment
        + rng.normal(0, 0.35, len(treatment))
    )
    return X, treatment, outcome


def test_experimental_ate_matches_econml():
    rng = np.random.default_rng(816)
    # Randomize within matched pairs so the sample ATE is known exactly.
    X = np.repeat(rng.uniform(-2, 2, size=(120, 1)), 2, axis=0)
    first_treated = rng.binomial(1, 0.5, len(X) // 2)
    treatment = np.column_stack((first_treated, 1 - first_treated)).ravel()
    treatment_effect = 1.4 + 0.25 * X.ravel()
    baseline = 1 + 0.7 * X.ravel() + np.repeat(rng.normal(0, 0.35, len(X) // 2), 2)
    outcome = baseline + treatment_effect * treatment
    model = ExperimentalEstimator().fit(treatment, outcome)
    reference = TLearner(models=DummyRegressor(strategy="mean"))
    reference.fit(outcome, treatment, X=X)
    np.testing.assert_allclose(model.ate, reference.ate(X), rtol=0, atol=1e-10)
    np.testing.assert_allclose(model.ate, treatment_effect.mean(), rtol=0, atol=1e-10)


def test_regression_ate_and_coefficients_match_econml(causal_reference_data):
    X, treatment, outcome = causal_reference_data
    model = RegressionEstimator(model=OLS()).fit(treatment, X, outcome)
    reference = TLearner(models=LinearRegression())
    reference.fit(outcome, treatment, X=X)
    for fitted, benchmark in zip((model.model0, model.model1), reference.models):
        np.testing.assert_allclose(
            fitted.beta, np.r_[benchmark.intercept_, benchmark.coef_], rtol=0, atol=1e-10
        )
    np.testing.assert_allclose(model.Y1 - model.Y0, reference.effect(X), rtol=0, atol=1e-10)
    np.testing.assert_allclose(model.ate, reference.ate(X), rtol=0, atol=1e-10)


@pytest.mark.parametrize("method", ["ipw", "doubly-robust"])
@pytest.mark.parametrize("delta", [0.0, 0.25], ids=["untrimmed", "trimmed"])
def test_weighted_ates_match_econml(causal_reference_data, method, delta):
    X, treatment, outcome = causal_reference_data
    if method == "ipw":
        model = PropensityScoreEstimator(propensity_model=BernoulliGLM(), delta=delta)
        outcome_model = DummyRegressor(strategy="constant", constant=0)
    else:
        model = DREstimator(propensity_model=BernoulliGLM(), outcome_model=OLS(), delta=delta)
        outcome_model = make_pipeline(
            PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
            LinearRegression(),
        )
    model.fit(treatment, X, outcome)

    # A zero outcome model yields IPW; cv=1 matches statjax's in-sample fits.
    reference = DRLearner(
        model_propensity=LogisticRegression(
            C=np.inf, solver="newton-cholesky", max_iter=1000, tol=1e-12
        ),
        model_regression=outcome_model,
        cv=1,
        trimming_threshold=delta if delta else None,
    )
    reference.fit(outcome, treatment, W=X, inference=None)
    propensity = np.asarray(model.propensities)
    reference_propensity = reference.models_propensity[0][0].predict_proba(X)[:, 1]
    np.testing.assert_allclose(propensity, reference_propensity, rtol=0, atol=1e-6)
    assert np.all((propensity > 1e-6) & (propensity < 1 - 1e-6))
    if delta:
        retained = (propensity > delta) & (propensity < 1 - delta)
        reference_retained = (reference_propensity >= delta) & (reference_propensity <= 1 - delta)
        assert 0 < retained.sum() < len(retained)
        np.testing.assert_array_equal(retained, reference_retained)
    np.testing.assert_allclose(model.ate, reference.ate(), rtol=0, atol=1e-6)
