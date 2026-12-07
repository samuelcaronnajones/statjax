import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from statjax import OLS
from statjax.causal import (
    CausalEstimator,
    DREstimator,
    ExperimentalEstimator,
    PropensityScoreEstimator,
    RegressionEstimator,
    check_overlap,
    expermental_ate,
    group_mean,
)
from statjax.core import calculate_adjusted_r2, ols_cov
from statjax.metrics import (
    brier_score,
    classification_accuracy,
    f1_score,
    log_cross_entropy,
    mae,
    precision,
    predict_label,
    recall,
)
from statjax.nn import FlexibleMLP, NNRegression
from statjax.util import (
    add_intercept,
    bootstrap,
    ci,
    l1,
    l2,
    mundlak,
    one_hot,
    parse_input,
    process_input,
    residualize,
    validate_array_input,
)


def test_array_utilities_and_input_conversion():
    values = jnp.array([1.0, 2.0, 3.0])
    with pytest.warns(UserWarning, match="reshaping"):
        np.testing.assert_array_equal(add_intercept(values), [[1, 1], [1, 2], [1, 3]])
    np.testing.assert_array_equal(one_hot(jnp.array([2, 1, 2])), [[0, 1], [1, 0], [0, 1]])
    encoded, mapping = one_hot(np.array(["b", "a", "b"]), return_map=True)
    np.testing.assert_array_equal(encoded, [[0, 1], [1, 0], [0, 1]])
    assert mapping == {"a": 0, "b": 1}
    np.testing.assert_array_equal(parse_input(values, None), [[1], [2], [3]])
    frame = pd.DataFrame({"x": [1.0, 2.0]})
    np.testing.assert_array_equal(parse_input(["x"], frame), [[1], [2]])
    with pytest.warns(UserWarning, match="converting"):
        np.testing.assert_array_equal(parse_input([1, 2], None), [[1], [2]])
    with pytest.warns(UserWarning):
        np.testing.assert_array_equal(validate_array_input(np.array([2, 3])), [[2], [3]])
    assert float(l1(jnp.array([-2.0, 3.0]))) == 5.0
    assert float(l2(jnp.array([-2.0, 3.0]))) == 13.0


def test_bootstrap_methods_and_confidence_interval():
    data = jnp.array([1.0, 2.0, 3.0, 4.0])
    key = jax.random.PRNGKey(5)
    statistic = lambda x: jnp.mean(x)
    linear = bootstrap(statistic, B=8, rng=key, method="linear", x=data)
    vectorized = bootstrap(statistic, B=8, rng=key, method="vmap", x=data)
    np.testing.assert_allclose(linear, vectorized)
    np.testing.assert_allclose(ci(linear, alpha=0.1), np.percentile(linear, [5, 95]))
    with pytest.raises(NotImplementedError, match="Method must be"):
        bootstrap(statistic, B=2, method="unknown", x=data)


def test_residualize_and_mundlak_remove_group_means():
    class LeastSquares:
        def fit_predict(self, X, y):
            return X @ jnp.linalg.pinv(X) @ y

    target = jnp.array([[1.0], [3.0], [5.0], [7.0]])
    control = jnp.ones((4, 1))
    np.testing.assert_allclose(residualize(control, target, LeastSquares()).ravel(), [-3, -1, 1, 3])
    standardized = residualize(control, target, LeastSquares(), standardize=True)
    np.testing.assert_allclose(jnp.mean(standardized), 0.0, atol=1e-8)
    np.testing.assert_allclose(jnp.std(standardized), 1.0)
    np.testing.assert_allclose(mundlak(target, np.array(["a", "a", "b", "b"])).ravel(), [-1, 1, -1, 1])


def test_process_input_handles_series_and_rejects_mismatched_model_matrix():
    first = process_input(pd.Series([1.0, 2.0], name="first feature"), "x")
    assert list(first.columns) == ["first_feature"]
    same = process_input(first, "x", enforced_spec=first.model_spec)
    np.testing.assert_array_equal(same.values, first.values)
    other = process_input(pd.DataFrame({"other": [1.0, 2.0]}), "x")
    with pytest.raises(ValueError, match="different model spec"):
        process_input(other, "x", enforced_spec=first.model_spec)


def test_binary_metrics_match_manual_values():
    y = jnp.array([1.0, 0.0, 1.0, 0.0])
    probabilities = jnp.array([0.9, 0.7, 0.2, 0.1])
    np.testing.assert_array_equal(predict_label(probabilities), [True, True, False, False])
    assert float(classification_accuracy(y, probabilities)) == 0.5
    assert float(precision(y, probabilities)) == 0.5
    assert float(recall(y, probabilities)) == 0.5
    assert float(f1_score(y, probabilities)) == 0.5
    np.testing.assert_allclose(brier_score(y, probabilities), np.mean((np.asarray(probabilities) - y) ** 2))
    expected_loss = -np.mean(np.asarray(y) * np.log(np.asarray(probabilities) + 1e-7) + (1 - np.asarray(y)) * np.log(1 - np.asarray(probabilities) + 1e-7))
    np.testing.assert_allclose(log_cross_entropy(y, probabilities), expected_loss)
    np.testing.assert_allclose(mae(y, probabilities), np.mean(np.abs(np.asarray(y) - probabilities)))


def test_ols_robust_and_clustered_covariances_match_matrix_formulas():
    X = np.arange(8.0).reshape(-1, 1)
    y = np.array([1.0, 2.1, 2.6, 4.1, 4.5, 5.8, 6.4, 7.3])
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    robust = OLS(covariance_type="robust").fit(X, y)
    clustered = OLS(covariance_type="clustered").fit(X, y, G=groups)
    design = np.asarray(robust.X.values)
    residual = np.asarray(robust.resid)
    bread = np.linalg.pinv(design.T @ design)
    leverage = np.diag(design @ bread @ design.T)
    expected_robust = bread @ (design.T * (residual**2 / (1 - leverage) ** 2)) @ design @ bread
    np.testing.assert_allclose(robust.cov, expected_robust, rtol=1e-8)

    cluster_meat = np.zeros_like(bread)
    for group in np.unique(groups):
        score = design[groups == group].T @ residual[groups == group]
        cluster_meat += np.outer(score, score)
    correction = (len(y) - 1) / (len(y) - design.shape[1]) * len(np.unique(groups)) / (len(np.unique(groups)) - 1)
    np.testing.assert_allclose(clustered.cov, correction * bread @ cluster_meat @ bread, rtol=1e-8)
    expected_ols = np.linalg.inv(design.T @ design) * (residual @ residual) / (len(y) - design.shape[1])
    np.testing.assert_allclose(ols_cov(robust), expected_ols)
    expected_r2 = 1 - residual @ residual / np.sum((y - y.mean()) ** 2)
    assert robust.score(X, y) == pytest.approx(expected_r2)
    assert calculate_adjusted_r2(0.75, 8, 1) == pytest.approx(1 - 0.25 * 7 / 6)
    assert robust.set_params(example_option=3).get_params()["example_option"] == 3


class FixedPropensity:
    def __init__(self, values):
        self.values = jnp.asarray(values)

    def fit(self, X, y):
        return self

    def predict(self, X):
        return self.values


class NonfiniteOutcome:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return jnp.full((len(X),), jnp.nan)


def test_causal_estimators_and_overlap_on_known_data():
    D = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    X = np.tile(np.arange(4.0), 2).reshape(-1, 1)
    y = 1 + 2 * X.ravel() + 3 * D
    np.testing.assert_array_equal(check_overlap(D, X), np.ones(8, dtype=bool))
    assert float(group_mean(jnp.asarray(D), jnp.asarray(y), 1)) == pytest.approx(7)
    assert float(expermental_ate(jnp.asarray(D), jnp.asarray(y))) == pytest.approx(3)
    experiment = ExperimentalEstimator().fit(D, y)
    np.testing.assert_allclose(experiment.base.cef(jnp.array([0, 1])), [4, 7])
    assert float(experiment.ate) == pytest.approx(3)
    regression = RegressionEstimator().fit(D, X, y)
    assert float(regression.ate) == pytest.approx(3)
    base = CausalEstimator()
    assert base.fit() is None and base.ate() is None and base.cef() is None


def test_causal_estimators_report_empty_or_nonfinite_results():
    D = np.array([0, 1, 0, 1])
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    for estimator in (PropensityScoreEstimator, DREstimator):
        model = estimator(propensity_model=FixedPropensity([0.1] * 4), delta=0.2)
        with pytest.raises(ValueError, match="No samples retained"):
            model.fit(D, X, y)
    propensity = PropensityScoreEstimator(propensity_model=FixedPropensity([np.nan, 0.5, 0.5, 0.5]))
    with pytest.raises(ValueError, match="NaN or Inf"):
        propensity.fit(D, X, y)
    doubly_robust = DREstimator(
        propensity_model=FixedPropensity([0.5] * 4),
        outcome_model=NonfiniteOutcome(),
    )
    with pytest.raises(ValueError, match="NaN or Inf"):
        doubly_robust.fit(D, X, y)


def test_neural_network_fit_and_prediction(monkeypatch):
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 0.5, 1.0, 1.5])
    network = NNRegression(hidden_layers=(4,), x_transform="")
    network.fit(X, y, epochs=4)
    predictions = np.asarray(network.predict(X))
    assert predictions.shape == (4,)
    assert np.isfinite(predictions).all()

    mlp = FlexibleMLP(features=(3, 1), output_activation=jax.nn.sigmoid)
    params = mlp.init(jax.random.PRNGKey(0), jnp.ones((2, 2)))
    output = mlp.apply(params, jnp.ones((2, 2)))
    assert output.shape == (2,)
    assert bool(jnp.all((output > 0) & (output < 1)))

    class UnexpectedSpec:
        model_spec = "unexpected"

    monkeypatch.setattr("statjax.nn.process_input", lambda *args, **kwargs: UnexpectedSpec())
    with pytest.raises(ValueError, match="different features"):
        network.predict(X)
