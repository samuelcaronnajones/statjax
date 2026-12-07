from contextlib import nullcontext

import numpy as np
import pytest
import statsmodels.api as sm
import jax.numpy as jnp
from scipy.optimize import brentq
from scipy.special import digamma, expit, ndtr
from sklearn.linear_model import (
    ElasticNet as SklearnElasticNet,
    GammaRegressor,
    Lasso as SklearnLasso,
    LinearRegression,
    LogisticRegression,
    PoissonRegressor,
    Ridge as SklearnRidge,
    TweedieRegressor,
)
from statsmodels.tools.sm_exceptions import DomainWarning

from statjax import OLS, Ridge
from statjax.glm import BernoulliGLM, GammaGLM, InverseNormalGLM, NormalGLM, PoissonGLM
from statjax.glm.glm import glm_fit
from statjax.glm.links import log_link, probit_link


@pytest.fixture(scope="module", params=[True, False], ids=["intercept", "no-intercept"])
def coefficient_data(request):
    rng = np.random.default_rng(20261206)
    X = rng.normal(size=(80, 2))
    with_intercept = request.param
    design = np.column_stack((np.ones(len(X)), X)) if with_intercept else X
    eta = X @ np.array([0.45, -0.3]) + (0.3 if with_intercept else 0)
    outcomes = {
        "normal": eta + rng.normal(scale=0.5, size=len(X)),
        "bernoulli": rng.binomial(1, expit(eta)),
        "poisson": rng.poisson(np.exp(eta)),
        "gamma": rng.gamma(shape=3.0, scale=np.exp(eta) / 3.0),
        "inverse_gaussian": rng.wald(mean=np.exp(eta), scale=3.0),
    }
    return X, design, outcomes, with_intercept


@pytest.mark.parametrize("penalty", [0.0, 2.0], ids=["ols", "ridge"])
def test_linear_coefficients_match_reference_libraries(coefficient_data, penalty):
    X, design, outcomes, with_intercept = coefficient_data
    y = outcomes["normal"]
    if penalty == 0:
        model = OLS()
        sklearn_model = LinearRegression(fit_intercept=False)
        statsmodels_coefficients = sm.OLS(y, design).fit().params
    else:
        model = Ridge(penalty)
        sklearn_model = SklearnRidge(alpha=penalty, fit_intercept=False)
        # Statjax penalizes the intercept; statsmodels divides its loss by n.
        statsmodels_coefficients = sm.OLS(y, design).fit_regularized(
            alpha=penalty / len(y), L1_wt=0
        ).params

    model.fit(X, y, add_intercept=with_intercept)
    sklearn_coefficients = sklearn_model.fit(design, y).coef_
    np.testing.assert_allclose(model.beta, sklearn_coefficients, rtol=0, atol=1e-10)
    np.testing.assert_allclose(model.beta, statsmodels_coefficients, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    ("model_factory", "outcome", "sklearn_factory", "family_factory"),
    [
        pytest.param(
            NormalGLM, "normal",
            lambda: LinearRegression(fit_intercept=False),
            sm.families.Gaussian, id="normal",
        ),
        pytest.param(
            BernoulliGLM, "bernoulli",
            lambda: LogisticRegression(
                C=np.inf, fit_intercept=False, solver="newton-cholesky", max_iter=1000, tol=1e-12
            ),
            sm.families.Binomial, id="bernoulli",
        ),
        pytest.param(
            PoissonGLM, "poisson",
            lambda: PoissonRegressor(
                alpha=0, fit_intercept=False, solver="newton-cholesky", max_iter=1000, tol=1e-12
            ),
            sm.families.Poisson, id="poisson",
        ),
        pytest.param(
            lambda: GammaGLM(link=log_link), "gamma",
            lambda: GammaRegressor(
                alpha=0, fit_intercept=False, solver="newton-cholesky", max_iter=1000, tol=1e-12
            ),
            lambda: sm.families.Gamma(link=sm.families.links.Log()), id="gamma-log",
        ),
        pytest.param(
            lambda: InverseNormalGLM(link=log_link), "inverse_gaussian",
            lambda: TweedieRegressor(
                power=3, alpha=0, link="log", fit_intercept=False,
                solver="newton-cholesky", max_iter=1000, tol=1e-12,
            ),
            lambda: sm.families.InverseGaussian(link=sm.families.links.Log()), id="inverse-gaussian-log",
        ),
    ],
)
def test_glm_coefficients_match_reference_libraries(
    coefficient_data, model_factory, outcome, sklearn_factory, family_factory
):
    X, design, outcomes, with_intercept = coefficient_data
    y = outcomes[outcome]
    model = model_factory().fit(X, y, add_intercept=with_intercept)
    sklearn_coefficients = sklearn_factory().fit(design, y).coef_.reshape(-1)
    statsmodels_fit = sm.GLM(y, design, family=family_factory()).fit(maxiter=1000, tol=1e-12)
    assert bool(model.converged)
    assert statsmodels_fit.converged
    np.testing.assert_allclose(model.beta, sklearn_coefficients, rtol=0, atol=1e-5)
    np.testing.assert_allclose(model.beta, statsmodels_fit.params, rtol=0, atol=1e-5)


@pytest.mark.parametrize("with_intercept", [True, False], ids=["intercept", "no-intercept"])
def test_probit_coefficients_match_statsmodels(with_intercept):
    rng = np.random.default_rng(92)
    X = rng.normal(size=(100, 2))
    design = np.column_stack((np.ones(len(X)), X)) if with_intercept else X
    eta = X @ np.array([0.4, -0.3]) + (0.3 if with_intercept else 0)
    y = rng.binomial(1, ndtr(eta))
    model = BernoulliGLM(link=probit_link).fit(X, y, add_intercept=with_intercept)
    family = sm.families.Binomial(link=sm.families.links.Probit())
    reference = sm.GLM(y, design, family=family).fit(maxiter=1000, tol=1e-12)
    assert bool(model.converged)
    assert reference.converged
    np.testing.assert_allclose(model.beta, reference.params, rtol=0, atol=1e-5)


@pytest.mark.parametrize("family_name", ["gamma", "inverse_gaussian"])
def test_default_glm_links_match_statsmodels(family_name):
    rng = np.random.default_rng(815)
    X = rng.uniform(-0.7, 0.7, size=(100, 2))
    design = np.column_stack((np.ones(len(X)), X))
    eta = design @ np.array([1.5, 0.12, -0.15])
    if family_name == "gamma":
        y = rng.gamma(shape=40, scale=(1 / eta) / 40)
        model = GammaGLM()
        family = sm.families.Gamma()
        coefficient_scale = -1
    else:
        y = rng.wald(mean=1 / np.sqrt(eta), scale=40)
        model = InverseNormalGLM()
        family = sm.families.InverseGaussian()
        coefficient_scale = -0.5

    model.fit(X, y)
    reference = sm.GLM(y, design, family=family).fit(maxiter=1000, tol=1e-12)
    assert bool(model.converged)
    assert reference.converged
    # Statjax's default links are negative scalings of statsmodels' links.
    np.testing.assert_allclose(model.beta, coefficient_scale * reference.params, rtol=0, atol=1e-5)


@pytest.fixture(scope="module", params=[True, False], ids=["intercept", "no-intercept"])
def regularized_data(request):
    rng = np.random.default_rng(2160)
    X = rng.normal(size=(160, 4))
    X[:, 1] = 0.55 * X[:, 0] + np.sqrt(1 - 0.55**2) * X[:, 1]
    with_intercept = request.param
    design = np.column_stack((np.ones(len(X)), X)) if with_intercept else X
    signal = X @ np.array([0.8, -0.45, 0, 0]) + (0.4 if with_intercept else 0)
    mean = np.exp(0.65 * signal)
    outcomes = {
        "normal": signal + rng.normal(0, 0.35, len(X)),
        "bernoulli": rng.binomial(1, expit(1.7 * signal)),
        "poisson": rng.poisson(mean),
        "gamma": rng.gamma(shape=4, scale=mean / 4),
        "inverse_gaussian": rng.wald(mean=mean, scale=4),
    }
    return X, design, outcomes, with_intercept


@pytest.mark.parametrize("l1_ratio", [1.0, 0.4], ids=["lasso", "elastic-net"])
@pytest.mark.parametrize(
    ("outcome", "model_factory", "family_factory"),
    [
        pytest.param("normal", NormalGLM, sm.families.Gaussian, id="normal"),
        pytest.param("bernoulli", BernoulliGLM, sm.families.Binomial, id="bernoulli"),
        pytest.param("poisson", PoissonGLM, sm.families.Poisson, id="poisson"),
        pytest.param(
            "gamma", lambda **kwargs: GammaGLM(link=log_link, **kwargs),
            lambda: sm.families.Gamma(link=sm.families.links.Log()), id="gamma",
        ),
        pytest.param(
            "inverse_gaussian", lambda **kwargs: InverseNormalGLM(link=log_link, **kwargs),
            lambda: sm.families.InverseGaussian(link=sm.families.links.Log()), id="inverse-gaussian",
        ),
    ],
)
def test_regularized_glm_coefficients_match_reference_libraries(
    regularized_data, l1_ratio, outcome, model_factory, family_factory
):
    X, design, outcomes, with_intercept = regularized_data
    y = outcomes[outcome]
    lam = 8.0
    model = model_factory(lam=lam, alpha=l1_ratio).fit(X, y, add_intercept=with_intercept)
    assert bool(model.converged)
    assert model.beta_train_method == "coordinate_descent"

    dispersion = {
        "normal": lambda: float(model.aux_params[0]) ** 2,
        "bernoulli": lambda: 1.0,
        "poisson": lambda: 1.0,
        "gamma": lambda: float(model.aux_params[0]),
        "inverse_gaussian": lambda: 1 / float(model.aux_params[0]),
    }[outcome]()
    # Reference GLMs use unit dispersion and divide negative log likelihood by n.
    reference_penalty = 2 * lam * dispersion / len(y)
    reference = sm.GLM(y, design, family=family_factory()).fit_regularized(
        alpha=reference_penalty, L1_wt=l1_ratio, maxiter=10000,
        cnvrg_tol=1e-12, zero_tol=1e-12,
    )
    assert reference.converged
    np.testing.assert_allclose(model.beta, reference.params, rtol=0, atol=1e-5)

    if outcome == "normal":
        if l1_ratio == 1:
            sklearn_model = SklearnLasso(
                alpha=reference_penalty, fit_intercept=False, max_iter=50000, tol=1e-12
            )
        else:
            sklearn_model = SklearnElasticNet(
                alpha=reference_penalty, l1_ratio=l1_ratio, fit_intercept=False,
                max_iter=50000, tol=1e-12,
            )
        np.testing.assert_allclose(model.beta, sklearn_model.fit(design, y).coef_, rtol=0, atol=1e-5)
        residual_scale = np.sqrt(np.mean((y - design @ np.asarray(model.beta)) ** 2))
        np.testing.assert_allclose(model.aux_params[0], residual_scale, rtol=1e-5, atol=1e-6)
    elif outcome == "bernoulli":
        sklearn_model = LogisticRegression(
            C=1 / (len(y) * reference_penalty), l1_ratio=l1_ratio, solver="saga",
            fit_intercept=False, max_iter=50000, tol=1e-12, random_state=0,
        ).fit(design, y)
        np.testing.assert_allclose(model.beta, sklearn_model.coef_.ravel(), rtol=0, atol=1e-5)
        if l1_ratio == 1:
            assert np.any(np.asarray(model.beta)[-2:] == 0)
    elif outcome == "gamma":
        mean = np.exp(design @ np.asarray(model.beta))
        ratio = y / mean
        deviance = np.mean(ratio - np.log(ratio) - 1)
        shape = brentq(lambda value: np.log(value) - digamma(value) - deviance, 1e-8, 1e8)
        np.testing.assert_allclose(model.aux_params[0], 1 / shape, rtol=1e-6, atol=1e-8)
    elif outcome == "inverse_gaussian":
        mean = np.exp(design @ np.asarray(model.beta))
        concentration = len(y) / np.sum((y - mean) ** 2 / (mean**2 * y))
        np.testing.assert_allclose(model.aux_params[0], concentration, rtol=1e-6, atol=1e-6)

    beta = np.asarray(model.beta)
    penalty = 2 * lam * l1_ratio * np.abs(beta).sum() + lam * (1 - l1_ratio) * np.square(beta).sum()
    np.testing.assert_allclose(
        model.train_losses[int(model.beta_train_iterations)], model.nll + penalty, rtol=0, atol=1e-8
    )
    history = np.asarray(model.train_losses[: int(model.beta_train_iterations) + 1])
    assert np.all(np.diff(history) <= 1e-10)
    if model.aux_params:
        np.testing.assert_allclose(model.nll_penalized, model.nll + penalty, rtol=0, atol=1e-8)


@pytest.mark.parametrize("family_name", ["gamma", "inverse_gaussian"])
def test_regularized_default_links_match_statsmodels(family_name):
    rng = np.random.default_rng(815)
    X = rng.uniform(-0.7, 0.7, size=(100, 2))
    design = np.column_stack((np.ones(len(X)), X))
    eta = design @ np.array([1.5, 0.12, -0.15])
    lam, l1_ratio = 5.0, 0.4
    if family_name == "gamma":
        y = rng.gamma(shape=40, scale=(1 / eta) / 40)
        model = GammaGLM(lam=lam, alpha=l1_ratio).fit(X, y)
        family = sm.families.Gamma()
        dispersion = float(model.aux_params[0])
        coefficient_scale = -1.0
    else:
        y = rng.wald(mean=1 / np.sqrt(eta), scale=40)
        model = InverseNormalGLM(lam=lam, alpha=l1_ratio).fit(X, y)
        family = sm.families.InverseGaussian()
        dispersion = 1 / float(model.aux_params[0])
        coefficient_scale = -0.5

    assert bool(model.converged)
    # The different link scaling transforms L1 and L2 weights differently.
    l1 = 2 * lam * l1_ratio * abs(coefficient_scale) * dispersion / len(y)
    l2 = 2 * lam * (1 - l1_ratio) * coefficient_scale**2 * dispersion / len(y)
    warning = pytest.warns(DomainWarning) if family_name == "gamma" else nullcontext()
    with warning:
        reference_model = sm.GLM(y, design, family=family)
        start = reference_model.fit(maxiter=1000, tol=1e-12).params
        reference = reference_model.fit_regularized(
            alpha=l1 + l2, L1_wt=l1 / (l1 + l2), start_params=start,
            maxiter=10000, cnvrg_tol=1e-12, zero_tol=1e-12,
        )
    assert reference.converged
    np.testing.assert_allclose(model.beta, coefficient_scale * reference.params, rtol=0, atol=1e-5)


def test_regularized_probit_matches_statsmodels(regularized_data):
    X, design, outcomes, with_intercept = regularized_data
    y = outcomes["bernoulli"]
    lam, l1_ratio = 5.0, 0.4
    model = BernoulliGLM(lam=lam, alpha=l1_ratio, link=probit_link).fit(
        X, y, add_intercept=with_intercept
    )
    family = sm.families.Binomial(link=sm.families.links.Probit())
    reference = sm.GLM(y, design, family=family).fit_regularized(
        alpha=2 * lam / len(y), L1_wt=l1_ratio, maxiter=10000,
        cnvrg_tol=1e-12, zero_tol=1e-12,
    )
    assert bool(model.converged)
    assert reference.converged
    np.testing.assert_allclose(model.beta, reference.params, rtol=0, atol=1e-5)


def test_regularized_logistic_matches_sklearn_with_more_features_than_observations():
    rng = np.random.default_rng(815)
    X = rng.normal(size=(45, 70))
    y = rng.binomial(1, expit(X[:, 0] - 0.8 * X[:, 1]))
    lam, l1_ratio = 2.0, 0.6
    model = BernoulliGLM(lam=lam, alpha=l1_ratio).fit(X, y, add_intercept=False)
    reference = LogisticRegression(
        C=1 / (2 * lam), l1_ratio=l1_ratio, solver="saga", fit_intercept=False,
        max_iter=100000, tol=1e-12, random_state=0,
    ).fit(X, y)
    assert bool(model.converged)
    np.testing.assert_allclose(model.beta, reference.coef_.ravel(), rtol=0, atol=1e-5)


def test_lasso_handles_zero_columns_and_complete_shrinkage():
    rng = np.random.default_rng(401)
    feature = rng.normal(size=80)
    X = np.column_stack((feature, np.zeros(len(feature))))
    y = rng.binomial(1, expit(1.2 * feature))
    sparse = BernoulliGLM(lam=4, alpha=1).fit(X, y)
    assert bool(sparse.converged)
    assert sparse.beta[-1] == 0
    all_zero = BernoulliGLM(lam=1000, alpha=1).fit(X, y)
    assert bool(all_zero.converged)
    np.testing.assert_array_equal(all_zero.beta, np.zeros(3))


def test_normal_lasso_handles_a_singular_initializer():
    rng = np.random.default_rng(401)
    feature = rng.normal(size=100)
    X = np.column_stack((feature, np.zeros(len(feature))))
    y = 0.7 + 1.1 * feature + rng.normal(0, 0.4, len(feature))
    design = np.column_stack((np.ones(len(X)), X))
    lam = 5.0
    model = NormalGLM(lam=lam, alpha=1).fit(X, y)
    reference = SklearnLasso(
        alpha=2 * lam * float(model.aux_params[0]) ** 2 / len(y),
        fit_intercept=False, max_iter=10000, tol=1e-12,
    ).fit(design, y)
    assert bool(model.converged)
    assert model.beta[-1] == 0
    np.testing.assert_allclose(model.beta, reference.coef_, rtol=0, atol=1e-5)


def test_regularized_gamma_handles_singular_design_with_invalid_zero_start():
    rng = np.random.default_rng(815)
    feature = rng.uniform(-0.7, 0.7, size=100)
    X = np.column_stack((feature, np.zeros(len(feature))))
    y = rng.gamma(shape=40, scale=(1 / (1.5 + 0.12 * feature)) / 40)
    lam, l1_ratio = 5.0, 0.4
    model = GammaGLM(lam=lam, alpha=l1_ratio).fit(X, y)
    design = np.column_stack((np.ones(len(X)), feature))
    with pytest.warns(DomainWarning):
        reference_model = sm.GLM(y, design, family=sm.families.Gamma())
        start = reference_model.fit(maxiter=1000, tol=1e-12).params
        reference = reference_model.fit_regularized(
            alpha=2 * lam * float(model.aux_params[0]) / len(y), L1_wt=l1_ratio,
            start_params=start, maxiter=10000, cnvrg_tol=1e-12, zero_tol=1e-12,
        )
    assert bool(model.converged)
    assert reference.converged
    assert model.beta[-1] == 0
    np.testing.assert_allclose(model.beta[:2], -reference.params, rtol=0, atol=1e-5)


def test_normal_lasso_handles_constant_response_without_intercept():
    rng = np.random.default_rng(59)
    X = rng.uniform(0.2, 2.0, size=(60, 1))
    y = np.ones(len(X))
    lam = 3.0
    model = NormalGLM(lam=lam, alpha=1).fit(X, y, add_intercept=False)
    reference = SklearnLasso(
        alpha=2 * lam * float(model.aux_params[0]) ** 2 / len(y),
        fit_intercept=False, max_iter=10000, tol=1e-12,
    ).fit(X, y)
    assert bool(model.converged)
    assert np.isfinite(float(model.nll))
    np.testing.assert_allclose(model.beta, reference.coef_, rtol=0, atol=1e-5)


@pytest.mark.parametrize(("lam", "alpha"), [(1, -0.1), (1, 1.1), (-1, 0.5), (np.inf, 0.5)])
def test_invalid_elastic_net_penalties_raise(lam, alpha):
    X = np.arange(4.0).reshape(-1, 1)
    y = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError, match="Elastic-net regularization requires"):
        BernoulliGLM(lam=lam, alpha=alpha).fit(X, y)


def test_regularized_glm_reports_iteration_limit():
    model = BernoulliGLM(lam=2, alpha=0.5)
    X = jnp.array([[1.0, -2.0], [1.0, -1.0], [1.0, 0.5], [1.0, 2.0]])
    y = jnp.array([0.0, 0.0, 1.0, 1.0])
    result = glm_fit(
        X, y, model.link, model.inverse_link, model.error_distribution, (),
        lam=model.lam, alpha=model.alpha, initializer=model.initializer, epochs=1,
    )
    assert not bool(result["converged"])


def test_ridge_only_glm_preserves_existing_irls_scaling(regularized_data):
    X, design, outcomes, with_intercept = regularized_data
    y = outcomes["normal"]
    lam = 0.2
    model = NormalGLM(lam=lam, alpha=0).fit(X, y, add_intercept=with_intercept)
    penalty = len(y) * lam * np.std(y) ** 2
    reference = SklearnRidge(alpha=penalty, fit_intercept=False).fit(design, y)
    assert model.beta_train_method == "irls"
    np.testing.assert_allclose(model.beta, reference.coef_, rtol=0, atol=1e-10)


def test_zero_lasso_penalty_uses_unpenalized_irls(regularized_data):
    X, design, outcomes, with_intercept = regularized_data
    y = outcomes["bernoulli"]
    model = BernoulliGLM(lam=0, alpha=1).fit(X, y, add_intercept=with_intercept)
    reference = sm.GLM(y, design, family=sm.families.Binomial()).fit(maxiter=1000, tol=1e-12)
    assert model.beta_train_method == "irls"
    np.testing.assert_allclose(model.beta, reference.params, rtol=0, atol=1e-5)
