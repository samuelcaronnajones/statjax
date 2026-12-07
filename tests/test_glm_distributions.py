from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logit, ndtri
from tensorflow_probability.substrates.jax import distributions as tfd

from statjax.glm import BayesGLM, GLM, GammaGLM, InverseNormalGLM, PoissonGLM
from statjax.glm.bayes import BayesGLM_pass, BayesGLM_score, _bayes_log_prob
from statjax.glm.glm import glm_J, glm_pass, glm_pseudo_r2
from statjax.glm.links import (
    identity_link,
    inverse_link,
    inverse_squared_link,
    log_link,
    logit_link,
    probit_link,
    resolve_inverse_link,
)
from statjax.probability import GammaNEF


@pytest.mark.parametrize(
    ("link", "value"),
    [
        (identity_link, 0.4),
        (log_link, 0.4),
        (logit_link, 0.4),
        (probit_link, 0.4),
        (inverse_link, 1.5),
        (inverse_squared_link, 1.5),
    ],
)
def test_builtin_link_inverses_and_gradients(link, value):
    inverse = resolve_inverse_link(link)
    forward = link(jnp.array(value))
    np.testing.assert_allclose(inverse(forward), value, rtol=1e-8)
    np.testing.assert_allclose(jax.jit(inverse)(forward), value, rtol=1e-8)
    np.testing.assert_allclose(jax.grad(lambda x: inverse(link(x)))(value), 1.0, rtol=1e-8)
    np.testing.assert_allclose(jax.vmap(inverse)(jnp.array([forward, forward])), [value, value])


def test_clipped_links_preserve_endpoint_behavior():
    endpoints = jnp.array([0.0, 1.0])
    clipped = np.array([1e-8, 1 - 1e-8])
    np.testing.assert_allclose(logit_link(endpoints), logit(clipped), rtol=1e-8)
    np.testing.assert_allclose(probit_link(endpoints), ndtri(clipped), rtol=1e-8)
    np.testing.assert_allclose(resolve_inverse_link(logit_link)(logit_link(endpoints)), clipped)
    np.testing.assert_allclose(resolve_inverse_link(probit_link)(probit_link(endpoints)), clipped)
    np.testing.assert_allclose(jax.vmap(jax.grad(logit_link))(endpoints), [0.0, 0.0])


def test_custom_inverse_inference_and_explicit_fallback():
    root = lambda mu: mu**0.5
    model = GLM(root, tfd.Poisson)
    np.testing.assert_allclose(jax.jit(model.inverse_link)(jnp.array(2.0)), 4.0)

    unsupported = GLM(jnp.abs, tfd.Poisson)
    with pytest.raises(NotImplementedError, match="provide inverse_link"):
        unsupported.inverse_link(jnp.array(1.0))

    explicit = lambda eta: eta * 3
    model = GLM(jnp.abs, tfd.Normal, (1.0,), inverse_link=explicit)
    X = jnp.array([[1.0], [2.0]])
    np.testing.assert_allclose(glm_J(X, model.link, tfd.Normal, jnp.array([0.2]), (1.0,), model.inverse_link), [[45.0]])

    X = np.arange(6.0).reshape(-1, 1)
    y = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 4.0])
    fitted = PoissonGLM(link=jnp.abs, inverse_link=identity_link).fit(X, y)
    np.testing.assert_allclose(fitted.predict(X), fitted.X.values @ fitted.beta)
    assert np.isfinite(np.asarray(fitted.cov)).all()

    with pytest.raises(TypeError, match="link must be callable"):
        resolve_inverse_link(None)
    with pytest.raises(TypeError, match="inverse_link must be callable"):
        resolve_inverse_link(identity_link, 1)


def test_glm_sampling_shape_and_reproducibility():
    X = jnp.array([[1.0], [2.0], [3.0]])
    beta = jnp.array([0.5])
    key = jax.random.PRNGKey(42)
    actual = glm_pass((1.0,), tfd.Normal, identity_link, X, beta, key)
    assert actual.shape == (3,)
    assert np.isfinite(np.asarray(actual)).all()
    np.testing.assert_array_equal(actual, glm_pass((1.0,), tfd.Normal, identity_link, X, beta, key))
    assert not np.array_equal(
        actual, glm_pass((1.0,), tfd.Normal, identity_link, X, beta, jax.random.PRNGKey(43))
    )


@pytest.mark.parametrize("event_prior", [False, True])
def test_bayesian_log_density_and_gradient_match_normal_reference(event_prior):
    X = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    y = jnp.array([0.4, 1.3, 1.8])
    beta = jnp.array([0.5, 0.6])
    prior_scale = jnp.array([2.0, 3.0])
    prior = tfd.Normal(jnp.zeros(2), prior_scale)
    if event_prior:
        prior = tfd.Independent(prior, reinterpreted_batch_ndims=1)
    scale = 1.2
    log_prob = lambda b: _bayes_log_prob(X, y, b, (scale,), prior, tfd.Normal, identity_link)

    residual = np.asarray(y - X @ beta)
    expected = -0.5 * np.sum(
        (np.asarray(beta) / np.asarray(prior_scale)) ** 2 + np.log(2 * np.pi * np.asarray(prior_scale) ** 2)
    ) - 0.5 * np.sum((residual / scale) ** 2 + np.log(2 * np.pi * scale**2))
    expected_grad = -np.asarray(beta / prior_scale**2) + np.asarray(X).T @ residual / scale**2
    np.testing.assert_allclose(jax.jit(log_prob)(beta), expected, rtol=1e-8)
    np.testing.assert_allclose(jax.grad(log_prob)(beta), expected_grad, rtol=1e-8)

    model = SimpleNamespace(beta=beta, aux_params=(scale,), prior=prior, error_distribution=tfd.Normal, inverse_link=identity_link)
    np.testing.assert_allclose(BayesGLM_score(model, X, y), -expected, rtol=1e-8)


def test_bayesian_sampling_shape_and_reproducibility():
    prior = tfd.Normal(jnp.zeros(2), 1.0)
    key = jax.random.PRNGKey(7)
    actual = BayesGLM_pass((1.0,), tfd.Normal, prior, identity_link, (3, 2), key)
    assert actual.shape == (3,)
    assert np.isfinite(np.asarray(actual)).all()
    np.testing.assert_array_equal(
        actual, BayesGLM_pass((1.0,), tfd.Normal, prior, identity_link, (3, 2), key)
    )
    assert not np.array_equal(
        actual, BayesGLM_pass((1.0,), tfd.Normal, prior, identity_link, (3, 2), jax.random.PRNGKey(8))
    )


def test_bayesian_glm_runs_blackjax():
    X = np.array([[1.0, -1.0], [1.0, -0.5], [1.0, 0.0], [1.0, 0.5], [1.0, 1.0]])
    y = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
    prior = tfd.Normal(jnp.zeros(2), 2.0)
    shifted_log = lambda mu: jnp.log(mu / 2)
    inverse = lambda eta: 2 * jnp.exp(eta)
    model = BayesGLM(shifted_log, tfd.Poisson, prior, n_burnin=20, n_samples=8, inverse_link=inverse)
    model.fit(X, y, add_intercept=False)
    assert model.mcmc_samples["beta"].shape == (8, 2)
    assert np.isfinite(np.asarray(model.beta)).all()
    assert np.isfinite(float(model.score(X, y)))
    assert model.test_beta(X, model.beta).shape == (5,)
    np.testing.assert_allclose(model.predict(X), 2 * np.exp(X @ np.asarray(model.beta)))


def test_bayesian_prior_requires_density_and_sampler():
    with pytest.raises(TypeError, match="sample and log_prob"):
        BayesGLM(identity_link, tfd.Normal, lambda key: key)


def test_bayesian_glm_with_auxiliary_scale():
    X = np.array([[1.0, -1.0], [1.0, -0.5], [1.0, 0.0], [1.0, 0.5], [1.0, 1.0]])
    y = np.array([0.3, 0.8, 1.2, 1.7, 2.4])
    model = BayesGLM(
        identity_link, tfd.Normal, tfd.Normal(jnp.zeros(2), 2.0),
        aux_params=(1.0,), n_burnin=30, n_samples=10,
    )
    model.fit(X, y, add_intercept=False)
    assert model.mcmc_samples["aux_params"][0].shape == (10,)
    assert np.isfinite(float(model.aux_params[0]))
    assert np.isfinite(float(model.score(X, y)))


def test_gamma_and_inverse_gaussian_links_and_distributions():
    gamma = GammaGLM()
    inverse_normal = InverseNormalGLM()
    np.testing.assert_allclose(gamma.inverse_link(gamma.link(jnp.array(2.0))), 2.0)
    np.testing.assert_allclose(inverse_normal.inverse_link(inverse_normal.link(jnp.array(2.0))), 2.0)
    distribution = GammaNEF(2.0, 0.4)
    np.testing.assert_allclose(distribution.mean(), 2.0)
    np.testing.assert_allclose(distribution.variance(), 1.6)
    X = np.arange(6.0).reshape(-1, 1)
    y = np.array([1.0, 1.4, 1.6, 2.2, 2.3, 2.9])
    for model in (gamma, inverse_normal):
        model.fit(X, y)
        assert bool(model.converged)
        assert np.isfinite(np.asarray(model.predict(X))).all()
        expected_nll = -jnp.sum(model.error_distribution(model.predict(X), *model.aux_params).log_prob(y))
        np.testing.assert_allclose(model.nll, expected_nll)


def test_glm_scalar_auxiliary_parameter_and_pseudo_r2_errors(monkeypatch):
    import pandas as pd
    from importlib import import_module

    X = np.arange(6.0).reshape(-1, 1)
    y = np.array([0.9, 1.4, 1.8, 2.6, 2.9, 3.6])
    model = GLM(identity_link, tfd.Normal, 1.0).fit(X, y)
    assert len(model.aux_params) == 1
    assert np.isfinite(float(model.nll))

    invalid = SimpleNamespace(y=pd.DataFrame({"y": y}), converged=False, nll=1.0)
    with pytest.raises(ValueError, match="did not converge"):
        glm_pseudo_r2(invalid)
    invalid.converged = True
    invalid.link = identity_link
    invalid.inverse_link = identity_link
    invalid.error_distribution = tfd.Normal
    invalid.aux_params = (1.0,)
    invalid.initializer = lambda *args: jnp.zeros(1)
    monkeypatch.setattr(import_module("statjax.glm.glm"), "glm_fit", lambda *args, **kwargs: {"converged": False, "nll": 1.0})
    with pytest.raises(ValueError, match="null model"):
        glm_pseudo_r2(invalid)
