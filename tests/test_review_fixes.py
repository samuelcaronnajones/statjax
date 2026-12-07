import unittest
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import optax
from tensorflow_probability.substrates.jax.distributions import Bernoulli

from statjax.glm.glm import glm_score
from statjax.glm.links import logit_link_inverse
from statjax.nn import NNRegression, nn_fit


class ConstantModel:
    def init(self, key, X):
        return jnp.array(0.0)

    def apply(self, params, X):
        return jnp.full((X.shape[0],), params)


class ReviewFixTests(unittest.TestCase):
    def test_glm_score_matches_fitting_likelihood(self):
        model = SimpleNamespace(
            aux_params=(),
            error_distribution=Bernoulli,
            inverse_link=logit_link_inverse,
            beta=jnp.array([0.5]),
        )
        X = jnp.array([[-2.0], [1.0], [3.0]])
        y = jnp.array([0.0, 1.0, 1.0])
        expected = -jnp.sum(Bernoulli(model.inverse_link(X @ model.beta)).log_prob(y))
        self.assertAlmostEqual(float(glm_score(model, X, y)), float(expected))

    def test_nn_stops_when_consecutive_losses_match(self):
        X = jnp.ones((2, 1))
        y = jnp.ones(2)
        _, history = nn_fit(
            X, y, ConstantModel(),
            lambda y, yhat: 1.0 + jnp.sum(yhat * 0),
            epochs=5,
        )
        np.testing.assert_array_equal(history, [1, 1, 0, 0, 0])

    def test_nn_respects_epoch_limit(self):
        X = jnp.ones((2, 1))
        _, history = nn_fit(
            X, jnp.ones(2), ConstantModel(),
            lambda y, yhat: jnp.mean((y - yhat) ** 2),
            epochs=1,
        )
        self.assertEqual(float(history[0]), 1.0)

    def test_nn_fit_uses_configured_optimizer_and_allows_override(self):
        configured = optax.sgd(0.1)
        override = optax.sgd(0.2)
        X = np.array([[1.0], [2.0]])
        y = np.array([1.0, 2.0])
        for fit_options, expected in (({}, configured), ({"optimizer": override}, override)):
            model = NNRegression(optimizer=configured, x_transform="")
            with patch("statjax.nn.nn_fit", return_value=(None, None)) as fit, \
                 patch.object(model, "predict", return_value=jnp.zeros(2)):
                model.fit(X, y, **fit_options)
            self.assertIs(fit.call_args.kwargs["optimizer"], expected)


if __name__ == "__main__":
    unittest.main()
