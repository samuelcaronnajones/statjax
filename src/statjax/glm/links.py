import distrax
import jax.numpy as jnp
from jax.scipy.special import erfinv, ndtr
from tensorflow_probability.substrates.jax.bijectors import Sigmoid

ve = 1e-8


def identity_link (x):
    return x

def log_link(mu):
    return jnp.log(mu)

def logit_link(mu):
    mu = jnp.clip(mu,ve, 1-ve)
    return Sigmoid().inverse(mu)


def logit_link_inverse(eta):
    return Sigmoid().forward(eta)

def probit_link_inverse(eta):
    return ndtr(eta)


def probit_link(mu):
    mu = jnp.clip(mu,ve, 1-ve)
    return jnp.sqrt(2) * erfinv(2*mu - 1)


def inverse_link (mu):
    return  -1/mu

def inverse_squared_link(mu):
    return  -mu **(-2) /2


def inverse_squared_link_inverse(eta):
    return jnp.sqrt(-0.5 / eta)


def resolve_inverse_link(link, explicit_inverse=None):
    if not callable(link):
        raise TypeError("link must be callable.")
    if explicit_inverse is not None:
        if not callable(explicit_inverse):
            raise TypeError("inverse_link must be callable.")
        return explicit_inverse

    for forward, inverse in (
        (identity_link, identity_link),
        (log_link, jnp.exp),
        (logit_link, logit_link_inverse),
        (probit_link, probit_link_inverse),
        (inverse_link, inverse_link),
        (inverse_squared_link, inverse_squared_link_inverse),
    ):
        if link is forward:
            return inverse

    bijector = distrax.Lambda(link)

    def inferred_inverse(value):
        try:
            return bijector.inverse(value)
        except NotImplementedError as exc:
            raise NotImplementedError(
                "Could not infer the link inverse; provide inverse_link explicitly."
            ) from exc

    return inferred_inverse