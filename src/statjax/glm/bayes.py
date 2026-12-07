import jax.random as random
import jax.numpy as jnp
import blackjax

from jax import vmap, jit
from jax.lax import scan
from . glm  import glm_init_beta, glm_predict
from . links import resolve_inverse_link
from .. core import LinearModel, fit_r2, fit_r2_adj
from ..util import process_input

def BayesGLM_pass(aux_params, error_distribution, prior, inverse_link, X_shape, key):
    _, beta_key, error_key = random.split(key, 3)
    X = jnp.ones(X_shape)
    beta = prior.sample(seed=beta_key)

    eta_i = X @ beta
    mu = vmap(inverse_link)(eta_i)
    
    y_i = lambda mu_i, error_key: error_distribution(mu_i, *aux_params).sample(seed=error_key)
    y = vmap(y_i, in_axes=(0, None))(mu, error_key)
    return y


def _bayes_log_prob(X, y, beta, aux_params, prior, error_distribution, inverse_link):
    mu = vmap(inverse_link)(X @ beta)
    return jnp.sum(prior.log_prob(beta)) + jnp.sum(
        error_distribution(mu, *aux_params).log_prob(y)
    )


def BayesGLM_score(obj, X, y):
    return -_bayes_log_prob(
        X, y, obj.beta, obj.aux_params, obj.prior, obj.error_distribution, obj.inverse_link
    )


def bayesGLM_mcmc_fit(X,y, link, error_distribution, prior, aux_params,  n_burnin=1000,n_samples=1000, rng_key = random.PRNGKey(0), initializer = glm_init_beta, inverse_link = None):
    
    inverse_link = resolve_inverse_link(link, inverse_link)
    beta_init = initializer(X, y, link, inverse_link, error_distribution,aux_params )
  
    if len(aux_params) > 0:
        aux_params =  tuple([(link(y).std()) for _ in aux_params])

    @jit
    def logdensity(params):
        return _bayes_log_prob(
            X, y, params["beta"], params["aux_params"], prior, error_distribution, inverse_link
        )

    def inference_loop(rng_key, kernel, initial_state, num_samples):
        @jit
        def one_step(state, rng_key):
            state, _ = kernel(rng_key, state)
            return state, state

        keys = random.split(rng_key, num_samples)
        _, states = scan(one_step, initial_state, keys)

        return states

    initial_position = {"beta": beta_init, "aux_params": aux_params}
    rng_key, sample_key , warmup_key = random.split(rng_key, 3)

    warmup = blackjax.window_adaptation(blackjax.nuts, logdensity)
    (state, parameters), _ = warmup.run(warmup_key, initial_position, num_steps=n_burnin)

    kernel = blackjax.nuts(logdensity, **parameters).step
    states = inference_loop(sample_key, kernel, state, n_samples)
    mcmc_samples = states.position
    beta_point = jnp.percentile(mcmc_samples["beta"], 50,axis=0)

    aux = []
    for a in mcmc_samples["aux_params"]:
        aux.append( jnp.percentile(a, 50,axis=0))
    aux = tuple(aux)
        
    return {"beta": beta_point,
            "aux_params": aux,
            "mcmc_samples": mcmc_samples,
            }

def BayesGLM_ci(obj):
    posterior = obj.mcmc_samples["beta"]

    ci = jnp.percentile(posterior, jnp.array([2.5, 97.5]), axis=0)
    return ci 

class BayesGLM(LinearModel):
    def __init__(self, link, error_distribution, beta_prior_distribution, aux_params = (), n_burnin=1000,n_samples=5000, rng_key = random.PRNGKey(0), inverse_link = None, **kwargs):

        if not callable(getattr(beta_prior_distribution, "sample", None)) or not callable(getattr(beta_prior_distribution, "log_prob", None)):
            raise TypeError("beta_prior_distribution must provide sample and log_prob methods.")

        def fit(model, X, y):
            return bayesGLM_mcmc_fit(X, y, model.link, model.error_distribution, model.prior, aux_params, n_burnin=n_burnin, n_samples=n_samples, rng_key=rng_key, inverse_link=model.inverse_link)
        
        self.prior = beta_prior_distribution
        self.error_distribution = error_distribution
        self.link = link
        self.inverse_link = resolve_inverse_link(link, inverse_link)

        super().__init__(fit, glm_predict, BayesGLM_score,{"nlppd": lambda obj: -BayesGLM_score(obj, obj.X.values, obj.y.values.ravel()), #posterior point density
                                                           "ci": BayesGLM_ci,
                                                              "r2": fit_r2,
                                                                "r2_adj": fit_r2_adj}, **kwargs)
        
    def test_beta(self, X, beta):
        X = process_input(X, filler_var_name="x", enforced_spec=self.X.model_spec)
        return self.inverse_link(X.values @ beta)