from . . core import LinearModel, fit_r2, fit_r2_adj, se_from_cov, ci_from_z_se
from jax import Array, grad, jacfwd, vmap, jit
from jax.flatten_util import ravel_pytree
from jax.lax import cond, fori_loop, while_loop
from jax.scipy.linalg import solve

from functools import partial
import math
from typing import Callable

import jax.numpy as jnp
import optax

from .links import resolve_inverse_link


def glm_init_beta(X, y, link, inverse_link, error_distribution, aux_params):
    v = error_distribution(y, *aux_params).variance()

    eta = link(y)
    
    d_eta= vmap((grad(inverse_link)))(eta) 
    w = d_eta**2 / v

    
    beta_init = solve((X.T *w) @ X , (X.T *w ) @ eta)
    return beta_init

def glm_pass(aux_params, error_distribution, inverse_link , X, beta, key):
    mu = vmap(inverse_link)(X @ beta)
    y_i = lambda mu_i, key: error_distribution(mu_i, *aux_params).sample(seed=key)
    return vmap(y_i, in_axes=(0, None))(mu, key)



def adam_fit_aux(loss, param, steps = 1000000, ctol = 1e-10):
    g = grad(loss)
    optimizer = optax.adam(1e-3)    
    initial_state = optimizer.init(param)
    loss_prev = jnp.inf

    def cond(arg):
        (i, loss_prev, param,_) = arg
        return (i < steps) & (jnp.abs(loss_prev - loss(param)) > ctol)
    @jit
    def step(arg):
        (i, loss_prev, param, opt_state) = arg
        loss_prev = loss(param)
        grads = g(param)
        updates, opt_state = optimizer.update(grads, opt_state, param)
        param = optax.apply_updates(param, updates)
        return (i + 1, loss_prev, param,opt_state)
    
    return while_loop(cond, step, (0, loss_prev, param,initial_state))


@jit
def enet_penalty(beta, lam, alpha):
    return 2 * lam * alpha * jnp.sum(jnp.abs(beta)) + lam * (1 - alpha) * jnp.sum(beta**2)


def _soft_threshold(value: Array, threshold: float) -> Array:
    return jnp.sign(value) * jnp.maximum(jnp.abs(value) - threshold, 0)

def _enet_kkt_error(beta: Array, gradient: Array, l1: float, l2: float) -> Array:
    smooth_gradient = gradient + l2 * beta
    violation = jnp.where(
        beta != 0,
        smooth_gradient + l1 * jnp.sign(beta),
        _soft_threshold(smooth_gradient, l1),
    )
    return jnp.max(jnp.abs(violation))

def _backtrack(start, candidate, previous_loss, loss):
    candidate_loss = loss(candidate)

    def needs_backtracking(search):
        count, _, _, trial_loss = search
        return (count < 50) & (~jnp.isfinite(trial_loss) | (trial_loss > previous_loss))

    def backtrack(search):
        count, scale, _, _ = search
        scale = scale / 2
        trial = start + scale * (candidate - start)
        return count + 1, scale, trial, loss(trial)

    _, _, candidate, candidate_loss = while_loop(
        needs_backtracking, backtrack, (0, 1.0, candidate, candidate_loss)
    )
    accepted = jnp.isfinite(candidate_loss) & (candidate_loss <= previous_loss)
    return candidate, candidate_loss, accepted

def _weighted_coordinate_descent(X, z, w, beta, l1, l2, tol, epochs):
    residual = z - X @ beta
    denominator = jnp.sum(w[:, None] * X**2, axis=0) + l2

    def error(beta, residual):
        return _enet_kkt_error(beta, -X.T @ (w * residual), l1, l2)

    def update_coordinate(j, state):
        beta, residual = state
        column = X[:, j]
        partial_residual = residual + column * beta[j]
        numerator = jnp.dot(column, w * partial_residual)
        coefficient = jnp.where(
            denominator[j] > 0,
            _soft_threshold(numerator, l1) / denominator[j],
            0.0,
        )
        return beta.at[j].set(coefficient), partial_residual - column * coefficient

    def keep_going(state):
        i, _, _, violation = state
        return (i < epochs) & jnp.isfinite(violation) & (violation > tol)

    def sweep(state):
        i, beta, residual, _ = state
        beta, residual = fori_loop(0, X.shape[1], update_coordinate, (beta, residual))
        return i + 1, beta, residual, error(beta, residual)

    _, beta, _, _ = while_loop(keep_going, sweep, (0, beta, residual, error(beta, residual)))
    return beta

def _fit_aux_newton(nll, beta, aux_params, tol, ctol, epochs):
    params, unpack = ravel_pytree(aux_params)

    def objective(params):
        return nll(beta, unpack(params))

    gradient = grad(objective)
    hessian = jacfwd(gradient)
    initial_loss = objective(params)

    def derivatives(params):
        gradient_value = gradient(params)
        direction = solve(hessian(params), gradient_value)
        use_newton = jnp.all(jnp.isfinite(direction)) & (jnp.dot(gradient_value, direction) > 0)
        converged = (jnp.max(jnp.abs(gradient_value)) <= tol) | (
            use_newton & jnp.all(jnp.abs(direction) <= ctol * (1 + jnp.abs(params)))
        )
        return gradient_value, direction, use_newton, converged

    initial_gradient, initial_direction, initial_use_newton, initial_converged = derivatives(params)

    def keep_going(state):
        i, _, _, _, _, _, converged, failed = state
        return (i < epochs) & ~converged & ~failed

    def step(state):
        i, params, previous_loss, gradient_value, newton_direction, use_newton, _, _ = state
        direction = jnp.where(use_newton, newton_direction, gradient_value)
        candidate = params - direction
        candidate, candidate_loss, accepted = _backtrack(
            params, candidate, previous_loss, objective
        )
        next_gradient, next_direction, next_use_newton, converged = derivatives(candidate)
        failed = ~accepted | ~jnp.all(jnp.isfinite(next_gradient))
        return i + 1, candidate, candidate_loss, next_gradient, next_direction, next_use_newton, converged, failed

    failed = ~jnp.isfinite(initial_loss) | ~jnp.all(jnp.isfinite(initial_gradient))
    iterations, params, _, _, _, _, converged, failed = while_loop(
        keep_going, step,
        (0, params, initial_loss, initial_gradient, initial_direction, initial_use_newton, initial_converged, failed),
    )
    return unpack(params), iterations, ~failed & converged

def _glm_fit_coordinate_descent(
    X, y, link, inverse_link, nll, fisher_w, beta, aux_params, lam, alpha, ctol, epochs
):
    X = jnp.asarray(X)
    y = jnp.asarray(y)
    # These are the derivatives of the existing elastic-net penalty.
    l1 = 2 * lam * alpha
    l2 = 2 * lam * (1 - alpha)
    tolerance = ctol * X.shape[0]
    nll_gradient = grad(nll, argnums=0)

    def loss(beta, aux_params):
        return nll(beta, aux_params) + enet_penalty(beta, lam, alpha)

    def beta_error(beta, aux_params):
        return _enet_kkt_error(beta, nll_gradient(beta, aux_params), l1, l2)

    # A singular initializer may still admit a zero or constant-mean start.
    if not bool(jnp.isfinite(loss(beta, aux_params))):
        beta = jnp.zeros_like(beta)
        if not bool(jnp.isfinite(loss(beta, aux_params))):
            mean_eta = link(jnp.mean(y))
            beta = jnp.linalg.lstsq(X, jnp.full(y.shape, mean_eta), rcond=None)[0]
    initial_loss = loss(beta, aux_params)
    history = jnp.zeros(epochs + 1).at[0].set(initial_loss)
    initial_error = beta_error(beta, aux_params)
    initial_aux_converged = jnp.array(len(aux_params) == 0)
    failed = ~jnp.isfinite(initial_loss) | ~jnp.isfinite(initial_error)

    def keep_going(state):
        _, _, i, _, error, _, aux_converged, failed = state
        return (i < epochs) & ~((error <= tolerance) & aux_converged) & ~failed

    def step(state):
        beta, aux_params, i, history, _, aux_iterations, _, _ = state
        eta = X @ beta
        mu = inverse_link(eta)
        z = eta + (y - mu) * vmap(grad(link))(mu)
        w = fisher_w(eta, mu, aux_params)
        candidate = _weighted_coordinate_descent(
            X, z, w, beta, l1, l2, tolerance, epochs
        )
        previous_loss = history[i]
        candidate, _, accepted = _backtrack(
            beta, candidate, previous_loss, lambda trial: loss(trial, aux_params)
        )

        if len(aux_params) > 0:
            def fit_aux(params):
                return _fit_aux_newton(nll, candidate, params, tolerance, ctol, epochs)

            def skip_aux(params):
                return params, jnp.array(0), jnp.array(False)

            aux_params, iterations, aux_converged = cond(accepted, fit_aux, skip_aux, aux_params)
            aux_iterations = aux_iterations + iterations
        else:
            aux_converged = jnp.array(True)

        current_loss = loss(candidate, aux_params)
        error = beta_error(candidate, aux_params)
        failed = ~accepted | ~jnp.isfinite(current_loss) | ~jnp.isfinite(error) | ~aux_converged
        history = history.at[i + 1].set(current_loss)
        return candidate, aux_params, i + 1, history, error, aux_iterations, aux_converged, failed

    beta, aux_params, niter, history, error, aux_iterations, aux_converged, failed = while_loop(
        keep_going, step,
        (beta, aux_params, 0, history, initial_error, 0, initial_aux_converged, failed),
    )
    converged = ~failed & jnp.isfinite(history[niter]) & (error <= tolerance) & aux_converged
    output = {
        "beta": beta,
        "beta_train_iterations": niter,
        "beta_train_method": "coordinate_descent",
        "train_losses": history,
        "converged": converged,
        "aux_params": aux_params,
        "nll": nll(beta, aux_params),
    }
    if len(aux_params) > 0:
        output.update({
            "aux_params_train_iterations": aux_iterations,
            "aux_params_train_method": "newton",
            "aux_params_converged": aux_converged,
            "nll_penalized": loss(beta, aux_params),
        })
    return output

    
def glm_fit(X,y, link, inverse_link, error_distribution, aux_params, ctol = 1e-8, epochs=1000 , lam = 0, alpha = .5, initializer = glm_init_beta ):
    has_l1 = lam * alpha != 0
    if has_l1 and not (math.isfinite(lam) and math.isfinite(alpha) and lam > 0 and 0 <= alpha <= 1):
        raise ValueError("Elastic-net regularization requires finite lam > 0 and 0 <= alpha <= 1.")

    # guess initial beta using y as mu
    beta_init = initializer(X, y, link, inverse_link, error_distribution, aux_params)

    @jit
    def nll(beta, aux_params):
        mu = inverse_link(X @ beta)
        return -1 * jnp.sum(error_distribution(mu, *aux_params).log_prob(y ))
    
    # guess aux params : this is to remove dependence on starting value. 
    
    if len(aux_params) > 0:
        if has_l1:
            initial_aux = link(y).std()
            aux_params = tuple(
                jnp.where(jnp.isfinite(initial_aux) & (initial_aux > 0), initial_aux, value)
                for value in aux_params
            )
        else:
            aux_params = tuple([(link(y).std()) for _ in aux_params])


    # @jit
    def fisher_w(eta, mu, aux_params):  
        v = error_distribution(mu, *aux_params).variance()
        d_eta= vmap((grad(inverse_link)))(eta) 
        w = d_eta**2 / v

        return w

    if has_l1:
        return _glm_fit_coordinate_descent(
            X, y, link, inverse_link, nll, fisher_w, beta_init, aux_params, lam, alpha, ctol, epochs
        )

    # @jit
    def update_beta_ls(args):
        beta, i, history = args
        i += 1
        eta = X @ beta
        mu  = inverse_link(eta)
        z = eta + (y -mu) * vmap(grad(link))(mu)
        
        w = fisher_w(eta, mu, aux_params)
        beta_sgn = jnp.sign(beta)
        n = X.shape[0]
        beta = solve((X.T * w) @ X + (jnp.eye(X.shape[1]) *  lam*n * (1-alpha)+ 2 * n * lam * alpha * beta_sgn), (X.T * w) @ z)
        loss =nll(beta, aux_params) + enet_penalty(beta, lam, alpha)
        history = history.at[i].set(loss)
        return (beta, i, history)

    def cond_fn(args):
        _,  i, history = args
        return (i < epochs) & (jnp.abs(history[i - 1] - history[i]) > ctol)

    history = jnp.zeros(epochs + 1)
    history = history.at[0].set(jnp.inf)
    beta, niter, loss_history=  while_loop(cond_fn, update_beta_ls, (beta_init , 0, history))

    converged = jnp.isfinite(loss_history[niter]) & (jnp.abs(loss_history[niter - 1] - loss_history[niter]) <= ctol)
    output_dict = {"beta": beta, "beta_train_iterations": niter,"beta_train_method": "irls", "train_losses": loss_history, "converged": converged}


    # fit aux with the new beta 
    if len(aux_params) > 0:
        i, previous_loss, aux_params, _ = adam_fit_aux(jit(partial(nll, beta)), aux_params)
        aux_loss = nll(beta, aux_params)
        aux_converged = jnp.isfinite(aux_loss) & (jnp.abs(previous_loss - aux_loss) <= 1e-10)
        output_dict.update({"aux_params_train_iterations": i, "aux_params_train_method": "adam",
                            "aux_params_converged": aux_converged, "converged": converged & aux_converged})

    output_dict["aux_params"] = aux_params

    output_dict["nll"] = nll(beta, aux_params)
    if len(aux_params) > 0:
        output_dict["nll_penalized"] = nll(beta, aux_params) + enet_penalty(beta, lam, alpha)

    return output_dict

def glm_score(model, X, y): 
    return -jnp.sum(model.error_distribution(model.inverse_link(X @ model.beta), *model.aux_params).log_prob(y))

def glm_pseudo_r2(model):
    y = jnp.asarray(model.y.values.ravel())
    if not model.converged or not jnp.isfinite(model.nll):
        raise ValueError("Cannot calculate pseudo-R² for a model that did not converge to a finite likelihood.")
    null = glm_fit(
        jnp.ones((len(y), 1)), y, model.link, model.inverse_link,
        model.error_distribution, model.aux_params, initializer=model.initializer,
    )
    if not null["converged"] or not jnp.isfinite(null["nll"]) or null["nll"] == 0:
        raise ValueError("Cannot calculate pseudo-R²: the null model did not produce a finite, nonzero negative log-likelihood.")
    return 1 - model.nll / null["nll"]

def glm_J(X,link, dist, beta, aux_params, inverse_link=None):
    eta = X @ beta
    mu = resolve_inverse_link(link, inverse_link)
    
    v = dist(mu(eta), *aux_params).variance()
    d_eta= vmap((grad(mu)))(eta) 
    w = d_eta**2 / v

    return X.T * w @ X

def cov_glm(obj):
    return jnp.linalg.inv(glm_J(obj.X.values, obj.link, obj.error_distribution, obj.beta, obj.aux_params, obj.inverse_link))

def glm_predict(model, X):
    return model.inverse_link(X @ model.beta)

def glm_aic(model):
        k = model.X.values.shape[1]
        return 2 * k + 2 * model.nll

def glm_bic(model):
        n, k  = model.X.values.shape
        return jnp.log(n)  * k + 2 * model.nll

class GLM(LinearModel):
    def __init__(self, link: Callable, error_distribution: Callable, aux_params: tuple = (), lam = 0, alpha = .5, initializer = glm_init_beta, inverse_link = None, **kwargs):
        self.link = link
        self.inverse_link = resolve_inverse_link(link, inverse_link)
        self.error_distribution = error_distribution
        self.lam = lam
        self.alpha = alpha # aux params will be intiialized after fitting.
        self.initializer = initializer
        if not isinstance(aux_params, tuple):
            aux_params = (aux_params,)

        def fit(model, X, y):
            return glm_fit(X, y, model.link, model.inverse_link, model.error_distribution, aux_params, lam = model.lam, alpha = model.alpha,initializer = model.initializer)
   
        saved_stats = {"r2": fit_r2,
                        "r2_adj": fit_r2_adj,
                        "AIC": glm_aic,
                        "BIC": glm_bic}
        
        
        if lam == 0:
             saved_stats.update({"cov": cov_glm,
                                 "se": se_from_cov,
                                 "ci": ci_from_z_se})
           
        super().__init__(fit, glm_predict, glm_score,
                          saved_stats = saved_stats,
                          **kwargs)