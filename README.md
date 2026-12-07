# statjax

## Overview

This library is my attempt to compile the data science tools that I use day-to-day in a single place while maintaining my coding ability and checking my understanding of various models by implementing them.

 It consists of a handful of causal estimators and a flexible linear model framework. The main convenience feature over Scikit-Learn or Statsmodels is a port of the Python Stargazer package that can produce latex tables displaying any of the linear models in the package side-by-side. The backend uses JAX, TensorFlow Probability's JAX substrate, and Distrax. Overhead is higher, but the package can outperform other data science libraries in large-sample or high-dimensional cases.

The probabilistic GLM framework is modular: models accept a link function and an error distribution, and Bayesian models also accept a prior distribution. TFP JAX distributions and compatible user-defined distributions can be used. Bayesian priors must provide `sample(seed=...)` and `log_prob(value)` methods.

## Installation and testing

Python 3.12 or newer is required. The tested configuration uses Python 3.12 with JAX 0.12.1, TFP nightly 0.26.0.dev20261206, and Distrax 0.1.9; newer Python versions have not been tested. TFP nightly is a pre-release and may change independently of JAX. Do not install stable `tensorflow-probability` alongside `tfp-nightly` in the same environment.

```bash
conda create -n statjax-tfp python=3.12 pip
conda activate statjax-tfp
python -m pip install -e ".[test]"
python -m pytest --cov=statjax --cov-report=term-missing --cov-fail-under=100
```

The statement-coverage target includes every package source file except the unfinished `src/statjax/nlm.py`.
Coefficient tests compare OLS, ridge, and regularized and unpenalized GLMs with scikit-learn and statsmodels; probit and default Gamma and inverse-Gaussian links are compared with statsmodels. Causal tests compare treatment-effect estimates with EconML, disabling cross-fitting to match statjax's in-sample nuisance fits and matching propensity trimming. The trimming benchmark uses data away from the threshold boundaries: statjax excludes observations exactly on a boundary, while EconML includes them.

## Elastic-net GLMs

When `lam > 0` and `0 < alpha <= 1`, GLMs use cyclic coordinate descent within IRLS to minimize the existing objective `nll + 2 * lam * alpha * sum(abs(beta)) + lam * (1 - alpha) * sum(beta**2)`. The intercept is penalized like other coefficients. Auxiliary distribution parameters are optimized against the same likelihood, and `model.converged` indicates whether fitting converged.

With no L1 penalty, the existing IRLS path is unchanged. Its ridge update retains its original `n * lam` scaling, which differs from the quadratic term in the nonzero-L1 objective.

## Custom links

Distrax infers inverses for supported JAX callable links. For links it cannot invert, provide `inverse_link` explicitly:

```python
import jax.numpy as jnp
from statjax.glm import PoissonGLM

model = PoissonGLM(link=lambda mu: jnp.sqrt(mu), inverse_link=lambda eta: eta**2)
```

An inferred or supplied inverse does not guarantee a globally bijective link: choose a valid domain for the link and distribution. The built-in logit and probit links retain their clipping behavior.

See demo.ipynb for a full demonstration of the packages functionality.

While the models don't directly support R-style formulas as arguments, all are natively compatible with Formulaic model matrices. Initializing the design matrix using Formulaic then passing those matrices into a Statjax model duplicates the R functionality of passing a formula as model argument at the cost of a single additional line of code. The model will then automatically apply the formula of the design matrix used to fit the model in predict/score/similar functions on dataframe inputs and prevent the user from passing model matrices with different formulas to minimize headaches when iterating on formulas. 

Regression tables show adjusted R² and, for GLMs, McFadden's pseudo-R² relative to an intercept-only null model. Their model and residual degrees of freedom use the rank of the design matrix; for penalized models these are nominal rather than effective degrees of freedom. To display model-provided intervals instead of standard errors, call `table.show_confidence_intervals(True)` before rendering. Rendering raises `ValueError` if any model in the table has no intervals. Use `table.show_header(False)` to hide the header.



