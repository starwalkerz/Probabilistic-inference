# Probabilistic Inference

A lightweight, independently developed Python toolkit for probabilistic modelling,
Bayesian inference, uncertainty estimation, and structured results for LLM agents,
transformer-based systems, research utilities, and conventional applications.

**Status:** early research implementation (0.1.0).

## Scope

This project implements a deliberately small subset of probabilistic modelling and
inference capabilities. It is not a port, fork, replacement, or feature-equivalent
implementation of [Turing.jl](https://github.com/TuringLang/Turing.jl).

The project is inspired by established ideas in probabilistic programming,
particularly the separation of model specification and inference algorithms.
It independently implements its own Python code and currently uses only the
Python standard library.

### Initial capabilities

- Probability distributions: Normal, Bernoulli, Uniform, Categorical, and Beta.
- Explicit models with named prior distributions and a likelihood function.
- Prior predictive sampling.
- Importance sampling with effective sample size.
- Random-walk Metropolis-Hastings.
- Posterior summaries and equal-tailed credible intervals.
- JSON-serializable inference results.
- Reproducible random-number generation when a seed is supplied.

### Deliberate limitations

This is not a general-purpose probabilistic programming language. Version 0.1.0
does not provide automatic differentiation, NUTS/Hamiltonian Monte Carlo,
particle MCMC, variational inference, GPU execution, or a compiler for model
expressions. It does not claim that a chain has converged merely because sampling
completed. Diagnostics are descriptive and should be interpreted cautiously.

## Installation

The core has no runtime dependencies beyond Python 3.10 or later.

From a source checkout:

```bash
python -m pip install .
```

For development and tests:

```bash
python -m unittest discover -s tests -v
```

## Quick start

```python
from probabilistic_inference import Model, Normal, metropolis_hastings

# Estimate an unknown normal mean with known observation noise.
observations = [1.1, 0.9, 1.2, 1.0, 0.8]

def log_likelihood(parameters, data):
    mu = parameters["mu"]
    return sum(Normal(mu, 0.5).log_prob(value) for value in data)

model = Model(
    priors={"mu": Normal(0.0, 2.0)},
    log_likelihood=log_likelihood,
    data=observations,
    model_id="normal-mean-demo",
)

result = metropolis_hastings(
    model,
    draws=5000,
    burn_in=1000,
    proposal_scales={"mu": 0.25},
    seed=42,
)

print(result.summary())
print(result.to_dict())
```

The example is intentionally explicit: the model defines the prior and likelihood;
the inference algorithm is selected separately.

## Model contract

A model consists of:

1. A mapping of parameter names to prior distributions.
2. A log-likelihood callable accepting `(parameters, data)`.
3. Optional data and a stable model identifier.

The log joint density is the sum of prior log densities and the log likelihood.
A likelihood callable should return a log probability (or negative infinity for
an impossible observation), not an ordinary probability.

## Inference algorithms

### Importance sampling

`importance_sampling(model, draws, proposal, seed)` samples from a proposal
distribution mapping and weights each draw by `p(parameters, data) / q(parameters)`.
The proposal must provide a distribution for every model parameter.

### Metropolis-Hastings

`metropolis_hastings(model, draws, burn_in, proposal_scales, seed)` uses a
symmetric Gaussian random-walk proposal for each scalar parameter. It is intended
for small, continuous parameter spaces and educational/research use.

## Agent interoperability

`InferenceResult.to_dict()` produces JSON-compatible data containing:

- execution status and algorithm;
- model identifier and version;
- posterior summaries;
- sample count and random seed;
- algorithm diagnostics;
- an explicit note that successful execution is not proof of convergence.

The library does not make decisions, assert truth, authenticate evidence, or grant
authority. Consuming systems remain responsible for interpreting results and
enforcing their own policies.

A JSONL transport adapter is intentionally not part of the mathematical core in
this first commit. It can be added as a thin interface after the Python API and
result schema stabilize.

## Research foundations and acknowledgements

This project acknowledges the researchers and contributors behind
[Turing.jl](https://github.com/TuringLang/Turing.jl), whose work has helped
establish general-purpose probabilistic programming in Julia. We recognize that
this project stands on the shoulders of that work and of the broader Bayesian
statistics and probabilistic programming communities.

This implementation is independently written in Python. It does not copy or
translate Turing.jl source code, does not claim feature parity, and is not
intended to replace Turing.jl. It provides a much smaller set of foundational
capabilities for lightweight Python utilities and agent-oriented workflows.

Recommended references:

- Ge, H., Xu, K., & Ghahramani, Z. (2018). *Turing: A Language for Flexible
  Probabilistic Inference*. Proceedings of AISTATS, 84, 1682–1690.
  https://proceedings.mlr.press/v84/ge18b.html
- Xu, K. et al. (2025). *Turing.jl: A General-Purpose Probabilistic Programming
  Language*. ACM Transactions on Probabilistic Machine Learning.
  https://doi.org/10.1145/3711897
- [Turing.jl source repository](https://github.com/TuringLang/Turing.jl)

Turing.jl is distributed under its own license. This project is separately
released under the MIT License; the acknowledgement above does not imply
endorsement, affiliation, or shared authorship.

## License

MIT. See [LICENSE](LICENSE).
