"""Lightweight inference algorithms."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping

from .distributions import Distribution, Normal
from .model import Model
from .results import InferenceResult


def _validate_draws(draws: int) -> None:
    if not isinstance(draws, int) or draws <= 0:
        raise ValueError("draws must be a positive integer")


def prior_predictive(model: Model, draws: int, seed: int | None = None) -> list[dict[str, float]]:
    _validate_draws(draws)
    rng = random.Random(seed)
    return [model.sample_prior(rng) for _ in range(draws)]


def _log_sum_exp(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return -math.inf
    maximum = max(finite)
    return maximum + math.log(sum(math.exp(value - maximum) for value in finite))


def importance_sampling(
    model: Model,
    draws: int,
    proposal: Mapping[str, Distribution] | None = None,
    seed: int | None = None,
) -> InferenceResult:
    _validate_draws(draws)
    proposal_distributions = dict(proposal or model.priors)
    if set(proposal_distributions) != set(model.priors):
        raise ValueError("proposal must define exactly the model's parameters")
    rng = random.Random(seed)
    samples = []
    log_weights = []
    for _ in range(draws):
        parameters = {name: distribution.sample(rng)
                      for name, distribution in proposal_distributions.items()}
        log_q = sum(proposal_distributions[name].log_prob(value)
                    for name, value in parameters.items())
        log_p = model.log_joint(parameters)
        samples.append(parameters)
        log_weights.append(log_p - log_q if math.isfinite(log_p) and math.isfinite(log_q) else -math.inf)

    normalizer = _log_sum_exp(log_weights)
    if not math.isfinite(normalizer):
        raise RuntimeError("all importance weights are zero or non-finite")
    weights = [math.exp(value - normalizer) if math.isfinite(value) else 0.0
               for value in log_weights]
    ess = 1.0 / sum(weight * weight for weight in weights)
    return InferenceResult(
        model_id=model.model_id,
        model_version=model.version,
        method="importance_sampling",
        samples=samples,
        random_seed=seed,
        diagnostics={
            "effective_sample_size": ess,
            "effective_sample_size_fraction": ess / draws,
            "converged": None,
        },
        weights=weights,
    )


def metropolis_hastings(
    model: Model,
    draws: int,
    burn_in: int = 0,
    proposal_scales: Mapping[str, float] | None = None,
    seed: int | None = None,
) -> InferenceResult:
    _validate_draws(draws)
    if not isinstance(burn_in, int) or burn_in < 0:
        raise ValueError("burn_in must be a non-negative integer")
    scales = dict(proposal_scales or {})
    if set(scales) - set(model.priors):
        raise ValueError("proposal_scales contains an unknown parameter")
    for name in model.priors:
        scale = scales.get(name, 0.5)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"proposal scale for {name} must be finite and positive")
        scales[name] = float(scale)

    rng = random.Random(seed)
    current = model.sample_prior(rng)
    current_log_joint = model.log_joint(current)
    attempts = 0
    accepted = 0
    retained = []

    for iteration in range(draws + burn_in):
        proposal = {
            name: rng.gauss(current[name], scales[name])
            for name in model.priors
        }
        proposal_log_joint = model.log_joint(proposal)
        attempts += 1
        log_ratio = proposal_log_joint - current_log_joint
        if math.isfinite(proposal_log_joint) and (
            log_ratio >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_ratio
        ):
            current = proposal
            current_log_joint = proposal_log_joint
            accepted += 1
        if iteration >= burn_in:
            retained.append(dict(current))

    return InferenceResult(
        model_id=model.model_id,
        model_version=model.version,
        method="metropolis_hastings",
        samples=retained,
        random_seed=seed,
        diagnostics={
            "acceptance_rate": accepted / attempts if attempts else 0.0,
            "accepted_proposals": accepted,
            "proposal_attempts": attempts,
            "burn_in": burn_in,
            "converged": None,
        },
    )
