"""Explicit probabilistic model specification."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from .distributions import Distribution


class Model:
    """A named-prior model with a user-supplied log-likelihood function."""

    def __init__(
        self,
        priors: Mapping[str, Distribution],
        log_likelihood: Callable[[dict[str, float], Any], float],
        data: Any = None,
        model_id: str = "anonymous-model",
        version: str = "1.0",
    ):
        if not priors:
            raise ValueError("a model must define at least one prior")
        if any(not isinstance(name, str) or not name for name in priors):
            raise ValueError("prior names must be non-empty strings")
        if not callable(log_likelihood):
            raise TypeError("log_likelihood must be callable")
        self.priors = dict(priors)
        self.log_likelihood = log_likelihood
        self.data = data
        self.model_id = str(model_id)
        self.version = str(version)

    def sample_prior(self, rng) -> dict[str, float]:
        return {name: distribution.sample(rng) for name, distribution in self.priors.items()}

    def log_prior(self, parameters: Mapping[str, float]) -> float:
        if set(parameters) != set(self.priors):
            return -math.inf
        total = 0.0
        for name, distribution in self.priors.items():
            value = distribution.log_prob(parameters[name])
            if not math.isfinite(value):
                return -math.inf
            total += value
        return total

    def log_likelihood_value(self, parameters: dict[str, float]) -> float:
        value = float(self.log_likelihood(parameters, self.data))
        if math.isnan(value):
            return -math.inf
        return value

    def log_joint(self, parameters: dict[str, float]) -> float:
        prior = self.log_prior(parameters)
        if not math.isfinite(prior):
            return -math.inf
        likelihood = self.log_likelihood_value(parameters)
        if math.isnan(likelihood):
            return -math.inf
        return prior + likelihood
