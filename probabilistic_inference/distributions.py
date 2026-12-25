"""Probability distributions implemented using only the Python standard library."""

from __future__ import annotations

import math
import random
from typing import Protocol, Sequence


class Distribution(Protocol):
    def sample(self, rng: random.Random) -> float: ...
    def log_prob(self, value: float) -> float: ...


class Normal:
    def __init__(self, mean: float = 0.0, standard_deviation: float = 1.0):
        if not math.isfinite(mean):
            raise ValueError("mean must be finite")
        if not math.isfinite(standard_deviation) or standard_deviation <= 0:
            raise ValueError("standard_deviation must be finite and positive")
        self.mean = float(mean)
        self.standard_deviation = float(standard_deviation)

    def sample(self, rng: random.Random) -> float:
        return rng.gauss(self.mean, self.standard_deviation)

    def log_prob(self, value: float) -> float:
        if not math.isfinite(value):
            return -math.inf
        z = (value - self.mean) / self.standard_deviation
        return -0.5 * z * z - math.log(self.standard_deviation) - 0.5 * math.log(2.0 * math.pi)


class Bernoulli:
    def __init__(self, probability: float):
        if not 0.0 <= probability <= 1.0 or not math.isfinite(probability):
            raise ValueError("probability must be between zero and one")
        self.probability = float(probability)

    def sample(self, rng: random.Random) -> int:
        return int(rng.random() < self.probability)

    def log_prob(self, value: float) -> float:
        if value not in (0, 1):
            return -math.inf
        p = self.probability
        if value == 1:
            return math.log(p) if p > 0 else -math.inf
        return math.log1p(-p) if p < 1 else -math.inf


class Uniform:
    def __init__(self, lower: float, upper: float):
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError("bounds must be finite and lower must be less than upper")
        self.lower = float(lower)
        self.upper = float(upper)

    def sample(self, rng: random.Random) -> float:
        return rng.uniform(self.lower, self.upper)

    def log_prob(self, value: float) -> float:
        if self.lower <= value <= self.upper:
            return -math.log(self.upper - self.lower)
        return -math.inf


class Categorical:
    def __init__(self, probabilities: Sequence[float]):
        if not probabilities:
            raise ValueError("probabilities cannot be empty")
        if any(not math.isfinite(p) or p < 0 for p in probabilities):
            raise ValueError("probabilities must be finite and non-negative")
        total = sum(probabilities)
        if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("probabilities must sum to one")
        if total <= 0:
            raise ValueError("at least one probability must be positive")
        self.probabilities = tuple(float(p) for p in probabilities)

    def sample(self, rng: random.Random) -> int:
        return rng.choices(range(len(self.probabilities)), weights=self.probabilities, k=1)[0]

    def log_prob(self, value: float) -> float:
        if not isinstance(value, int) or value < 0 or value >= len(self.probabilities):
            return -math.inf
        probability = self.probabilities[value]
        return math.log(probability) if probability > 0 else -math.inf


class Beta:
    def __init__(self, alpha: float, beta: float):
        if not math.isfinite(alpha) or not math.isfinite(beta) or alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be finite and positive")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self._log_normalizer = math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)

    def sample(self, rng: random.Random) -> float:
        return rng.betavariate(self.alpha, self.beta)

    def log_prob(self, value: float) -> float:
        if not 0.0 < value < 1.0:
            return -math.inf
        return ((self.alpha - 1.0) * math.log(value)
                + (self.beta - 1.0) * math.log1p(-value)
                - self._log_normalizer)
