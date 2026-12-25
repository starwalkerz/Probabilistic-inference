"""Structured inference results and posterior summaries."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import mean
from typing import Any


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot summarize an empty sample")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


@dataclass
class InferenceResult:
    model_id: str
    model_version: str
    method: str
    samples: list[dict[str, float]]
    random_seed: int | None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    weights: list[float] | None = None

    @property
    def status(self) -> str:
        return "success" if self.samples else "failed"

    def summary(self, credible_mass: float = 0.95) -> dict[str, dict[str, float]]:
        if not 0.0 < credible_mass < 1.0:
            raise ValueError("credible_mass must be between zero and one")
        if not self.samples:
            return {}
        names = self.samples[0].keys()
        tail = (1.0 - credible_mass) / 2.0
        output = {}
        for name in names:
            values = [float(sample[name]) for sample in self.samples]
            if self.weights is None:
                posterior_mean = mean(values)
                posterior_variance = (
                    sum((value - posterior_mean) ** 2 for value in values) / (len(values) - 1)
                    if len(values) > 1 else 0.0
                )
                quantile = lambda probability: _quantile(values, probability)
            else:
                if len(self.weights) != len(values):
                    raise ValueError("weights and samples must have equal lengths")
                total_weight = sum(self.weights)
                if total_weight <= 0:
                    raise ValueError("posterior weights must have positive total")
                normalized = [weight / total_weight for weight in self.weights]
                posterior_mean = sum(value * weight for value, weight in zip(values, normalized))
                posterior_variance = sum(
                    weight * (value - posterior_mean) ** 2
                    for value, weight in zip(values, normalized)
                )
                def quantile(probability):
                    ordered = sorted(zip(values, normalized), key=lambda item: item[0])
                    cumulative = 0.0
                    for value, weight in ordered:
                        cumulative += weight
                        if cumulative >= probability:
                            return value
                    return ordered[-1][0]

            output[name] = {
                "mean": posterior_mean,
                "standard_deviation": math.sqrt(max(0.0, posterior_variance)),
                "median": quantile(0.5),
                "credible_interval_lower": quantile(tail),
                "credible_interval_upper": quantile(1.0 - tail),
            }
        return output

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "model": {"id": self.model_id, "version": self.model_version},
            "inference": {"method": self.method, "sample_count": len(self.samples)},
            "posterior": self.summary(),
            "diagnostics": dict(self.diagnostics),
            "provenance": {"random_seed": self.random_seed},
            "limitations": [
                "Successful execution is not proof of convergence.",
                "Credible intervals are conditional on the specified model and data.",
            ],
        }
