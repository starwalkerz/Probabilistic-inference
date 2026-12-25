"""Lightweight probabilistic inference toolkit."""

from .distributions import Beta, Bernoulli, Categorical, Normal, Uniform
from .inference import importance_sampling, metropolis_hastings, prior_predictive
from .model import Model
from .results import InferenceResult

__all__ = [
    "Beta", "Bernoulli", "Categorical", "Normal", "Uniform",
    "InferenceResult", "Model", "importance_sampling",
    "metropolis_hastings", "prior_predictive",
]

__version__ = "0.1.0"
