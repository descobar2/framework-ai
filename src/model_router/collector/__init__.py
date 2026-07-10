"""Model router — collector package.

Data collection layer for model-router: fetch, normalize, and cache
model performance data from OpenRouter and Artificial Analysis APIs.
"""

__all__ = [
    "OpenRouterModel",
    "AAModel",
    "UnifiedModel",
    "Cache",
]

from .models import AAModel, OpenRouterModel, UnifiedModel
from .cache import Cache
